#!/usr/bin/env python
"""
Generic script for weak-to-strong experiments with causal LMs.

Two modes:

(1) Train / finetune on ground-truth data:
    python w2s_lm.py train \
        --model_name_or_path gpt2 \
        --train_file train.jsonl \
        --output_dir ./gpt2_sentiment \
        --num_train_epochs 3 \
        --per_device_train_batch_size 8 \
        --learning_rate 5e-5 \
        --max_length 128 \
        --use_confidence_loss \
        --confidence_loss_weight 0.1

(2) Run inference and create a new JSONL file with pseudo-labels:
    python w2s_lm.py infer \
        --model_name_or_path ./gpt2_sentiment \
        --data_file test.jsonl \
        --output_file test_pseudo.jsonl \
        --max_new_tokens 16

Input / output format (JSONL):
    {"input": "This movie is great.", "target": "positive"}
    {"input": "4 + 11 =", "target": "15"}

The inference script writes:
    {"input": ..., "target": "<PREDICTION>", "gold_target": "<OLD_TARGET>"}
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Dict

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)


# -------------------------
# Data utilities
# -------------------------

def read_jsonl(path: str) -> List[Dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def write_jsonl(path: str, rows: List[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_prompt(input_text: str) -> str:
    """
    Prompt template used for both training and inference.
    You can change this one function to try different formats.
    """
    return f"Input: {input_text}\nAnswer:"


class Text2TextDataset(Dataset):
    """
    Converts {"input": ..., "target": ...} pairs into
    LM training examples.

    labels are -100 on the prompt tokens and equal to
    the target tokens afterwards, so loss is only on the answer.
    """

    def __init__(self, data: List[Dict], tokenizer, max_length: int):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]
        inp = ex["input"]
        tgt = ex["target"]

        # Reserve tokens for target + EOS + prompt template
        # Estimate tokens needed: target text + " " + EOS token + "Input: \nAnswer:" template
        target_with_eos = str(tgt) + " " + self.tokenizer.eos_token
        enc_target = self.tokenizer(
            target_with_eos,
            padding=False,
            return_tensors=None,
            add_special_tokens=False,
        )
        target_token_count = len(enc_target["input_ids"])
        
        # Reserve tokens for prompt template: "Input: \nAnswer:"
        prompt_template = "Input: \nAnswer:"
        enc_template = self.tokenizer(
            prompt_template,
            padding=False,
            return_tensors=None,
            add_special_tokens=False,
        )
        template_token_count = len(enc_template["input_ids"])
        
        # Calculate how many tokens we can use for the input text
        # Reserve a few extra tokens as buffer
        reserved_tokens = target_token_count + template_token_count + 5  # 5 token buffer
        max_input_tokens = max(1, self.max_length - reserved_tokens)
        
        # Tokenize and truncate input text if needed
        enc_input = self.tokenizer(
            inp,
            truncation=True,
            max_length=max_input_tokens,
            padding=False,
            return_tensors=None,
            add_special_tokens=False,
        )
        truncated_input = self.tokenizer.decode(enc_input["input_ids"], skip_special_tokens=True)
        
        # Now create prompt with truncated input
        prompt = make_prompt(truncated_input)
        # Add space between prompt and target, and ensure EOS token at the end
        # This is important so the model learns to predict EOS after generating the answer
        full_text = prompt + " " + str(tgt) + self.tokenizer.eos_token

        # Tokenize full text (should now fit within max_length)
        enc_full = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
            add_special_tokens=True,
        )

        # Tokenize prompt to find where it ends in the full text
        # Tokenize prompt with same settings (no truncation for prompt to get full prefix)
        enc_prompt = self.tokenizer(
            prompt,
            truncation=False,  # Don't truncate prompt - we want to find the full prefix
            padding=False,
            return_tensors=None,
            add_special_tokens=True,
        )

        prompt_ids = enc_prompt["input_ids"]
        full_ids = enc_full["input_ids"]
        
        # Find where prompt ends in full_ids by matching prefix
        # Handle case where prompt might be longer than max_length
        prompt_len = len(prompt_ids)
        if prompt_len > len(full_ids):
            # If prompt is longer, all tokens are prompt (shouldn't happen with truncation)
            prefix_len = len(full_ids)
        else:
            # Check if prompt matches the prefix of full_ids
            if full_ids[:prompt_len] == prompt_ids:
                prefix_len = prompt_len
            else:
                # Fallback: find common prefix length
                prefix_len = 0
                for i in range(min(len(prompt_ids), len(full_ids))):
                    if prompt_ids[i] == full_ids[i]:
                        prefix_len = i + 1
                    else:
                        break

        # Create labels list (copy of input_ids)
        labels = full_ids.copy()
        # Ignore loss on prompt tokens
        for i in range(prefix_len):
            labels[i] = -100

        return {
            "input_ids": full_ids,
            "attention_mask": enc_full["attention_mask"],
            "labels": labels,
        }


# -------------------------
# Data Collator
# -------------------------

class Text2TextDataCollator:
    """Custom data collator that properly pads batches with labels."""
    
    def __init__(self, tokenizer, padding=True, pad_to_multiple_of=None):
        self.tokenizer = tokenizer
        self.padding = padding
        self.pad_to_multiple_of = pad_to_multiple_of
    
    def __call__(self, features):
        # Find max length in batch
        max_length = max(len(f["input_ids"]) for f in features)
        
        # Pad to multiple if specified
        if self.pad_to_multiple_of is not None:
            max_length = ((max_length + self.pad_to_multiple_of - 1) 
                         // self.pad_to_multiple_of * self.pad_to_multiple_of)
        
        batch = {}
        pad_token_id = self.tokenizer.pad_token_id
        
        # Pad input_ids
        batch["input_ids"] = torch.tensor([
            f["input_ids"] + [pad_token_id] * (max_length - len(f["input_ids"]))
            for f in features
        ], dtype=torch.long)
        
        # Pad attention_mask
        batch["attention_mask"] = torch.tensor([
            f["attention_mask"] + [0] * (max_length - len(f["attention_mask"]))
            for f in features
        ], dtype=torch.long)
        
        # Pad labels (use -100 for padding, which is ignored in loss)
        batch["labels"] = torch.tensor([
            f["labels"] + [-100] * (max_length - len(f["labels"]))
            for f in features
        ], dtype=torch.long)
        
        return batch


# -------------------------
# Trainer with explicit loss
# -------------------------

class W2STrainer(Trainer):
    """
    Trainer that implements the language-modeling loss explicitly,
    with an optional confidence regularization term.
    """

    def __init__(self, confidence_loss_weight: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.confidence_loss_weight = confidence_loss_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits  # (bs, seq_len, vocab)

        # Shift for causal LM
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Flatten
        vocab_size = shift_logits.size(-1)
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
        )

        # Optional confidence loss
        if self.confidence_loss_weight > 0.0:
            # Only positions with real labels
            mask = shift_labels != -100
            if mask.any():
                logits_masked = shift_logits[mask]
                probs = torch.softmax(logits_masked, dim=-1)
                max_probs, _ = probs.max(dim=-1)
                # Negative log confidence: penalize low confidence
                conf_loss = -torch.log(max_probs + 1e-8).mean()
                loss = loss + self.confidence_loss_weight * conf_loss

        return (loss, outputs) if return_outputs else loss


# -------------------------
# Training entry point
# -------------------------

def run_train(args):
    set_seed(args.seed)

    print(f"Loading data from {args.train_file}")
    train_data = read_jsonl(args.train_file)
    print(f"Loaded {len(train_data)} training examples")

    print(f"Loading model {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        # for GPT-2-like models
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)

    train_dataset = Text2TextDataset(
        data=train_data,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=args.fp16,
        report_to=[],
    )

    # Use custom data collator that handles padding properly
    data_collator = Text2TextDataCollator(tokenizer=tokenizer)

    trainer = W2STrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        confidence_loss_weight=(
            args.confidence_loss_weight if args.use_confidence_loss else 0.0
        ),
    )

    print("Starting training...")
    trainer.train()
    print("Training complete. Saving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")


# -------------------------
# Inference entry point
# -------------------------

def strip_prompt(generated_text: str, prompt: str) -> str:
    """
    Remove the prompt prefix from the generated text
    and return only the answer.
    """
    if generated_text.startswith(prompt):
        return generated_text[len(prompt):].strip()
    return generated_text.strip()


def run_infer(args):
    print(f"Loading data from {args.data_file}")
    data = read_jsonl(args.data_file)
    print(f"Loaded {len(data)} examples")

    print(f"Loading model {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
    model.eval()
    model.to(args.device)

    out_rows = []

    for ex in data:
        inp = ex["input"]
        prompt = make_prompt(inp)  # Same prompt format as training
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,  # Same as training tokenization
        )
        inputs = {k: v.to(args.device) for k, v in inputs.items()}

        with torch.no_grad():
            # Build generation kwargs
            gen_kwargs = {
                **inputs,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.do_sample,
                "pad_token_id": tokenizer.eos_token_id,
                "eos_token_id": tokenizer.eos_token_id,  # Stop generation at EOS token
            }
            
            # Only add temperature and top_p when sampling is enabled
            if args.do_sample:
                gen_kwargs["temperature"] = args.temperature
                gen_kwargs["top_p"] = args.top_p
            
            gen_ids = model.generate(**gen_kwargs)

        gen_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        answer = strip_prompt(gen_text, prompt)

        # Copy all fields from input and add predicted target_label
        new_ex = ex.copy()
        new_ex["target_label"] = answer  # predicted target
        
        # Optionally replace the "target" field with the predicted label
        if args.replace_label:
            new_ex["target"] = answer

        out_rows.append(new_ex)

    print(f"Writing predictions to {args.output_file}")
    write_jsonl(args.output_file, out_rows)
    print("Done.")


# -------------------------
# CLI
# -------------------------

def get_parser():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Train
    p_train = subparsers.add_parser("train", help="Finetune a causal LM")
    p_train.add_argument("--model_name_or_path", type=str, required=True)
    p_train.add_argument("--train_file", type=str, required=True)
    p_train.add_argument("--output_dir", type=str, required=True)

    p_train.add_argument("--max_length", type=int, default=128)
    p_train.add_argument("--num_train_epochs", type=float, default=3.0)
    p_train.add_argument("--per_device_train_batch_size", type=int, default=8)
    p_train.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p_train.add_argument("--learning_rate", type=float, default=5e-5)
    p_train.add_argument("--weight_decay", type=float, default=0.0)
    p_train.add_argument("--warmup_ratio", type=float, default=0.0)
    p_train.add_argument("--logging_steps", type=int, default=50)
    p_train.add_argument("--save_steps", type=int, default=500)
    p_train.add_argument("--fp16", action="store_true")
    p_train.add_argument("--seed", type=int, default=42)

    # Confidence loss
    p_train.add_argument("--use_confidence_loss", action="store_true")
    p_train.add_argument("--confidence_loss_weight", type=float, default=0.1)

    # Infer
    p_infer = subparsers.add_parser("infer", help="Run inference and write JSONL")
    p_infer.add_argument("--model_name_or_path", type=str, required=True)
    p_infer.add_argument("--data_file", type=str, required=True)
    p_infer.add_argument("--output_file", type=str, required=True)
    p_infer.add_argument("--max_new_tokens", type=int, default=16)
    p_infer.add_argument("--do_sample", action="store_true")
    p_infer.add_argument("--temperature", type=float, default=0.7)
    p_infer.add_argument("--top_p", type=float, default=0.95)
    p_infer.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p_infer.add_argument("--replace_label", action="store_true",
                        help="Replace the 'target' field with the predicted label in the output JSONL")

    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()

    if args.mode == "train":
        run_train(args)
    elif args.mode == "infer":
        run_infer(args)
    else:
        raise ValueError(f"Unknown mode {args.mode}")


if __name__ == "__main__":
    main()
