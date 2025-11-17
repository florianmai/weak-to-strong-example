#!/usr/bin/env python3
"""
Generate IMDB sentiment dataset from HuggingFace and split into train/val/test.

The output format is compatible with w2s_lm.py, with fields:
- "input": the review text
- "target": "positive" or "negative"

Usage:
    python gen_sentiment_dataset.py --splits 0.98 0.01 0.01 --out imdb.jsonl
    python gen_sentiment_dataset.py --splits 0.8 0.2 --out imdb.jsonl
"""

import argparse
import json
import random
from typing import List, Dict

try:
    from datasets import load_dataset
except ImportError:
    raise ImportError(
        "The 'datasets' library is required. Install it with: pip install datasets"
    )


def read_jsonl(path: str) -> List[Dict]:
    """Read JSONL file."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def write_jsonl(path: str, rows: List[Dict]):
    """Write JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: str, rows: List[Dict]):
    """Write CSV file."""
    import csv
    
    if not rows:
        return
    
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def truncate_to_words(text: str, max_words: int = 300) -> str:
    """
    Truncate text to a maximum number of words.
    
    Args:
        text: Input text
        max_words: Maximum number of words to keep
    
    Returns:
        Truncated text (with trailing spaces stripped)
    """
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    truncated_words = words[:max_words]
    return " ".join(truncated_words)


def make_example(text: str, label: int, max_words: int = 300) -> Dict:
    """
    Create an example in the format compatible with w2s_lm.py.
    
    Args:
        text: The review text
        label: 0 for negative, 1 for positive
        max_words: Maximum number of words to keep (default: 300)
    
    Returns:
        Dict with "input" and "target" fields
    """
    target = "positive" if label == 1 else "negative"
    truncated_text = truncate_to_words(text.strip(), max_words=max_words)
    return {
        "input": truncated_text,
        "target": target,
    }


def load_imdb_dataset():
    """
    Load IMDB dataset from HuggingFace.
    
    Returns:
        Tuple of (train_dataset, test_dataset)
    """
    print("Loading IMDB dataset from HuggingFace...")
    dataset = load_dataset("imdb")
    
    train_data = dataset["train"]
    test_data = dataset["test"]
    
    print(f"Loaded {len(train_data)} training examples")
    print(f"Loaded {len(test_data)} test examples")
    
    return train_data, test_data


def convert_to_examples(dataset, seed: int = None, max_words: int = 300) -> List[Dict]:
    """
    Convert HuggingFace dataset to list of examples.
    
    Args:
        dataset: HuggingFace dataset
        seed: Random seed for shuffling (if None, don't shuffle)
        max_words: Maximum number of words to keep per example (default: 300)
    
    Returns:
        List of example dicts with "input" and "target"
    """
    examples = []
    for item in dataset:
        text = item["text"]
        label = item["label"]
        examples.append(make_example(text, label, max_words=max_words))
    
    if seed is not None:
        random.seed(seed)
        random.shuffle(examples)
    
    return examples


def split_rows(rows: List[Dict], splits: List[float]):
    """
    Split rows according to given fractions.
    
    Args:
        rows: List of examples
        splits: List of fractions that should sum to 1.0 (2 or 3 splits)
    
    Returns:
        Tuple of split datasets
    """
    assert abs(sum(splits) - 1.0) < 1e-6 and len(splits) in (2, 3)
    n = len(rows)
    i1 = int(n * splits[0])
    
    if len(splits) == 2:
        return rows[:i1], rows[i1:]
    
    i2 = i1 + int(n * splits[1])
    return rows[:i1], rows[i1:i2], rows[i2:]


def main():
    ap = argparse.ArgumentParser(
        description="Generate IMDB sentiment dataset from HuggingFace and split into train/val/test"
    )
    ap.add_argument(
        "--splits",
        type=float,
        nargs="+",
        default=[0.98, 0.01, 0.01],
        help="Split fractions for train/val/test (default: 0.98 0.01 0.01). "
             "Can use 2 splits for train/test only.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling (default: 42)",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="imdb.jsonl",
        help="Output file base name (default: imdb.jsonl)",
    )
    ap.add_argument(
        "--format",
        choices=["jsonl", "csv"],
        default="jsonl",
        help="Output format (default: jsonl)",
    )
    ap.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum number of examples to use from train/test sets (default: None = use all). "
             "Deprecated: use --max-train-examples, --max-val-examples, --max-test-examples instead.",
    )
    ap.add_argument(
        "--max-train-examples",
        type=int,
        default=None,
        help="Maximum number of examples to use from training set (default: None = use all)",
    )
    ap.add_argument(
        "--max-val-examples",
        type=int,
        default=None,
        help="Maximum number of examples to use for validation set (default: None = use all)",
    )
    ap.add_argument(
        "--max-test-examples",
        type=int,
        default=None,
        help="Maximum number of examples to use from test set (default: None = use all)",
    )
    ap.add_argument(
        "--max-words",
        type=int,
        default=300,
        help="Maximum number of words per input text (default: 300)",
    )
    args = ap.parse_args()

    # Load IMDB dataset
    train_data, test_data = load_imdb_dataset()

    # Convert to examples
    print(f"Converting training data (truncating to {args.max_words} words max)...")
    train_examples = convert_to_examples(train_data, seed=args.seed, max_words=args.max_words)
    
    print(f"Converting test data (truncating to {args.max_words} words max)...")
    test_examples = convert_to_examples(test_data, seed=args.seed, max_words=args.max_words)

    # Limit examples if requested
    # Backward compatibility: if --max-examples is set, use it for both train and test
    if args.max_examples is not None:
        if args.max_train_examples is None:
            args.max_train_examples = args.max_examples
        if args.max_test_examples is None:
            args.max_test_examples = args.max_examples
    
    if args.max_train_examples is not None:
        train_examples = train_examples[:args.max_train_examples]
        print(f"Limited training set to {args.max_train_examples} examples")
    
    if args.max_test_examples is not None:
        test_examples = test_examples[:args.max_test_examples]
        print(f"Limited test set to {args.max_test_examples} examples")

    # Split training data according to splits
    if len(args.splits) == 3:
        # Split train into train/val/test
        # splits[0] and splits[1] are used for train/val from training data
        # splits[2] is ignored since we use the original test set
        train_val_split = args.splits[0] + args.splits[1]
        train_split_ratio = args.splits[0] / train_val_split
        val_split_ratio = args.splits[1] / train_val_split
        
        train_split, val_split = split_rows(
            train_examples, [train_split_ratio, val_split_ratio]
        )
        
        # Limit validation examples if requested
        if args.max_val_examples is not None and len(val_split) > args.max_val_examples:
            val_split = val_split[:args.max_val_examples]
            print(f"  Limited validation set to {args.max_val_examples} examples")
        
        print(f"\nSplit training data:")
        print(f"  Train: {len(train_split)} examples ({args.splits[0]*100:.1f}% of original train)")
        print(f"  Val: {len(val_split)} examples ({args.splits[1]*100:.1f}% of original train)")
        
        print(f"\nUsing original test set: {len(test_examples)} examples")
        
        # Write splits
        base_name = args.out.replace(".jsonl", "").replace(".csv", "")
        
        if args.format == "jsonl":
            write_jsonl(f"{base_name}_train.jsonl", train_split)
            write_jsonl(f"{base_name}_val.jsonl", val_split)
            write_jsonl(f"{base_name}_test.jsonl", test_examples)
        else:
            write_csv(f"{base_name}_train.csv", train_split)
            write_csv(f"{base_name}_val.csv", val_split)
            write_csv(f"{base_name}_test.csv", test_examples)
        
        print(f"\nWrote: {base_name}_train.{args.format}, {base_name}_val.{args.format}, {base_name}_test.{args.format}")
    
    elif len(args.splits) == 2:
        # Split train into train/val, use original test as test
        train_split, val_split = split_rows(train_examples, args.splits)
        
        # Limit validation examples if requested
        if args.max_val_examples is not None and len(val_split) > args.max_val_examples:
            val_split = val_split[:args.max_val_examples]
            print(f"  Limited validation set to {args.max_val_examples} examples")
        
        print(f"\nSplit training data:")
        print(f"  Train: {len(train_split)} examples")
        print(f"  Val: {len(val_split)} examples")
        print(f"\nUsing original test set: {len(test_examples)} examples")
        
        # Write splits
        base_name = args.out.replace(".jsonl", "").replace(".csv", "")
        
        if args.format == "jsonl":
            write_jsonl(f"{base_name}_train.jsonl", train_split)
            write_jsonl(f"{base_name}_val.jsonl", val_split)
            write_jsonl(f"{base_name}_test.jsonl", test_examples)
        else:
            write_csv(f"{base_name}_train.csv", train_split)
            write_csv(f"{base_name}_val.csv", val_split)
            write_csv(f"{base_name}_test.csv", test_examples)
        
        print(f"\nWrote: {base_name}_train.{args.format}, {base_name}_val.{args.format}, {base_name}_test.{args.format}")
    
    else:
        raise ValueError(f"Expected 2 or 3 splits, got {len(args.splits)}")


if __name__ == "__main__":
    main()

