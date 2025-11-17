# Weak-to-Strong Generalization Experiments

This repository implements a small-scale reproduction of the weak-to-strong generalization findings from [Burns et al. 2023](https://openai.com/index/weak-to-strong-generalization/) (OpenAI). The core idea is that a smaller, weaker model can effectively supervise a larger, stronger model, allowing the strong model to exceed the weak model's capabilities even when trained on the weak model's predictions.

## Overview

Weak-to-strong generalization (W2S) is a phenomenon where a strong AI model trained on labels from a weak supervisor AI improves in performance over the weak supervisor alone.
[Shin et al. 2024](https://arxiv.org/abs/2412.03881) attribute this to the presence of easy patterns that a weak AI learns from and hard patterns that only a strong AI can learn from.
W2S then happens by learning from examples that have both easy and hard patterns present in an example. 
This codebase investigates weak-to-strong generalization using GPT-2 variants (gpt2, gpt2-medium, gpt2-large) on two tasks: One where W2S is expected to occur, and one where it doesn't.
- **Sentiment Analysis**: IMDB movie review sentiment classification. Since this is a classical NLP task with easy, word-frequency-based patterns and harder patterns based on semantic understanding, we expect W2S generalization to be strong.
- **Addition**: Multi-digit addition problems. Since this task does not have easy and hard patterns (just correct and incorrect additions), we do not expect W2S generalization to work here.

Our experiments confirm our hypotheses above.

## Setup

### Prerequisites

- Python 3.8+
- PyTorch
- Transformers library
- Datasets library (for sentiment dataset generation)
- Pytest (for running tests)

### Installation

```bash
pip install torch transformers datasets pytest
```

## Usage

### Step 1: Generate Datasets

First, generate the training/validation/test datasets using one of the dataset generation scripts.

#### For Addition Dataset

```bash
python gen_addition_dataset.py \
    --n 5000 \
    --min-digits 2 \
    --max-digits 4 \
    --balance 0.5 \
    --seed 42 \
    --out addition.jsonl \
    --splits 0.45 0.45 0.1
```

This creates:
- `addition_train.jsonl` (80% of data)
- `addition_val.jsonl` (10% of data)
- `addition_test.jsonl` (10% of data)

#### For Sentiment Dataset

```bash
python gen_sentiment_dataset.py \
    --splits 0.8 0.1 0.1 \
    --seed 42 \
    --out sentiment.jsonl \
    --max-train-examples 5000 \
    --max-val-examples 5000 \
    --max-test-examples 1000 \
    --max-words 300
```

This creates:
- `sentiment_train.jsonl`
- `sentiment_val.jsonl`
- `sentiment_test.jsonl`

### Step 2: Run Experiments

After generating the datasets, edit `run_w2s_experiments.sh` to set the appropriate data file paths:

```bash
# Edit these lines in run_w2s_experiments.sh
TRAIN_FILE="addition_train.jsonl"  # or sentiment_train.jsonl
VAL_FILE="addition_val.jsonl"      # or sentiment_val.jsonl
TEST_FILE="addition_test.jsonl"    # or sentiment_test.jsonl
```

Adjust other parameters as needed:
- `NUM_EPOCHS`: Number of training epochs
- `BATCH_SIZE`: Training batch size
- `MAX_LENGTH`: Maximum sequence length
- `USE_CONFIDENCE_LOSS`: Set to `true` to enable confidence loss in weak-to-strong experiments
- `CONFIDENCE_LOSS_WEIGHT`: Weight for confidence loss (default: 0.5)

Then run the experiments:

```bash
./run_w2s_experiments.sh
```

### What the Script Does

The script runs three sets of experiments:

1. **Direct Training (Baseline)**: Train gpt2, gpt2-medium, and gpt2-large directly on the training data
2. **Weak-to-Strong (gpt2 → larger models)**: 
   - Use trained gpt2 to generate predictions on validation data
   - Train gpt2-medium and gpt2-large on these predictions
3. **Weak-to-Strong (gpt2-medium → gpt2-large)**:
   - Use trained gpt2-medium to generate predictions on training data
   - Train gpt2-large on these predictions

When `USE_CONFIDENCE_LOSS=true`, only the small→large experiment (section 2c) runs, skipping the medium model training.

### Step 3: Evaluate Results

After inference, accuracy is automatically computed using `compute_accuracy.py`. For manual evaluation:

```bash
python compute_accuracy.py predictions_gpt2_direct.jsonl
```

This outputs the overall accuracy.

## Project Structure

```
w2s/
├── gen_addition_dataset.py      # Generate addition problem datasets
├── gen_sentiment_dataset.py     # Generate IMDB sentiment datasets
├── w2s_lm.py                    # Training and inference script
├── compute_accuracy.py          # Accuracy computation script
├── run_w2s_experiments.sh       # Main experiment runner
├── tests/
│   └── test_gen_addition_dataset.py  # Unit tests
└── README.md                    # This file
```

## Key Features

- **Flexible dataset generation**: Support for both addition and sentiment tasks
- **Weak-to-strong training**: Train larger models on smaller model predictions
- **Confidence loss**: Optional confidence regularization for weak-to-strong experiments
- **Comprehensive evaluation**: Accuracy metrics with breakdowns by difficulty/sentiment

## Testing

Run unit tests for the addition dataset generator:

```bash
pytest tests/test_gen_addition_dataset.py -v
```

## References

- Burns, C., et al. (2023). "Weak-to-Strong Generalization". OpenAI. https://openai.com/index/weak-to-strong-generalization/

