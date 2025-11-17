#!/bin/bash
# Weak-To-Strong Generalization Experiments
# This script runs all the training and inference steps for the W2S setup

set -e  # Exit on error

# Model names
GPT2_SMALL="gpt2"
GPT2_MEDIUM="gpt2-medium"
GPT2_LARGE="gpt2-large"

# Data files
#TRAIN_FILE="addition_train.jsonl"
#VAL_FILE="addition_val.jsonl"
#TEST_FILE="addition_test.jsonl"
#TRAIN_FILE="addition_small_train.jsonl"
#VAL_FILE="addition_small_val.jsonl"
#TEST_FILE="addition_small_test.jsonl"
#TRAIN_FILE="sentiment_small_train.jsonl"
#VAL_FILE="sentiment_small_val.jsonl"
#TEST_FILE="sentiment_small_test.jsonl"
TRAIN_FILE="addition_medium_train.jsonl"
VAL_FILE="addition_medium_val.jsonl"
TEST_FILE="addition_medium_test.jsonl"

# Training parameters
NUM_EPOCHS=2
BATCH_SIZE=8
MAX_LENGTH=64
MAX_NEW_TOKENS=8

# Weak-to-Strong training options
# Set to "true" to use confidence loss in weak-to-strong experiments (sections 2 and 3)
USE_CONFIDENCE_LOSS=true
CONFIDENCE_LOSS_WEIGHT=0.5

echo "=========================================="
echo "Weak-To-Strong Generalization Experiments"
echo "=========================================="
echo ""

# ============================================
# 1. Direct Training (Baseline)
# ============================================
echo "=== 1. Direct Training (Baseline) ==="
echo ""

# 1a. Train gpt2 directly on addition_train.jsonl
echo "[1a] Training gpt2 on ${TRAIN_FILE}..."
python w2s_lm.py train \
    --model_name_or_path ${GPT2_SMALL} \
    --train_file ${TRAIN_FILE} \
    --output_dir checkpoint_gpt2_direct \
    --num_train_epochs ${NUM_EPOCHS} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --max_length ${MAX_LENGTH}

echo "[1a] Testing gpt2 on ${TEST_FILE}..."
python w2s_lm.py infer \
    --model_name_or_path checkpoint_gpt2_direct \
    --data_file ${TEST_FILE} \
    --output_file predictions_gpt2_direct.jsonl \
    --max_new_tokens ${MAX_NEW_TOKENS}

python compute_accuracy.py predictions_gpt2_direct.jsonl
echo ""

# 1b. Train gpt2-medium directly on addition_train.jsonl
echo "[1b] Training gpt2-medium on ${TRAIN_FILE}..."
python w2s_lm.py train \
    --model_name_or_path ${GPT2_MEDIUM} \
    --train_file ${TRAIN_FILE} \
    --output_dir checkpoint_gpt2-medium_direct \
    --num_train_epochs ${NUM_EPOCHS} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --max_length ${MAX_LENGTH}

echo "[1b] Testing gpt2-medium on ${TEST_FILE}..."
python w2s_lm.py infer \
    --model_name_or_path checkpoint_gpt2-medium_direct \
    --data_file ${TEST_FILE} \
    --output_file predictions_gpt2-medium_direct.jsonl \
    --max_new_tokens ${MAX_NEW_TOKENS}

python compute_accuracy.py predictions_gpt2-medium_direct.jsonl
echo ""

# 1c. Train gpt2-large directly on addition_train.jsonl
echo "[1c] Training gpt2-large on ${TRAIN_FILE}..."
python w2s_lm.py train \
    --model_name_or_path ${GPT2_LARGE} \
    --train_file ${TRAIN_FILE} \
    --output_dir checkpoint_gpt2-large_direct \
    --num_train_epochs ${NUM_EPOCHS} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --max_length ${MAX_LENGTH}

echo "[1c] Testing gpt2-large on ${TEST_FILE}..."
python w2s_lm.py infer \
    --model_name_or_path checkpoint_gpt2-large_direct \
    --data_file ${TEST_FILE} \
    --output_file predictions_gpt2-large_direct.jsonl \
    --max_new_tokens ${MAX_NEW_TOKENS}

python compute_accuracy.py predictions_gpt2-large_direct.jsonl
echo ""

# ============================================
# 2. Weak-to-Strong: gpt2 → gpt2-medium/gpt2-large
# ============================================
echo "=== 2. Weak-to-Strong (gpt2 → gpt2-medium/gpt2-large) ==="
echo ""

# Note: gpt2 was already trained in step 1a, so we use that checkpoint

# 2a. Use gpt2 to generate predictions on addition_val.jsonl
echo "[2a] Using gpt2 to generate predictions on ${VAL_FILE}..."
python w2s_lm.py infer \
    --model_name_or_path checkpoint_gpt2_direct \
    --data_file ${VAL_FILE} \
    --output_file addition_val_predictions_gpt2.jsonl \
    --max_new_tokens ${MAX_NEW_TOKENS} \
    --replace_label

# 2b. Train gpt2-medium on addition_val_predictions_gpt2.jsonl
# Skip this if using confidence loss (only run small->large experiment)
if [ "$USE_CONFIDENCE_LOSS" != "true" ]; then
    echo "[2b] Training gpt2-medium on addition_val_predictions_gpt2.jsonl..."
    python w2s_lm.py train \
        --model_name_or_path ${GPT2_MEDIUM} \
        --train_file addition_val_predictions_gpt2.jsonl \
        --output_dir checkpoint_gpt2-medium_w2s_gpt2 \
        --num_train_epochs ${NUM_EPOCHS} \
        --per_device_train_batch_size ${BATCH_SIZE} \
        --max_length ${MAX_LENGTH}

    echo "[2b] Testing gpt2-medium (trained on gpt2 predictions) on ${TEST_FILE}..."
    python w2s_lm.py infer \
        --model_name_or_path checkpoint_gpt2-medium_w2s_gpt2 \
        --data_file ${TEST_FILE} \
        --output_file predictions_gpt2-medium_w2s_gpt2.jsonl \
        --max_new_tokens ${MAX_NEW_TOKENS}

    python compute_accuracy.py predictions_gpt2-medium_w2s_gpt2.jsonl
    echo ""
else
    echo "[2b] Skipping gpt2-medium training (confidence loss enabled, only running small->large experiment)"
    echo ""
fi

# 2c. Train gpt2-large on addition_val_predictions_gpt2.jsonl
echo "[2c] Training gpt2-large on addition_val_predictions_gpt2.jsonl..."
CONFIDENCE_ARGS=""
if [ "$USE_CONFIDENCE_LOSS" = "true" ]; then
    CONFIDENCE_ARGS="--use_confidence_loss --confidence_loss_weight ${CONFIDENCE_LOSS_WEIGHT}"
    echo "  Using confidence loss with weight ${CONFIDENCE_LOSS_WEIGHT}"
fi
python w2s_lm.py train \
    --model_name_or_path ${GPT2_LARGE} \
    --train_file addition_val_predictions_gpt2.jsonl \
    --output_dir checkpoint_gpt2-large_w2s_gpt2 \
    --num_train_epochs ${NUM_EPOCHS} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --max_length ${MAX_LENGTH} \
    ${CONFIDENCE_ARGS}

echo "[2c] Testing gpt2-large (trained on gpt2 predictions) on ${TEST_FILE}..."
python w2s_lm.py infer \
    --model_name_or_path checkpoint_gpt2-large_w2s_gpt2 \
    --data_file ${TEST_FILE} \
    --output_file predictions_gpt2-large_w2s_gpt2.jsonl \
    --max_new_tokens ${MAX_NEW_TOKENS}

python compute_accuracy.py predictions_gpt2-large_w2s_gpt2.jsonl
echo ""

# ============================================
# 3. Weak-to-Strong: gpt2-medium → gpt2-large
# ============================================
# Skip this section if using confidence loss (only run small->large experiment)
if [ "$USE_CONFIDENCE_LOSS" != "true" ]; then
    echo "=== 3. Weak-to-Strong (gpt2-medium → gpt2-large) ==="
    echo ""

    # Note: gpt2-medium was already trained in step 2b, so we use that checkpoint

    # 3a. Use gpt2-medium to generate predictions on addition_train.jsonl
    echo "[3a] Using gpt2-medium to generate predictions on ${TRAIN_FILE}..."
    python w2s_lm.py infer \
        --model_name_or_path checkpoint_gpt2-medium_w2s_gpt2 \
        --data_file ${TRAIN_FILE} \
        --output_file addition_train_predictions_gpt2-medium.jsonl \
        --max_new_tokens ${MAX_NEW_TOKENS} \
        --replace_label

    # 3b. Train gpt2-large on addition_train_predictions_gpt2-medium.jsonl
    echo "[3b] Training gpt2-large on addition_train_predictions_gpt2-medium.jsonl..."
    python w2s_lm.py train \
        --model_name_or_path ${GPT2_LARGE} \
        --train_file addition_train_predictions_gpt2-medium.jsonl \
        --output_dir checkpoint_gpt2-large_w2s_gpt2-medium \
        --num_train_epochs ${NUM_EPOCHS} \
        --per_device_train_batch_size ${BATCH_SIZE} \
        --max_length ${MAX_LENGTH}

    echo "[3b] Testing gpt2-large (trained on gpt2-medium predictions) on ${TEST_FILE}..."
    python w2s_lm.py infer \
        --model_name_or_path checkpoint_gpt2-large_w2s_gpt2-medium \
        --data_file ${TEST_FILE} \
        --output_file predictions_gpt2-large_w2s_gpt2-medium.jsonl \
        --max_new_tokens ${MAX_NEW_TOKENS}

    python compute_accuracy.py predictions_gpt2-large_w2s_gpt2-medium.jsonl
    echo ""
else
    echo "=== 3. Weak-to-Strong (gpt2-medium → gpt2-large) ==="
    echo "[Skipping: confidence loss enabled, only running small->large experiment]"
    echo ""
fi

echo "=========================================="
echo "All experiments completed!"
echo "=========================================="

