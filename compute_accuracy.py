#!/usr/bin/env python3
"""
Compute accuracy from inference output JSONL.

The input JSONL should have:
- "target_label": predicted target
- "target": ground truth target
- "carry_any": boolean indicating if the addition requires carry

Outputs:
- Overall accuracy
- Accuracy on examples with carry_any=True
- Accuracy on examples with carry_any=False
"""

import argparse
import json
from typing import List, Dict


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


def normalize_number(s: str) -> str:
    """Normalize number string for comparison (strip whitespace)."""
    return str(s).strip()


def compute_accuracy(predictions: List[Dict], ground_truth_field: str = "target") -> Dict[str, float]:
    """
    Compute accuracy metrics.
    
    Args:
        predictions: List of dicts with "target_label" and ground_truth_field
        ground_truth_field: Field name for ground truth (default: "target")
    
    Returns:
        Dict with accuracy metrics
    """
    total = len(predictions)
    if total == 0:
        return {
            "overall": 0.0,
            "carry_any_true": 0.0,
            "carry_any_false": 0.0,
            "total_examples": 0,
            "carry_any_true_count": 0,
            "carry_any_false_count": 0,
        }
    
    correct = 0
    carry_true_correct = 0
    carry_true_total = 0
    carry_false_correct = 0
    carry_false_total = 0
    
    for ex in predictions:
        if "target_label" not in ex:
            raise ValueError(f"Missing 'target_label' field in example: {ex}")
        if ground_truth_field not in ex:
            raise ValueError(f"Missing '{ground_truth_field}' field in example: {ex}")
        
        predicted = normalize_number(ex["target_label"])
        ground_truth = normalize_number(ex[ground_truth_field])
        
        is_correct = predicted == ground_truth
        if is_correct:
            correct += 1
        
        # Check carry_any field if present
        if "carry_any" in ex:
            carry_any = ex["carry_any"]
            if carry_any:
                carry_true_total += 1
                if is_correct:
                    carry_true_correct += 1
            else:
                carry_false_total += 1
                if is_correct:
                    carry_false_correct += 1
    
    results = {
        "overall": correct / total if total > 0 else 0.0,
        "total_examples": total,
    }
    
    if carry_true_total > 0:
        results["carry_any_true"] = carry_true_correct / carry_true_total
        results["carry_any_true_count"] = carry_true_total
    else:
        results["carry_any_true"] = 0.0
        results["carry_any_true_count"] = 0
    
    if carry_false_total > 0:
        results["carry_any_false"] = carry_false_correct / carry_false_total
        results["carry_any_false_count"] = carry_false_total
    else:
        results["carry_any_false"] = 0.0
        results["carry_any_false_count"] = 0
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compute accuracy from inference output JSONL"
    )
    parser.add_argument(
        "input_file",
        type=str,
        help="Input JSONL file with predictions (must have 'target_label' and 'target' fields)",
    )
    parser.add_argument(
        "--ground-truth-field",
        type=str,
        default="target",
        help="Field name for ground truth (default: 'target')",
    )
    args = parser.parse_args()
    
    print(f"Reading predictions from {args.input_file}")
    predictions = read_jsonl(args.input_file)
    print(f"Loaded {len(predictions)} examples")
    
    results = compute_accuracy(predictions, args.ground_truth_field)
    
    print("\n" + "=" * 60)
    print("ACCURACY RESULTS")
    print("=" * 60)
    print(f"\nOverall Accuracy: {results['overall']:.4f} ({results['total_examples']} examples)")
    
    if results["carry_any_true_count"] > 0:
        print(
            f"\nAccuracy (carry_any=True): {results['carry_any_true']:.4f} "
            f"({results['carry_any_true_count']} examples)"
        )
    
    if results["carry_any_false_count"] > 0:
        print(
            f"Accuracy (carry_any=False): {results['carry_any_false']:.4f} "
            f"({results['carry_any_false_count']} examples)"
        )
    
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

