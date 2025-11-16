import os
import sys
import os
import json
import tempfile
from typing import List, Dict

import pytest

# Ensure project root is on sys.path for direct module import
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import gen_addition_dataset as gad


def test_carry_positions_basic():
    # 9 + 1 -> carry at ones (position 0)
    assert gad.carry_positions(9, 1) == [0]
    # 95 + 7 -> carry at ones only
    assert gad.carry_positions(95, 7) == [0, 1]
    # 55 + 55 -> carry at ones and tens
    assert gad.carry_positions(55, 55) == [0, 1]
    # 123 + 456 -> no carry
    assert gad.carry_positions(123, 456) == []


def test_sample_uniform_int_respects_digits(monkeypatch):
    # d == 1 includes 0..9
    seen = set()
    for _ in range(200):
        v = gad.sample_uniform_int(1)
        assert 0 <= v <= 9
        seen.add(v)
    assert seen  # should have sampled some coverage

    # d > 1 must not have leading zeros and must be in [10^(d-1), 10^d - 1]
    for d in (2, 3, 6):
        for _ in range(200):
            v = gad.sample_uniform_int(d)
            assert 10 ** (d - 1) <= v <= 10 ** d - 1
            assert len(str(v)) == d


@pytest.mark.parametrize("d", [1, 2, 3, 6])
def test_sample_pair_no_carry_has_no_carry(d):
    a, b = gad.sample_pair_no_carry(d)
    # Ensure exact digit lengths
    assert len(str(a)) == d
    assert len(str(b)) == d
    assert gad.carry_positions(a, b) == []


@pytest.mark.parametrize("d", [1, 2, 3, 6])
def test_sample_pair_with_carry_has_at_least_one_carry(d):
    a, b = gad.sample_pair_with_carry(d)
    assert len(str(a)) == d
    assert len(str(b)) == d
    cps = gad.carry_positions(a, b)
    assert len(cps) >= 1


def test_make_example_fields():
    a, b = 123, 456
    ex = gad.make_example(a, b)
    assert ex["a"] == a
    assert ex["b"] == b
    assert ex["sum"] == a + b
    assert ex["a_str"] == str(a)
    assert ex["b_str"] == str(b)
    assert ex["sum_str"] == str(a + b)
    assert ex["prompt"] == f"{a} + {b} ="
    assert ex["answer"] == str(a + b)
    # Difficulty matches carry
    if ex["carry_positions"]:
        assert ex["carry_any"] is True
        assert ex["difficulty"] == "hard"
    else:
        assert ex["carry_any"] is False
        assert ex["difficulty"] == "easy"


def test_generate_dataset_uniform_random_seeded_reproducible():
    rows1 = gad.generate_dataset(n=50, min_digits=2, max_digits=4, target_carry_rate=None, seed=42)
    rows2 = gad.generate_dataset(n=50, min_digits=2, max_digits=4, target_carry_rate=None, seed=42)
    assert rows1 == rows2
    # Check digit bounds
    for r in rows1:
        assert 2 <= len(r["a_str"]) <= 4
        assert 2 <= len(r["b_str"]) <= 4
        assert int(r["answer"]) == r["sum"]


@pytest.mark.parametrize("balance", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_generate_dataset_balanced_carry_rate_exact(balance):
    n = 200
    rows = gad.generate_dataset(n=n, min_digits=2, max_digits=5, target_carry_rate=balance, seed=123)
    num_carry = sum(1 for r in rows if r["carry_any"])
    assert num_carry == round(n * balance)
    # Min/max digits respected
    for r in rows:
        assert 2 <= len(r["a_str"]) <= 5
        assert 2 <= len(r["b_str"]) <= 5


def test_split_rows_two_way():
    rows = [{"i": i} for i in range(100)]
    a, b = gad.split_rows(rows, [0.8, 0.2])
    assert len(a) == 80
    assert len(b) == 20
    # Order preserved
    assert a[0]["i"] == 0 and a[-1]["i"] == 79
    assert b[0]["i"] == 80 and b[-1]["i"] == 99


def test_split_rows_three_way():
    rows = [{"i": i} for i in range(100)]
    a, b, c = gad.split_rows(rows, [0.7, 0.2, 0.1])
    assert len(a) == 70
    assert len(b) == 20
    assert len(c) == 10
    # Order preserved across splits
    assert a[-1]["i"] == 69
    assert b[0]["i"] == 70 and b[-1]["i"] == 89
    assert c[0]["i"] == 90 and c[-1]["i"] == 99


def test_write_jsonl_and_csv_roundtrip():
    # Create a small deterministic dataset
    rows = gad.generate_dataset(n=5, min_digits=2, max_digits=3, target_carry_rate=0.4, seed=7)

    # JSONL
    with tempfile.TemporaryDirectory() as td:
        jsonl_path = os.path.join(td, "out.jsonl")
        gad.write_jsonl(jsonl_path, rows)
        loaded: List[Dict] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                loaded.append(json.loads(line))
        assert len(loaded) == len(rows)
        assert all("a" in r and "b" in r and "sum" in r for r in loaded)

        # CSV
        csv_path = os.path.join(td, "out.csv")
        gad.write_csv(csv_path, rows)
        # Read back and ensure header + rows count
        with open(csv_path, "r", encoding="utf-8") as f:
            content = f.read().strip().splitlines()
        assert len(content) == len(rows) + 1  # header + rows
        header = content[0].split(",")
        expected_fields = ["a","b","sum","a_str","b_str","sum_str","carry_any","carry_positions","difficulty","prompt","answer"]
        assert header == expected_fields


def test_split_rows_invalid_sum_assertion():
    rows = [{"i": 0}]
    with pytest.raises(AssertionError):
        gad.split_rows(rows, [0.6, 0.3])  # sums to 0.9, not 1.0


