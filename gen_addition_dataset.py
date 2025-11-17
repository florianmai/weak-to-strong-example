#!/usr/bin/env python3
# gen_addition_dataset.py
import argparse, csv, json, math, random
from typing import List, Tuple, Dict

def carry_positions(a: int, b: int) -> List[int]:
    """Return 0-based positions from the right where a carry occurs."""
    pos, carries = 0, []
    carry = 0
    while a > 0 or b > 0 or carry:
        da, db = a % 10, b % 10
        s = da + db + carry
        if s >= 10:
            carries.append(pos)
        carry = 1 if s >= 10 else 0
        a //= 10; b //= 10; pos += 1
    return carries

def sample_len(min_digits: int, max_digits: int) -> int:
    return random.randint(min_digits, max_digits)

def sample_uniform_int(d: int) -> int:
    """Sample a non-negative integer with exactly d digits (no leading zeros)."""
    if d == 1:
        return random.randint(0, 9)
    low = 10 ** (d - 1)
    high = 10 ** d - 1
    return random.randint(low, high)

def sample_pair_random(min_digits: int, max_digits: int) -> Tuple[int, int]:
    return sample_uniform_int(sample_len(min_digits, max_digits)), \
           sample_uniform_int(sample_len(min_digits, max_digits))

def sample_pair_no_carry(d: int) -> Tuple[int, int]:
    """Construct two d-digit numbers with guaranteed no carry anywhere."""
    a_digits, b_digits = [], []
    for i in range(d):
        if i == d - 1:
            # most significant digit: ensure both are non-zero and sum <= 9
            # choose a in [1,8] so that there exists b in [1, 9-a]
            da = random.randint(1, 8)
            db = random.randint(1, 9 - da)
        else:
            da = random.randint(0, 9)
            db = random.randint(0, 9 - da)
        a_digits.append(da); b_digits.append(db)
    # a_digits/b_digits collected from LSD (index 0) to MSD (index d-1),
    # so reverse to form the correct numeric order.
    a = int("".join(map(str, reversed(a_digits))))
    b = int("".join(map(str, reversed(b_digits))))
    return a, b

def sample_pair_with_carry(d: int) -> Tuple[int, int]:
    """Construct two d-digit numbers with at least one carry (not necessarily only one)."""
    while True:
        # start with random digits
        a_digits = [random.randint(0, 9) for _ in range(d)]
        b_digits = [random.randint(0, 9) for _ in range(d)]
        # ensure both numbers are d-digit (MS digits non-zero)
        if a_digits[0] == 0:
            a_digits[0] = random.randint(1, 9)
        if b_digits[0] == 0:
            b_digits[0] = random.randint(1, 9)
        # force at least one carry at a random position j (from right, but position-agnostic here)
        j = random.randrange(d)             # index from 0..d-1 (MSD at 0)
        # translate to least-significant indexing
        i = d - 1 - j                       # i=0 is LSD
        need = 10 - a_digits[i]
        b_digits[i] = random.randint(max(need, 1), 9) if need <= 9 else 9
        # build ints
        a = int("".join(map(str, a_digits)))
        b = int("".join(map(str, b_digits)))
        if carry_positions(a, b):
            return a, b

def make_example(a: int, b: int) -> Dict:
    s = a + b
    cps = carry_positions(a, b)
    prompt = f"{a} + {b}"
    return {
        "a": a,
        "b": b,
        "sum": s,
        "a_str": str(a),
        "b_str": str(b),
        "sum_str": str(s),
        "carry_any": len(cps) > 0,
        "carry_positions": cps,  # positions from the right (0 = ones place)
        "difficulty": "hard" if cps else "easy",
        "prompt": prompt,
        "answer": str(s),
        "input": prompt,  # for w2s_lm.py compatibility
        "target": str(s),  # for w2s_lm.py compatibility
    }

def generate_dataset(n: int, min_digits: int, max_digits: int,
                     target_carry_rate: float = None, seed: int = 0) -> List[Dict]:
    random.seed(seed)
    data = []
    if target_carry_rate is None:
        for _ in range(n):
            a, b = sample_pair_random(min_digits, max_digits)
            data.append(make_example(a, b))
        return data

    # Balanced/controlled mixture via constructive sampling
    n_carry = round(n * target_carry_rate)
    n_nocarry = n - n_carry
    # sample lengths
    for _ in range(n_nocarry):
        d = sample_len(min_digits, max_digits)
        a, b = sample_pair_no_carry(d)
        data.append(make_example(a, b))
    for _ in range(n_carry):
        d = sample_len(min_digits, max_digits)
        a, b = sample_pair_with_carry(d)
        data.append(make_example(a, b))
    random.shuffle(data)
    return data

def write_jsonl(path: str, rows: List[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def write_csv(path: str, rows: List[Dict]):
    fields = ["a","b","sum","a_str","b_str","sum_str","carry_any","carry_positions","difficulty","prompt","answer","input","target"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            r2 = r.copy()
            r2["carry_positions"] = " ".join(map(str, r["carry_positions"]))
            w.writerow(r2)

def split_rows(rows: List[Dict], splits: List[float]):
    assert abs(sum(splits) - 1.0) < 1e-6 and len(splits) in (2,3)
    n = len(rows)
    i1 = int(n * splits[0])
    if len(splits) == 2:
        return rows[:i1], rows[i1:]
    i2 = i1 + int(n * splits[1])
    return rows[:i1], rows[i1:i2], rows[i2:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000, help="total examples")
    ap.add_argument("--min-digits", type=int, default=2)
    ap.add_argument("--max-digits", type=int, default=6)
    ap.add_argument("--balance", type=float, default=None,
                    help="target fraction with at least one carry (e.g., 0.5). If omitted, sample uniformly.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="addition.jsonl")
    ap.add_argument("--format", choices=["jsonl","csv"], default="jsonl")
    ap.add_argument("--splits", type=float, nargs="+", default=None,
                    help="optional split fractions: e.g., --splits 0.98 0.01 0.01")
    args = ap.parse_args()

    rows = generate_dataset(args.n, args.min_digits, args.max_digits, args.balance, args.seed)

    if args.splits:
        parts = split_rows(rows, args.splits)
        suffixes = ["train","val","test"] if len(parts)==3 else ["train","test"]
        for suf, chunk in zip(suffixes, parts):
            path = args.out.replace(".jsonl","").replace(".csv","") + f"_{suf}." + args.format
            (write_jsonl if args.format=="jsonl" else write_csv)(path, chunk)
        print("Wrote:", ", ".join(
            args.out.replace(".jsonl","").replace(".csv","") + f"_{s}.{args.format}" for s in suffixes))
    else:
        (write_jsonl if args.format=="jsonl" else write_csv)(args.out, rows)
        print("Wrote:", args.out)

if __name__ == "__main__":
    main()
