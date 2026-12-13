"""Seeded, bounded-memory sampling of IME prose for llama-imatrix."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from python.eval.validation import records
from python.train.prose import clip_prose_left, clip_prose_right
from python.train.style import BUILTIN_STYLE_PREFIXES


def build_corpus(
    inputs: list[Path], output_dir: Path, *, count: int = 4000, seed: int = 606
) -> Path:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    pools = [[], [], []]
    seen = [0, 0, 0]
    for path in inputs:
        for rec in records(path, allow_train=True):
            left = clip_prose_left(rec.get("left", ""))
            right = clip_prose_right(rec.get("right", ""))
            group = 2 if right else (0 if left else 1)
            cands = [c for c in rec["candidates"] if c.strip()]
            if not cands:
                continue
            text = left + rng.choice(cands) + right
            if len(text.splitlines()) != 1 or "\n" in text or "\r" in text:
                continue
            # Reservoir per stratum. Use at most one candidate from each row.
            seen[group] += 1
            pool = pools[group]
            if len(pool) < count:
                pool.append(text)
            else:
                i = rng.randrange(seen[group])
                if i < count:
                    pool[i] = text

    present = [i for i, pool in enumerate(pools) if pool]
    if not present:
        raise ValueError("No usable samples")
    shares = [70, 15, 15]
    total = sum(shares[i] for i in present)
    quotas = {i: count * shares[i] // total for i in present}
    for i in sorted(present, key=lambda i: -(count * shares[i] % total))[
        : count - sum(quotas.values())
    ]:
        quotas[i] += 1
    lines = []
    for i in present:
        pool = pools[i]
        rng.shuffle(pool)
        for j in range(quotas[i]):
            style = BUILTIN_STYLE_PREFIXES[len(lines) % len(BUILTIN_STYLE_PREFIXES)]
            # One space represents the independent dummy prefix after the style.
            lines.append(f"{style} {pool[j % len(pool)]}")
    rng.shuffle(lines)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "imatrix_calib.txt"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=606)
    args = parser.parse_args(argv)
    print(build_corpus(args.input, args.output_dir, count=args.count, seed=args.seed))


if __name__ == "__main__":
    main()
