"""Turn a batch benchmark CSV into markdown: per model, config x batch p50 ms."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

CONFIGS = ["call", "call+defs", "concat", "req"]
BATCHES = [2, 3, 4, 5, 6, 7]


def load(path):
    rows = list(csv.DictReader(open(path)))
    d = defaultdict(dict)  # (model, config, batch) -> p50
    meta = {}
    for r in rows:
        d[(r["model"], r["config"])][int(r["batch"])] = float(r["p50_ms"])
        meta[r["model"]] = (r["params_M"], r["backend"], r["device"])
    return d, meta


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/batch_onnx_cpu.csv")
    d, meta = load(path)
    models = sorted(meta, key=lambda m: float(meta[m][0]))
    b = meta[models[0]][1]
    dev = meta[models[0]][2]
    print(f"# Batch latency — {b}/{dev}  (P50 ms per forward)\n")
    for m in models:
        pm, _, _ = meta[m]
        print(f"\n## {m} ({pm}M)  [{b}/{dev}]\n")
        print("| config | " + " | ".join(f"B={x}" for x in BATCHES) + " |")
        print("|---|" + "|".join(["--:"] * len(BATCHES)) + "|")
        for cfg in CONFIGS:
            cells = [f"{d[(m,cfg)].get(x, float('nan')):.1f}" for x in BATCHES]
            print(f"| {cfg} | " + " | ".join(cells) + " |")
    # separate vs concatenated, at each batch
    print("\n## Separate (call+defs + req) vs concatenated, P50 ms\n")
    print("| model | " + " | ".join(f"sep B={x}" for x in BATCHES) + " | "
          + " | ".join(f"cat B={x}" for x in BATCHES) + " |")
    print("|---|" + "|".join(["--:"] * (2 * len(BATCHES))) + "|")
    for m in models:
        sep = [d[(m, "call+defs")].get(x, 0) + d[(m, "req")].get(x, 0) for x in BATCHES]
        cat = [d[(m, "concat")].get(x, 0) for x in BATCHES]
        print(f"| {m} | " + " | ".join(f"{v:.1f}" for v in sep) + " | "
              + " | ".join(f"{v:.1f}" for v in cat) + " |")


if __name__ == "__main__":
    main()
