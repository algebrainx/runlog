"""A tiny fake training loop (no numpy) showing the runlog library.

    python examples/train_example.py --lr 0.1
    python examples/train_example.py --lr 0.01 --epochs 8
    python runlog.py ls
"""
import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from runlog import Run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)

    with Run("toy-regression", params=vars(a), tags=["example"]) as run:
        loss, best_acc = 2.0, 0.0
        for epoch in range(1, a.epochs + 1):
            loss = loss * math.exp(-a.lr * 3) + random.random() * 0.02
            acc = 1.0 - loss / 2.5
            best_acc = max(best_acc, acc)
            run.log(step=epoch, loss=loss, val_acc=acc)
            print("epoch %d loss=%.4f val_acc=%.4f" % (epoch, loss, acc))
        with open("toy_model.txt", "w") as f:
            f.write("weights\n")
        run.save_artifact_path("toy_model.txt")
        run.set_summary(best_val_acc=best_acc)


if __name__ == "__main__":
    main()
