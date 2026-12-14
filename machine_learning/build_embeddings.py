import argparse
import numpy as np

from backend.catalog import catalog
from backend.recommender import validate
from configuration.config import DATA, FULL, INDEX, SAMPLE
from machine_learning.features import encode


def build(full=False, mode="quick"):
    items = catalog(DATA / ("styles.csv" if full else "sample.csv"), FULL if full else SAMPLE)
    if not items:
        raise ValueError("No matching product images found.")
    ids = np.array([item["id"] for item in items])
    vectors = np.stack(list(encode(items, mode)))
    validate(vectors, ids, items, mode)
    INDEX.mkdir(exist_ok=True)
    target = INDEX / (("full" if full else "sample") + "-" + mode + ".npz")
    temporary = target.with_suffix(".tmp.npz")
    np.savez(temporary, vectors=vectors, ids=ids)
    temporary.replace(target)
    print(target, vectors.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--mode", choices=["quick", "resnet50"], default="quick")
    args = parser.parse_args()
    build(args.full, args.mode)
