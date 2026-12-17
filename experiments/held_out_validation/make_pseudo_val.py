"""Prepare the held-out validation classes used in the CauASD experiments."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


# Fixed class IDs from the validation experiments (original seed: 2026 + split).
# Each row gives the dataset, total classes, final unseen classes, and validation classes.
SPLITS = {
    1: ("ntu60", 60, [4, 19, 31, 47, 51], [0, 8, 16, 22, 35]),
    2: ("ntu60", 60, [12, 29, 32, 44, 59], [13, 19, 21, 30, 34]),
    3: ("ntu60", 60, [7, 20, 28, 39, 58], [1, 2, 15, 45, 56]),
    4: ("ntu120", 120, [3, 18, 26, 38, 41, 60, 87, 99, 102, 110],
        [4, 7, 17, 45, 52, 66, 90, 95, 112, 117]),
    5: ("ntu120", 120, [5, 12, 14, 15, 17, 42, 67, 82, 100, 119],
        [1, 37, 45, 61, 66, 77, 87, 107, 117, 118]),
    6: ("ntu120", 120, [6, 20, 27, 33, 42, 55, 71, 97, 104, 118],
        [14, 18, 36, 43, 48, 58, 69, 76, 109, 116]),
    7: ("pku", 51, [1, 9, 20, 34, 50], [4, 5, 7, 33, 41]),
    8: ("pku", 51, [3, 14, 29, 31, 49], [2, 16, 21, 37, 39]),
    9: ("pku", 51, [2, 15, 39, 41, 43], [8, 13, 14, 38, 50]),
}


def write_subset(path, source, indices):
    target = np.lib.format.open_memmap(
        path, mode="w+", dtype=source.dtype, shape=(len(indices), *source.shape[1:])
    )
    for start in range(0, len(indices), 128):
        stop = min(start + 128, len(indices))
        target[start:stop] = source[indices[start:stop]]
    target.flush()
    del target


def build_split(data_root, split):
    dataset, class_count, final_unseen, validation = SPLITS[split]
    dataset_dir = data_root / dataset
    source = dataset_dir / f"split_{split}"
    destination = dataset_dir / f"split_{split}_pseudo_val"
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")

    data = np.load(source / "seen_train_data.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(source / "seen_train_label.npy", allow_pickle=False)
    if labels.shape not in ((len(data),), (len(data), 1)):
        raise ValueError(f"Expected one class ID per training sample in {source}")
    labels = labels.reshape(-1)
    if not np.issubdtype(labels.dtype, np.integer):
        if not (
            np.issubdtype(labels.dtype, np.floating)
            and np.isfinite(labels).all()
            and np.all((labels >= 0) & (labels < class_count))
            and np.equal(labels, np.rint(labels)).all()
        ):
            raise ValueError(f"Expected zero-based integer class IDs in {source}")
        labels = labels.astype(np.int64)

    expected_seen = set(range(class_count)) - set(final_unseen)
    if set(np.unique(labels).tolist()) != expected_seen:
        raise ValueError(f"Class IDs in {source} do not match {dataset} split {split}")

    in_validation = np.isin(labels, validation)
    train_rows = np.flatnonzero(~in_validation)
    val_rows = np.flatnonzero(in_validation)
    summary = {
        "dataset": dataset,
        "split": split,
        "base_seed": 2026,
        "split_seed": 2026 + split,
        "train_classes": sorted(expected_seen - set(validation)),
        "validation_classes": validation,
        "final_test_classes": final_unseen,
        "train_samples": int(train_rows.size),
        "validation_samples": int(val_rows.size),
    }

    with TemporaryDirectory(prefix=f".split_{split}_pseudo_val_", dir=dataset_dir) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        for name, indices in (("train", train_rows), ("val", val_rows)):
            write_subset(staged / f"{name}_data.npy", data, indices)
            np.save(staged / f"{name}_label.npy", labels[indices], allow_pickle=False)
        (staged / "split_info.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(destination)

    print(f"{dataset} split {split}: {len(train_rows)} train and {len(val_rows)} validation samples")
    print(f"Validation class IDs: {validation}")
    print(f"Saved to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/zeroshot"))
    parser.add_argument("--split", type=int, nargs="+", choices=tuple(SPLITS), required=True)
    args = parser.parse_args()
    if len(set(args.split)) != len(args.split):
        parser.error("Use distinct split numbers")
    for split in args.split:
        build_split(args.data_root, split)


if __name__ == "__main__":
    main()
