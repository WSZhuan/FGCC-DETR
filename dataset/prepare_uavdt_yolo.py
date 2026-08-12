"""
prepare_uavdt_yolo.py

Convert UAVDT (Detection) dataset to YOLO format.
"""

import argparse
import shutil
from pathlib import Path
from collections import defaultdict

import cv2

CLASS_MAP = {
    1: 0,      # car
    2: 1,      # truck
    3: 2       # bus
}

CLASS_NAMES = [
    "car",
    "truck",
    "bus"
]


# ----------------------------------------------------------------------
# Parse arguments
# ----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="UAVDT root directory"
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output YOLO directory"
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation ratio (sequence level)"
    )

    return parser.parse_args()


# ----------------------------------------------------------------------
# Create directories
# ----------------------------------------------------------------------

def make_dirs(output_root: Path):

    for split in ["train", "val", "test"]:

        (output_root / "images" / split).mkdir(
            parents=True,
            exist_ok=True
        )

        (output_root / "labels" / split).mkdir(
            parents=True,
            exist_ok=True
        )


# ----------------------------------------------------------------------
# Read official split
# ----------------------------------------------------------------------

def read_split(attr_root: Path):

    train_dir = attr_root / "train"
    test_dir = attr_root / "test"

    train_sequences = sorted([
        p.name.replace("_attr.txt", "")
        for p in train_dir.glob("*_attr.txt")
    ])

    test_sequences = sorted([
        p.name.replace("_attr.txt", "")
        for p in test_dir.glob("*_attr.txt")
    ])

    return train_sequences, test_sequences


# ----------------------------------------------------------------------
# Split train -> train + val
# ----------------------------------------------------------------------

def split_train_val(train_sequences, val_ratio=0.1):

    num_val = max(1, round(len(train_sequences) * val_ratio))
    train_sequences = sorted(train_sequences)
    val_sequences = train_sequences[-num_val:]
    train_sequences = train_sequences[:-num_val]

    return train_sequences, val_sequences


# ----------------------------------------------------------------------
# Read GT
# ----------------------------------------------------------------------

def read_gt(gt_file):

    """
    Return

    frame_dict[frame_id] = [
        (cls, x, y, w, h),
        ...
    ]
    """

    frame_dict = defaultdict(list)

    with open(gt_file, "r") as f:

        for line in f:
            line = line.strip()

            if line == "":
                continue
            items = line.split(",")

            if len(items) < 9:
                continue

            frame = int(items[0])

            left = float(items[2])
            top = float(items[3])
            width = float(items[4])
            height = float(items[5])

            cls = int(items[7])

            if cls not in CLASS_MAP:
                continue

            if width <= 1 or height <= 1:
                continue

            frame_dict[frame].append(
                (
                    CLASS_MAP[cls],
                    left,
                    top,
                    width,
                    height
                )
            )

    return frame_dict

def xywh2yolo(x, y, w, h, img_w, img_h):
    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(img_w), x + w)
    y2 = min(float(img_h), y + h)

    w = x2 - x1
    h = y2 - y1

    if w <= 1 or h <= 1:
        return None

    xc = (x1 + x2) / 2.0 / img_w
    yc = (y1 + y2) / 2.0 / img_h
    bw = w / img_w
    bh = h / img_h

    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    bw = min(max(bw, 0.0), 1.0)
    bh = min(max(bh, 0.0), 1.0)

    return xc, yc, bw, bh


def process_sequence(seq_name,
                     split,
                     img_root,
                     gt_root,
                     out_root,
                     class_counter):

    seq_dir = img_root / seq_name
    gt_file = gt_root / f"{seq_name}_gt_whole.txt"

    if not seq_dir.exists():
        print(f"[Warning] Missing sequence: {seq_name}")
        return 0, 0

    if not gt_file.exists():
        print(f"[Warning] Missing GT: {gt_file.name}")
        return 0, 0

    frame_dict = read_gt(gt_file)

    image_num = 0
    object_num = 0

    for img_path in sorted(seq_dir.glob("*.jpg")):

        image_num += 1

        frame_id = int(img_path.stem.replace("img", ""))

        save_name = f"{seq_name}_{img_path.name}"

        out_img = out_root / "images" / split / save_name
        out_label = out_root / "labels" / split / save_name.replace(".jpg", ".txt")

        shutil.copy2(img_path, out_img)

        img = cv2.imread(str(img_path))

        if img is None:
            print(f"[Warning] Cannot read {img_path}")
            out_label.touch()
            continue

        h, w = img.shape[:2]

        anns = frame_dict.get(frame_id, [])

        with open(out_label, "w") as f:

            for cls, x, y, bw, bh in anns:

                box = xywh2yolo(x, y, bw, bh, w, h)

                if box is None:
                    continue

                xc, yc, ww, hh = box

                f.write(f"{cls} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}\n")

                class_counter[cls] += 1
                object_num += 1

    return image_num, object_num

import math


def main():
    args = parse_args()

    root = Path(args.root)
    out_root = Path(args.output)

    attr_root = root / "raw" / "M_attr"
    img_root = root / "raw" / "UAV-benchmark-M"
    gt_root = root / "raw" / "UAV-benchmark-MOTD_v1.0" / "GT"

    if not attr_root.exists():
        raise FileNotFoundError(attr_root)

    if not img_root.exists():
        raise FileNotFoundError(img_root)

    if not gt_root.exists():
        raise FileNotFoundError(gt_root)

    make_dirs(out_root)

    train_seq, test_seq = read_split(attr_root)

    num_val = max(1, math.ceil(len(train_seq) * args.val_ratio))

    train_seq = sorted(train_seq)
    val_seq = train_seq[-num_val:]
    train_seq = train_seq[:-num_val]

    print("=" * 60)
    print("UAVDT -> YOLO")
    print("=" * 60)
    print(f"Train sequences : {len(train_seq)}")
    print(f"Val sequences   : {len(val_seq)}")
    print(f"Test sequences  : {len(test_seq)}")
    print("=" * 60)

    class_counter = defaultdict(int)

    total_images = {
        "train": 0,
        "val": 0,
        "test": 0
    }

    total_objects = {
        "train": 0,
        "val": 0,
        "test": 0
    }

    splits = {
        "train": train_seq,
        "val": val_seq,
        "test": test_seq
    }

    for split, seqs in splits.items():

        print(f"\nProcessing {split}...")

        for seq in seqs:

            img_num, obj_num = process_sequence(
                seq,
                split,
                img_root,
                gt_root,
                out_root,
                class_counter
            )

            total_images[split] += img_num
            total_objects[split] += obj_num

            print(f"{seq:<6} images={img_num:<5} objects={obj_num}")

    print("\n" + "=" * 60)
    print("Finished")
    print("=" * 60)

    print(f"Train images : {total_images['train']}")
    print(f"Val images   : {total_images['val']}")
    print(f"Test images  : {total_images['test']}")

    print()

    print(f"Train objects : {total_objects['train']}")
    print(f"Val objects   : {total_objects['val']}")
    print(f"Test objects  : {total_objects['test']}")

    print("\nClass statistics")

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        print(f"{cls_name:<8}: {class_counter[cls_id]}")

    print("\nOutput:", out_root)


if __name__ == "__main__":
    main()
