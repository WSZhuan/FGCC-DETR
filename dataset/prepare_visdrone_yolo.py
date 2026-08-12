import shutil
from pathlib import Path

from PIL import Image
from tqdm import tqdm


ROOT = Path("/home/ubuntu/stu_data/wszhuan_projects/datasets/visdrone2019")
OUTPUT = ROOT

splits = {
    "VisDrone2019-DET-train": "train",
    "VisDrone2019-DET-val": "val",
    "VisDrone2019-DET-test-dev": "test",
}


def visdrone2yolo(source_dir, images_dir, labels_dir):
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    source_images_dir = source_dir / "images"
    if source_images_dir.exists():
        for img in source_images_dir.glob("*.jpg"):
            shutil.copy2(img, images_dir / img.name)

    for f in tqdm((source_dir / "annotations").glob("*.txt"), desc=f"Converting {source_dir.name}"):
        img_size = Image.open(images_dir / f.with_suffix(".jpg").name).size
        dw, dh = 1.0 / img_size[0], 1.0 / img_size[1]
        lines = []

        with open(f, encoding="utf-8") as file:
            for row in [x.split(",") for x in file.read().strip().splitlines()]:
                if row[4] != "0":
                    x, y, w, h = map(int, row[:4])
                    cls = int(row[5]) - 1
                    x_center, y_center = (x + w / 2) * dw, (y + h / 2) * dh
                    w_norm, h_norm = w * dw, h * dh
                    lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

        (labels_dir / f.name).write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    for folder, split in splits.items():
        source_dir = ROOT / folder
        if not source_dir.exists():
            print(f"[跳过] 没找到 {source_dir}")
            continue
        visdrone2yolo(
            source_dir=source_dir,
            images_dir=OUTPUT / "images" / split,
            labels_dir=OUTPUT / "labels" / split,
        )
        print(f"{split}: 完成")