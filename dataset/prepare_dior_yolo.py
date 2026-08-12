import os
import shutil
import xml.etree.ElementTree as ET
from tqdm import tqdm

# ====================== 配置 ======================
DIOR_ROOT = "/home/ubuntu/stu_data/wszhuan_projects/datasets/DIOR"

# 标注 XML 所在目录（水平框）
ANNO_DIR = os.path.join(DIOR_ROOT, "Annotations", "Horizontal Bounding Boxes")

# 划分文件目录
IMAGESET_DIR = os.path.join(DIOR_ROOT, "Main")

# 图片源目录
IMG_DIR_TRAINVAL = os.path.join(DIOR_ROOT, "JPEGImages-trainval")
IMG_DIR_TEST = os.path.join(DIOR_ROOT, "JPEGImages-test")

# 输出目录（YOLO 格式）
OUTPUT_DIR = os.path.join(DIOR_ROOT, "YOLO")

# 划分文件（请确认文件名正确）
SPLIT_FILES = {
    "train": os.path.join(IMAGESET_DIR, "train.txt"),
    "val": os.path.join(IMAGESET_DIR, "val.txt"),
    "test": os.path.join(IMAGESET_DIR, "test.txt"),
}


# ==================================================

def parse_xml(xml_path):
    """解析 VOC XML，返回 (width, height, boxes) boxes: [class_name, xc, yc, w, h] 归一化"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        # 边界裁剪（防止越界）
        xmin = max(0, min(xmin, width))
        xmax = max(0, min(xmax, width))
        ymin = max(0, min(ymin, height))
        ymax = max(0, min(ymax, height))
        if xmax <= xmin or ymax <= ymin:
            continue
        x_center = (xmin + xmax) / 2 / width
        y_center = (ymin + ymax) / 2 / height
        w = (xmax - xmin) / width
        h = (ymax - ymin) / height
        boxes.append([name, x_center, y_center, w, h])
    return width, height, boxes


def get_all_categories(anno_dir):
    """扫描所有 XML，收集类别名称，按字母序返回列表"""
    categories = set()
    for fname in os.listdir(anno_dir):
        if not fname.endswith(".xml"):
            continue
        xml_path = os.path.join(anno_dir, fname)
        tree = ET.parse(xml_path)
        for obj in tree.findall("object"):
            name = obj.find("name").text
            categories.add(name)
    return sorted(categories)


def convert_split(split_name, img_names, anno_dir, img_src_dirs, img_dst_dir, label_dst_dir, cat2id):
    """转换一个划分"""
    os.makedirs(img_dst_dir, exist_ok=True)
    os.makedirs(label_dst_dir, exist_ok=True)

    found = 0
    for fname in tqdm(img_names, desc=f"处理 {split_name}"):
        # 尝试多种扩展名
        img_path = None
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
            for src_dir in img_src_dirs:
                candidate = os.path.join(src_dir, fname + ext)
                if os.path.exists(candidate):
                    img_path = candidate
                    break
            if img_path:
                break
        if img_path is None:
            print(f"警告：图片 {fname} 未找到，跳过")
            continue

        # 复制图片
        dst_img = os.path.join(img_dst_dir, os.path.basename(img_path))
        if not os.path.exists(dst_img):
            shutil.copy2(img_path, dst_img)
        found += 1

        # 转换标注
        xml_path = os.path.join(anno_dir, fname + ".xml")
        if not os.path.exists(xml_path):
            print(f"警告：标注 {xml_path} 未找到，跳过")
            continue

        _, _, boxes = parse_xml(xml_path)
        if not boxes:
            continue
        label_file = os.path.join(label_dst_dir, fname + ".txt")
        with open(label_file, "w") as f:
            for name, xc, yc, w, h in boxes:
                if name in cat2id:
                    cls_id = cat2id[name]
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    print(f"{split_name}: 成功复制 {found}/{len(img_names)} 张图片")


if __name__ == "__main__":
    # 1. 获取所有类别
    print("正在扫描 XML 文件以提取类别...")
    categories = get_all_categories(ANNO_DIR)
    cat2id = {cat: idx for idx, cat in enumerate(categories)}
    print(f"共 {len(categories)} 个类别:")
    for i, c in enumerate(categories):
        print(f"  {i}: {c}")

    # 2. 生成 DIOR.yaml 配置文件
    yaml_path = os.path.join(DIOR_ROOT, "DIOR.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.join(DIOR_ROOT, 'YOLO')}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write(f"nc: {len(categories)}\n")
        f.write("names: " + str(categories) + "\n")
    print(f"已生成配置文件: {yaml_path}")

    # 3. 处理各划分
    # 图片源目录列表（按优先级，先查 trainval，再查 test）
    img_src_dirs = [IMG_DIR_TRAINVAL, IMG_DIR_TEST]

    for split_name, txt_path in SPLIT_FILES.items():
        if not os.path.exists(txt_path):
            print(f"警告：划分文件 {txt_path} 不存在，跳过 {split_name}")
            continue
        with open(txt_path, "r") as f:
            img_names = [line.strip() for line in f.readlines() if line.strip()]
        print(f"{split_name}: 共 {len(img_names)} 张图片")

        img_dst = os.path.join(OUTPUT_DIR, "images", split_name)
        label_dst = os.path.join(OUTPUT_DIR, "labels", split_name)
        convert_split(split_name, img_names, ANNO_DIR, img_src_dirs, img_dst, label_dst, cat2id)

    print("🎉 所有转换完成！")
    print(f"数据目录: {OUTPUT_DIR}")
    print(f"配置文件: {yaml_path}")