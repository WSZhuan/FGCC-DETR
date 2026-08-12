import os
import json
import shutil
from tqdm import tqdm  # 如果你安装了 tqdm，可以显示进度；没有的话可以删掉

# ===== 请修改为你的实际路径 =====
DATASET_ROOT = "/home/ubuntu/stu_data/wszhuan_projects/datasets/UAVVaste/UAVVasteDataset"
IMAGE_SRC = os.path.join(DATASET_ROOT, "images")        # 所有原始图片都在此目录下
ANNOTATION_DIR = os.path.join(DATASET_ROOT, "annotations")

# 定义划分
SPLITS = {
    "train": os.path.join(ANNOTATION_DIR, "train.json"),
    "val":   os.path.join(ANNOTATION_DIR, "val.json"),
    "test":  os.path.join(ANNOTATION_DIR, "test.json"),
}
# ================================

def coco_to_yolo(json_path, label_dir, img_dst_dir, img_src_dir):
    """
    将 COCO JSON 转换为 YOLO 标签文件 (.txt)，并复制对应的图片到目标目录。
    """
    with open(json_path, 'r') as f:
        coco_data = json.load(f)

    # 构建类别映射：原始类别 ID -> 0,1,2,...（因为只有一个类别，直接设为0）
    categories = {cat['id']: idx for idx, cat in enumerate(coco_data['categories'])}
    print(f"类别映射: {categories}")

    # 构建图片信息字典: id -> file_name
    images_info = {img['id']: img['file_name'] for img in coco_data['images']}

    # 按图片 ID 组织标注
    annotations_by_image = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)

    # 确保目标目录存在
    os.makedirs(label_dir, exist_ok=True)
    os.makedirs(img_dst_dir, exist_ok=True)

    # 遍历每张图片
    for img_id, img_name in tqdm(images_info.items(), desc=f"处理 {os.path.basename(json_path)}"):
        # 图片源路径和目标路径
        src_img = os.path.join(img_src_dir, img_name)
        dst_img = os.path.join(img_dst_dir, img_name)
        if os.path.exists(src_img):
            if not os.path.exists(dst_img):
                shutil.copy2(src_img, dst_img)
        else:
            print(f"警告：图片 {src_img} 不存在，跳过")
            continue

        # 获取该图片的所有标注
        anns = annotations_by_image.get(img_id, [])
        if not anns:
            # 没有标注，不生成标签文件（或者生成空文件？YOLO 通常不生成）
            continue

        # 获取图片尺寸（用于归一化）
        img_info = coco_data['images'][img_id]  # 这里需要通过 id 获取
        # 因为 images_info 字典只存了文件名，我们需要重新从原始列表中获取尺寸
        # 更稳健：从 images_info 中查找
        img_width = None
        img_height = None
        for img in coco_data['images']:
            if img['id'] == img_id:
                img_width = img['width']
                img_height = img['height']
                break
        if img_width is None or img_height is None:
            print(f"警告：图片 {img_name} 没有尺寸信息，跳过")
            continue

        label_file = os.path.join(label_dir, os.path.splitext(img_name)[0] + ".txt")
        with open(label_file, 'w') as f:
            for ann in anns:
                category_id = ann['category_id']
                # 映射到新的类别索引（目前只有0）
                class_id = categories[category_id]

                # 边界框: [x, y, width, height] (左上角坐标)
                x, y, w, h = ann['bbox']
                # 归一化到 0~1
                x_center = (x + w / 2) / img_width
                y_center = (y + h / 2) / img_height
                w_norm = w / img_width
                h_norm = h / img_height

                # 写入 YOLO 格式: class_id x_center y_center width height
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    print(f"✅ {os.path.basename(json_path)} 转换完成，标签保存在 {label_dir}，图片复制到 {img_dst_dir}")

if __name__ == "__main__":
    for split_name, json_path in SPLITS.items():
        if not os.path.exists(json_path):
            print(f"跳过 {split_name}：文件 {json_path} 不存在")
            continue
        label_dir = os.path.join(DATASET_ROOT, "labels", split_name)
        img_dst_dir = os.path.join(DATASET_ROOT, "images", split_name)
        coco_to_yolo(json_path, label_dir, img_dst_dir, IMAGE_SRC)

    print("🎉 所有转换完成！")