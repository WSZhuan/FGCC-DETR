import warnings
warnings.filterwarnings('ignore')
import os, cv2, torch
import numpy as np
import torch.nn.functional as F
from tqdm import trange
from PIL import Image
from ultralytics.nn.tasks import attempt_load_weights
from ultralytics.utils.ops import xywh2xyxy
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, XGradCAM, EigenCAM, HiResCAM, LayerCAM, RandomCAM, EigenGradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, scale_cam_image


# =========================
# 1. Config
# =========================
WEIGHTS = "./runs/detect/visdrone/FGCC-DETR/weights/best.pt"
SOURCE = "path/to/your/datasets/visdrone2019/images/test/9999938_00000_d_0000128.jpg"
SAVE_DIR = "run/heatmap/visdrone"
os.makedirs(SAVE_DIR, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
METHOD = 'EigenCAM'
LAYER=[19,22,25,28]

BACKWARD_TYPE = 'class'
CONF_THRESHOLD = 0.2
RATIO = 0.02
SHOW_BOX = False
RENORMALIZE = False


# =========================
# 2. Letterbox
# =========================
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)


# =========================
# 3. 自定义 ActivationsAndGradients
# =========================
class ActivationsAndGradients:
    def __init__(self, model, target_layers, reshape_transform=None):
        self.model = model
        self.gradients = []
        self.activations = []
        self.reshape_transform = reshape_transform
        self.handles = []
        for target_layer in target_layers:
            self.handles.append(
                target_layer.register_forward_hook(self.save_activation))
            self.handles.append(
                target_layer.register_forward_hook(self.save_gradient))

    def save_activation(self, module, input, output):
        activation = output
        if isinstance(activation, tuple):
            activation = activation[0]
        if self.reshape_transform is not None:
            activation = self.reshape_transform(activation)
        self.activations.append(activation.cpu().detach())

    def save_gradient(self, module, input, output):
        if not hasattr(output, "requires_grad") or not output.requires_grad:
            return
        def _store_grad(grad):
            if isinstance(grad, tuple):
                grad = grad[0]
            if self.reshape_transform is not None:
                grad = self.reshape_transform(grad)
            self.gradients = [grad.cpu().detach()] + self.gradients
        output.register_hook(_store_grad)

    def post_process(self, result):
        logits_ = result[:, 4:]
        boxes_ = result[:, :4]
        sorted_scores, indices = torch.sort(logits_.max(1)[0], descending=True)
        return logits_[indices], boxes_[indices], xywh2xyxy(boxes_[indices]).cpu().detach().numpy()

    def __call__(self, x):
        self.gradients = []
        self.activations = []
        model_output = self.model(x)
        post_result, pre_post_boxes, post_boxes = self.post_process(model_output[0][0])
        return [[post_result, pre_post_boxes]]

    def release(self):
        for handle in self.handles:
            handle.remove()


# =========================
# 4. rtdetr_target
# =========================
class rtdetr_target(torch.nn.Module):
    def __init__(self, output_type, conf, ratio):
        super().__init__()
        self.output_type = output_type
        self.conf = conf
        self.ratio = ratio

    def forward(self, data):
        post_result, pre_post_boxes = data
        result = []
        for i in trange(int(post_result.size(0) * self.ratio)):
            if float(post_result[i].max()) < self.conf:
                break
            if self.output_type == 'class' or self.output_type == 'all':
                result.append(post_result[i].max())
            elif self.output_type == 'box' or self.output_type == 'all':
                for j in range(4):
                    result.append(pre_post_boxes[i, j])
        if len(result) == 0:
            return post_result[0].max()
        return sum(result)


# =========================
# 5. 加载模型
# =========================
ckpt = torch.load(WEIGHTS)
model_names = ckpt['model'].names
model = attempt_load_weights(WEIGHTS, DEVICE)
model.eval()
for p in model.parameters():
    p.requires_grad_(True)

for i, m in enumerate(model.model):
    print(f"  [{i}] {type(m).__name__}")


# =========================
# 6. 构建 CAM
# =========================
target = rtdetr_target(BACKWARD_TYPE, CONF_THRESHOLD, RATIO)
target_layers = [model.model[l] for l in LAYER]
method = eval(METHOD)(model, target_layers)
method.activations_and_grads = ActivationsAndGradients(model, target_layers)

colors = np.random.uniform(0, 255, size=(len(model_names), 3)).astype(np.int64)

print(f"\nMethod: {METHOD}")
print(f"Target layers: {LAYER}")


# =========================
# 7. 后处理 + 绘图
# =========================
def post_process(result, shape, conf_threshold):
    logits_ = result[:, 4:]
    boxes_ = result[:, :4]
    score, cls = logits_.max(1, keepdim=True)
    idx = (score > conf_threshold).squeeze()
    logits_, boxes_ = logits_[idx], boxes_[idx]
    h, w = shape
    boxes_ = xywh2xyxy(boxes_)
    boxes_[:, 0] *= w
    boxes_[:, 2] *= w
    boxes_[:, 1] *= h
    boxes_[:, 3] *= h
    return torch.cat([boxes_, logits_], dim=1)


def draw_detections(box, color, name, img):
    xmin, ymin, xmax, ymax = list(map(int, list(box)))
    cv2.rectangle(img, (xmin, ymin), (xmax, ymax), tuple(int(x) for x in color), 2)
    cv2.putText(img, str(name), (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, tuple(int(x) for x in color), 2, lineType=cv2.LINE_AA)
    return img


def renormalize_cam_in_bounding_boxes(boxes, image_float_np, grayscale_cam):
    renormalized_cam = np.zeros(grayscale_cam.shape, dtype=np.float32)
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(grayscale_cam.shape[1] - 1, x2), min(grayscale_cam.shape[0] - 1, y2)
        renormalized_cam[y1:y2, x1:x2] = scale_cam_image(grayscale_cam[y1:y2, x1:x2].copy())
    renormalized_cam = scale_cam_image(renormalized_cam)
    return show_cam_on_image(image_float_np, renormalized_cam, use_rgb=True)


# =========================
# 8. 处理图像
# =========================
img = cv2.imread(SOURCE)
ori_h, ori_w = img.shape[:2]
img = letterbox(img, auto=False, scaleFill=True)[0]
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_float = np.float32(img) / 255.0
tensor = torch.from_numpy(np.transpose(img_float, axes=[2, 0, 1])).unsqueeze(0).to(DEVICE)

print(f"Input shape: {tensor.shape}")

try:
    grayscale_cam = method(tensor, [target])
    grayscale_cam = grayscale_cam[0, :]
    cam_image = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)

    pred = model(tensor)[0][0]
    pred_processed = post_process(pred, img.shape[:2], CONF_THRESHOLD)

    if RENORMALIZE:
        cam_image = renormalize_cam_in_bounding_boxes(
            pred_processed[:, :4].cpu().detach().numpy().astype(np.int32),
            img_float, grayscale_cam)

    if SHOW_BOX:
        for data in pred_processed:
            data = data.cpu().detach().numpy()
            cam_image = draw_detections(
                data[:4],
                colors[int(data[4:].argmax())],
                f'{model_names[int(data[4:].argmax())]} {float(data[4:].max()):.2f}',
                cam_image)

    cam_image = cv2.resize(cam_image, (ori_w, ori_h))
    cam_image = Image.fromarray(cam_image)
    model_name = os.path.basename(os.path.dirname(os.path.dirname(WEIGHTS)))
    img_name = os.path.splitext(os.path.basename(SOURCE))[0]
    out_path = os.path.join(SAVE_DIR, f"{model_name}_{METHOD}_{img_name}.jpg")
    cam_image.save(out_path)
    print(f"[OK] Saved: {out_path}")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
finally:
    method.activations_and_grads.release()