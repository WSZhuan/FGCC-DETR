import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR


if __name__ == '__main__':

    model = RTDETR('./ultralytics/cfg/models/FGCC-DETR.yaml')
    model.train(data='./dataset/visdrone.yaml',
                imgsz=640,
                epochs=300,
                batch=4,
                workers=4,
                device='0',
                patience=40,
                project='visdrone',
                name="FGCC-DETR",
                )

