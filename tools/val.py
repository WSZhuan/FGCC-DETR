import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR('./runs/detect/visdrone/FGCC-DETR/weights/best.pt')
    model.val(data='./dataset/visdrone.yaml',
              split='test',
              batch=1,
              device='0',
              save_json=True,
              project='runs/detect/val/visdrone',
              name='FGCC-DETR'
              )
    # model = RTDETR('./runs/detect/UAVDT/FGCC-DETR/weights/best.pt')
    # model.val(data='./dataset/UAVDT.yaml',
    #           split='test',
    #           batch=1,
    #           device='0',
    #           save_json=True,
    #           project='runs/detect/val/UAVDT',
    #           name='FGCC-DETR'
    #           )
    # model = RTDETR('./runs/detect/DIOR/FGCC-DETR/weights/best.pt')
    # model.val(data='./dataset/DIOR.yaml',
    #           split='test',
    #           batch=1,
    #           device='0',
    #           save_json=True,
    #           project='runs/detect/val/DIOR',
    #           name='FGCC-DETR'
    #           )
    # model = RTDETR('./runs/detect/HITUAV/FGCC-DETR/weights/best.pt')
    # model.val(data='./dataset/HITUAV.yaml',
    #           split='test',
    #           batch=1,
    #           device='0',
    #           save_json=True,
    #           project='runs/detect/val/HITUAV',
    #           name='FGCC-DETR'
    #           )
    # model = RTDETR('./runs/detect/UAVVaste/FGCC-DETR/weights/best.pt')
    # model.val(data='./dataset/UAVVaste.yaml',
    #           split='test',
    #           batch=1,
    #           device='0',
    #           save_json=True,
    #           project='runs/detect/val/UAVVaste',
    #           name='FGCC-DETR'
    #           )








