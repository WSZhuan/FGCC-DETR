
# FGCC-DETR

The corresponding paper title for this project is “Frequency Guidance: Rethinking Frequency Representation for UAV Object Detection”.


## Installation

```
conda create -n FGCC python==3.10.20
conda activate FGCC
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

## Train


```shell
python tools/train.py 
```

## Val

```shell
python tools/val.py 
```

### Get COCO metrics
```shell
python tools/get_COCO_metrice.py --anno_json ./dataset/visdrone_test.json --pred_json ./runs/detect/val/visdrone/FGCC-DETR/predictions.json
```

## Citation
If you find FGCC-DETR to be useful for your work, please consider citing our paper:
```bibtex
@article{wang2026fgcc,
  author = {Wang, Suizhuan and Liu, Xiaozhang and Li, Xiulai and Gan, Wenbiao},
  title = {Frequency Guidance: Rethinking Frequency Representation for UAV Object Detection},
  journal = {SSRN},
  year = {2026},
  doi = {10.2139/ssrn.7268638},
  url = {https://ssrn.com/abstract=7268638}
}
```