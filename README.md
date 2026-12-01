<div align="center">
<h2>Empowering Transformers Spectrally: Towards Comprehensive Pattern Learning for Image Demoir&eacute;ing</h2>

<div>    
    <a href='mailto:sjhong@skhu.ac.kr' target='_blank'>Sungjun Hong</a><sup>1</sup>&nbsp&nbsp&nbsp&nbsp;
    <a href='mailto:swkwak@skhu.ac.kr' target='_blank'>Seung Woo Kwak</a><sup>1</sup>&nbsp&nbsp&nbsp&nbsp;
    <a href='https://sylee-skhu.github.io/' target='_blank'>Sangyun Lee</a><sup>†1</sup>
</div>
<br>
<div>
    <sup>†</sup>Corresponding author</span>
</div>
<div>
    <sup>1</sup>Sungkonghoe University, Seoul, South Korea</span>
</div>
</div>

---

<h4>
This repository is the official PyTorch implementation of "Empowering Transformers Spectrally: Towards Comprehensive Pattern Learning for Image Demoir&eacute;ing". SEDT(Spectrally Empowered Demoir&eacute;ing Transformer) achieves state-of-the-art performance in image demoir&eacute;ing.
</h4>

## Network Architecture

<p align="center">
  <img src="assets/net1.png" height="400"/>&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp
  <img src="assets/net2.png" height="400"/>
</p>

---
## 📧 News
- **Jan 18, 2026:** SEDT has been accepted to ICASSP 2026
- **Aug 27, 2025:** Official codes are released
- **Aug 21, 2025:** Repository created

---
## Reference
If you find this work useful, please cite:
```BibTeX
@inproceedings{hong2026sedt,
  author    = {Hong, Sungjun and Kwak, Seung Woo and Lee, Sangyun},
  title     = {Empowering Transformers Spectrally: Towards Comprehensive Pattern Learning for Image Demoir{\'e}ing},
  booktitle = {ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {10227--10231},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/ICASSP55912.2026.11464712}
}
```

This code builds on the following works. We thank the authors for releasing their code and data.

**Code**
- [Uformer](https://github.com/ZhendongWang6/Uformer): Z. Wang et al., "Uformer: A General U-Shaped Transformer for Image Restoration," CVPR 2022. The SEDT backbone (LeWin Transformer blocks, LeFF, U-shaped encoder-decoder) is based on Uformer.
- [ESDNet / UHDM](https://github.com/CVMI-Lab/UHDM): X. Yu et al., "Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoir&eacute;ing," ECCV 2022. The training/evaluation pipeline, per-dataset metric protocols, multi-scale VGG perceptual loss and UHDM download script follow ESDNet.
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity): R. Zhang et al., "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric," CVPR 2018.
- [pytorch-msssim](https://github.com/jorge-pessoa/pytorch-msssim) and [matlab_ssim_pytorch_implementation](https://github.com/mayorx/matlab_ssim_pytorch_implementation) for SSIM computation.

**Datasets**
- TIP-2018: Y. Sun, Y. Yu, W. Wang, "Moir&eacute; Photo Restoration Using Multiresolution Convolutional Neural Networks," IEEE TIP 2018.
- UHDM: X. Yu et al., ECCV 2022 (see above).
- FHDMi: B. He et al., "FHDe2Net: Full High Definition Demoireing Network," ECCV 2020 ([code](https://github.com/PKU-IMRE/FHDe2Net)).
- AIM (LCDMoire): S. Yuan et al., "AIM 2019 Challenge on Image Demoireing: Dataset and Study," ICCVW 2019.

---

## Contents
- [Requirements](#requirements)
- [Data Preparation](#data-preparation)
- [Pretrained Model](#pretrained-model)
- [Training](#training)
- [Testing](#testing)
- [Acknowledgement](#acknowledgement)

## Requirements
- Python 3.8.10
- CUDA 11.6
- NCCL 2.14.3

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Data Preparation

### Download datasets

#### TIP-2018
refer to the [link](https://huggingface.co/datasets/zxbsmk/TIP-2018/tree/main).

directory structure:
```
data_tip
├── trainData
│   ├── source
│   │   ├ ****.png
│   │   └── ...
│   └── target
│       ├ ****.png
│       └── ...
└── testData
    ├── source
    │   ├ ****.png
    │   └── ...
    └── target
        ├ ****.png
        └── ...
```

#### UHDM
refer to the [script](scripts/download_uhdm.sh).

directory structure:
```
data_uhdm
├── train
│   ├── pair_00
│   │   ├ 0000_gt.jpg
│   │   ├ 0000_moire.jpg
│   │   └── ...
│   ├── pair_01
│   └── ...
└── test
    ├── 0000_gt.jpg
    ├── 0000_moire.jpg
    └── ...
```

## Pretrained Model

TBD

## Training
```bash
# Download code
git clone https://github.com/sylee-skhu/SEDT
cd SEDT

# Train SEDT-T on TIP-2018 dataset (with 4 GPUs)
torchrun --nproc_per_node 4 train.py --config ./config/sedt_t_tip_config.yaml

# Train SEDT-T on UHDM dataset (with 4 GPUs)
torchrun --nproc_per_node 4 train.py --config ./config/sedt_t_uhdm_config.yaml
```

## Testing
```bash
# Test SEDT-T on TIP-2018 dataset
torchrun --nproc_per_node 1 test.py --config ./config/sedt_t_tip_config.yaml

# Test SEDT-T on UHDM dataset
torchrun --nproc_per_node 1 test.py --config ./config/sedt_t_uhdm_config.yaml
```

## Profiling
```bash
python profile.py --config ./config/sedt_t_tip_config.yaml
```

## Acknowledgement
This work was supported by the Technology development Program(RS2024-00446202) funded by the Ministry of SMEs and Startups(MSS, Korea).
