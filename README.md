<div align="center">
<h2>SEDT: Spectrally Empowered Demoir&eacute;ing Transformer With Window-Level Frequency-Domain Modulation</h2>

<div>
    <a href='mailto:sjhong@skhu.ac.kr' target='_blank'>Sungjun Hong</a><sup>1</sup>&nbsp;&nbsp;&nbsp;&nbsp;
    <a href='mailto:swkwak@skhu.ac.kr' target='_blank'>Seung Woo Kwak</a><sup>1</sup>&nbsp;&nbsp;&nbsp;&nbsp;
    <a href='https://sylee-skhu.github.io/' target='_blank'>Sangyun Lee</a><sup>†1</sup>
</div>
<br>
<div><sup>†</sup>Corresponding author</div>
<div><sup>1</sup>Sungkonghoe University, Seoul, South Korea</div>
</div>

---

This repository is the official PyTorch implementation of "SEDT: Spectrally Empowered Demoir&eacute;ing Transformer With Window-Level Frequency-Domain Modulation" (IEEE Access). The code of the conference version (ICASSP 2026) is available in the [v1.0-icassp2026](https://github.com/sylee-skhu/SEDT/tree/v1.0-icassp2026) release.

<p align="center">
  <img src="assets/arch.png" width="90%"/>
</p>
<p align="center">
  <img src="assets/fdm.png" width="45%"/>
</p>

## News
- **Dec 26, 2026:** The extended version of SEDT has been accepted to IEEE Access
- **Jan 18, 2026:** SEDT has been accepted to ICASSP 2026
- **Aug 27, 2025:** Official codes are released

## Requirements
- Python 3.8
- CUDA 11.6

```bash
git clone https://github.com/sylee-skhu/SEDT
cd SEDT
pip install -r requirements.txt
```

## Data Preparation

### TIP-2018
Download the dataset from this [link](https://huggingface.co/datasets/zxbsmk/TIP-2018/tree/main).
```
data_tip
├── trainData
│   ├── source
│   │   └── *_source.png
│   └── target
│       └── *_target.png
└── testData
    ├── source
    │   └── *_source.png
    └── target
        └── *_target.png
```

### UHDM
```bash
bash scripts/download_uhdm.sh
```
```
data_uhdm
├── train
│   ├── pair_00
│   │   ├── 0000_gt.jpg
│   │   ├── 0000_moire.jpg
│   │   └── ...
│   └── ...
└── test
    ├── 0000_gt.jpg
    ├── 0000_moire.jpg
    └── ...
```

## Training
```bash
# TIP-2018 (4 GPUs)
torchrun --nproc_per_node 4 train.py --config config/sedt_t_tip_config.yaml
torchrun --nproc_per_node 4 train.py --config config/sedt_s_tip_config.yaml
torchrun --nproc_per_node 4 train.py --config config/sedt_b_tip_config.yaml

# UHDM (1 GPU for SEDT-T, 2 GPUs for SEDT-S and SEDT-B)
torchrun --nproc_per_node 1 train.py --config config/sedt_t_uhdm_config.yaml
torchrun --nproc_per_node 2 train.py --config config/sedt_s_uhdm_config.yaml
torchrun --nproc_per_node 2 train.py --config config/sedt_b_uhdm_config.yaml
```

## Testing
```bash
python test.py --config config/sedt_t_tip_config.yaml
python test.py --config config/sedt_t_uhdm_config.yaml
```

## Parameters and MACs
```bash
python complexity.py --config config/sedt_t_tip_config.yaml
```

## Citation
```BibTeX
@article{hong2026sedtaccess,
  author  = {Hong, Sungjun and Kwak, Seung Woo and Lee, Sangyun},
  title   = {{SEDT}: Spectrally Empowered Demoir{\'e}ing Transformer With Window-Level Frequency-Domain Modulation},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3769199}
}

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

## Acknowledgement
This work was supported by the Technology development Program(RS-2026-25583244) funded by the Ministry of SMEs and Startups(MSS, Korea).

This code is built on [Uformer](https://github.com/ZhendongWang6/Uformer) and [ESDNet (UHDM)](https://github.com/CVMI-Lab/UHDM). SSIM implementations are adapted from [pytorch-msssim](https://github.com/jorge-pessoa/pytorch-msssim) and [matlab_ssim_pytorch_implementation](https://github.com/mayorx/matlab_ssim_pytorch_implementation), and LPIPS is computed with [lpips](https://github.com/richzhang/PerceptualSimilarity). We thank the authors for sharing their code and the TIP-2018 and UHDM datasets.
