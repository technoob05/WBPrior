# WBPrior

### Wasserstein-Barycenter Parts for Robust Visual Retrieval

Dao Sy Duy Minh, Tran Chi Nguyen, Trung-Kiet Huynh, Phu-Hoa Pham, Phu Quy Nguyen Lam (University of Science, VNU-HCM), Long Tran-Thanh (University of Warwick)

**ICLR 2027** | [Project page, demo and video](https://technoob05.github.io/WBPrior-page/) | [arXiv 2612.37547](https://arxiv.org/abs/2612.37547)

## Overview

Part-based retrieval usually keeps only the mean of each part. WBPrior also keeps a learned scale. Every patch predicts a diagonal Gaussian, a spectral step groups patches into parts, and each part is the 2-Wasserstein barycenter of its patches. For diagonal Gaussians this has a closed form: average the means and average the standard deviations.

The scale is a learned retrieval feature. It is not a calibrated uncertainty. WBPrior is an add-on branch and has to be trained; it does not improve a retriever without training.

The core operation is in [`wbprior/models/bw_barycenter.py`](wbprior/models/bw_barycenter.py) and the part head in [`wbprior/models/spectral_parts.py`](wbprior/models/spectral_parts.py).

## Installation

```bash
conda env create -f environment.yml
conda activate wbprior
pip install -e .
```

The DINOv2 backbone is fetched from Torch Hub on first use (pinned to `facebookresearch/dinov2@7764ea0`; student `dinov2_vits14`, teacher `dinov2_vitb14`).

Check the install without any dataset (runs the three task families on synthetic images):

```bash
python scripts/smoke_test.py
```

## Data

| Dataset | Task | Download |
|---|---|---|
| SUES-200 | drone to satellite | [authors' page](https://github.com/Reza-Zhu/SUES-200-Benchmark) |
| University-1652 | drone to satellite | [authors' page](https://github.com/layumi/University1652-Baseline) |
| DenseUAV | drone to satellite | [authors' page](https://github.com/Dmmm1997/DenseUAV) |
| FS-COCO | sketch to photo | [authors' page](https://github.com/pinakinathc/fscoco) |
| SketchyCOCO | sketch to photo | [authors' page](https://github.com/sysu-imsl/SketchyCOCO) |
| CARGO | aerial to ground person Re-ID | [authors' page](https://github.com/LinlyAC/VDT-AGPReID) |

[docs/DATA.md](docs/DATA.md) has the direct links, the folder layout, the splits, the training augmentation for each dataset and the nine test corruptions.

## Run

```bash
# train (or university1652, denseuav, fscoco, sketchy_coco, cargo)
python scripts/train.py --config configs/sues200/default.yaml

# evaluate on clean images
python scripts/eval.py --config configs/sues200/default.yaml --ckpt outputs/wbprior_sues200_best.pth

# evaluate on corrupted drone images
python scripts/eval_corruption.py --config configs/corruption_geo/sues200.yaml --ckpt outputs/wbprior_sues200_best.pth
```

The severity sweep and the pooling study are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Scope

This repository holds code only, with no trained weights or result files. It is a cleaned implementation of the method section and hyperparameter table of the paper, not the original experiment scripts, and it has not been retrained end to end. Expect some difference from the paper. Code for attaching the branch to other published retrievers is not included.

## Citation

```bibtex
@inproceedings{dao2027wbprior,
  title     = {Wasserstein-Barycenter Parts for Robust Visual Retrieval},
  author    = {Dao, Sy Duy Minh and Tran, Chi Nguyen and Huynh, Trung-Kiet and Pham, Phu-Hoa and Nguyen Lam, Phu Quy and Tran-Thanh, Long},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  note      = {arXiv:2612.37547}
}
```

## License

Code is released under the [MIT License](LICENSE). The datasets and the DINOv2 weights keep their own licenses.
