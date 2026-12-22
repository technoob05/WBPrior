# Running the experiments

Run every command from the repository root, after the [data](DATA.md) is in place.

## Train

```bash
python scripts/train.py --config configs/sues200/default.yaml
python scripts/train.py --config configs/university1652/default.yaml
python scripts/train.py --config configs/denseuav/default.yaml
python scripts/train.py --config configs/fscoco/default.yaml
python scripts/train.py --config configs/sketchy_coco/default.yaml
python scripts/train.py --config configs/cargo/default.yaml
```

Useful options: `--seed N` (default 42) and `--set KEY=VALUE` to change any config field, for example `--set OUTPUT_DIR=outputs/sues_s123`. Give each run its own `OUTPUT_DIR`, because file names depend only on the dataset.

A run writes `wbprior_<dataset>_best.pth` and `wbprior_<dataset>_summary.json`. The best epoch is chosen by R@1 on the benchmark's own test split, since these benchmarks have no separate validation split. State this when you report a selected checkpoint.

## Evaluate on clean images

```bash
python scripts/eval.py --config configs/sues200/default.yaml --ckpt outputs/wbprior_sues200_best.pth
```

Use the config of the dataset the checkpoint was trained on. The architecture fields in the config must match the checkpoint, otherwise loading stops with an error.

| Dataset | Reported |
|---|---|
| SUES-200 | both directions, overall and per altitude |
| University-1652 | both directions |
| DenseUAV | both directions, plus SDM@1/3/5 when the GPS file is present |
| FS-COCO, SketchyCOCO | sketch to image and image to sketch, R@1/5/10 |
| CARGO | ALL, GG, AA and AG, R@1/5/10 and mAP |

## Evaluate on corrupted images

```bash
python scripts/eval_corruption.py --config configs/corruption_geo/sues200.yaml --ckpt outputs/wbprior_sues200_best.pth
python scripts/eval_corruption.py --config configs/corruption_geo/uni1652.yaml --ckpt outputs/wbprior_university1652_best.pth
python scripts/eval_corruption.py --config configs/corruption_geo/denseuav.yaml --ckpt outputs/wbprior_denseuav_best.pth
```

This reports R@1 and AP for each corruption, their mean over the nine corruptions, and the mean of each group.

mCE-Geo divides the error of a model by the error of a fixed reference, IBN-Net50-a on SUES-200:

```text
mCE-Geo = mean over c of (100 - R_c) / max(100 - R_c_reference, 5)
```

To get it, evaluate your own IBN-Net50-a on SUES-200 under the same corruptions and pass the scores with `--reference-json ibn.json`. The file has both directions and all nine corruptions:

```text
{"experiment": "sues200_ibn",
 "final_results": {"gaussian_noise": {"D2S": {"R@1": <value>}, "S2D": {"R@1": <value>}}, ...}}
```

## Severity sweep (SUES-200)

```bash
python scripts/eval_severity.py --config configs/corruption_geo/sues200.yaml --ckpt outputs/wbprior_sues200_best.pth --out outputs/severity
```

## Matched study: what the scale adds

All arms share one recipe at 224 pixels and differ only in how patches are pooled (`bw`, `mean_std`, `mean`), how they are assigned to parts (`spectral`, `prototype`) and the seed. Each line of a job list is one arm.

```bash
bash scripts/run_matched_study.sh configs/matched_study/jobs_main.txt runs/main
bash scripts/run_matched_study.sh configs/matched_study/jobs_minimal.txt runs/minimal
```

The script trains each arm, runs the severity sweep and writes paired comparisons to `<runs>/summary`. For University-1652, train with `configs/matched_study/uni1652_224.yaml` and `--set AGGREGATION=...`.
