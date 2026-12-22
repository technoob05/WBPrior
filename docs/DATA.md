# Data: download, layout, processing

The datasets are not redistributed here. Download each one from its authors and follow their license.

## 1. Download

| Dataset | Task | Source | Direct link |
|---|---|---|---|
| SUES-200 | drone to satellite | [Reza-Zhu/SUES-200-Benchmark](https://github.com/Reza-Zhu/SUES-200-Benchmark) | [Google Drive](https://drive.google.com/file/d/1UyVyFJ_pRaJHIr_eBY2HL7gkS5y9UxqI/view) |
| University-1652 | drone to satellite | [layumi/University1652-Baseline](https://github.com/layumi/University1652-Baseline) | [request form](https://github.com/layumi/University1652-Baseline/blob/master/Request.md) |
| DenseUAV | drone to satellite | [Dmmm1997/DenseUAV](https://github.com/Dmmm1997/DenseUAV) | [Hugging Face](https://huggingface.co/datasets/Dmmm997/DenseUAV) |
| FS-COCO | sketch to photo | [pinakinathc/fscoco](https://github.com/pinakinathc/fscoco) | [tar.gz](http://cvssp.org/data/fscoco/fscoco.tar.gz) or [Google Drive](https://drive.google.com/file/d/1sjWoONedi9PBK4aQFNJUEL7diFJ7FyIN/view) |
| SketchyCOCO (scene level) | sketch to photo | [sysu-imsl/SketchyCOCO](https://github.com/sysu-imsl/SketchyCOCO) | [Google Drive](https://drive.google.com/file/d/1ApjDhGjtqfFEMzm6dmyhS-2aXnnYLxnj/view) |
| CARGO | aerial to ground person Re-ID | [LinlyAC/VDT-AGPReID](https://github.com/LinlyAC/VDT-AGPReID) | [Google Drive](https://drive.google.com/file/d/1yDjyH0VtW7efxP3vgQjIqTx2oafCB67t/view) |

## 2. Folder layout

Unpack everything under `./data/`. To use another location, copy a config and change its root path (`SUES_ROOT`, `DATA_ROOT`, `DENSEUAV_ROOT`, `FSCOCO_ROOT`, `SKETCHY_COCO_ROOT`, `CARGO_ROOT`), or pass `--set SUES_ROOT=/path` to `scripts/train.py`.

```text
data/sues200/
  drone-view/<location>/{150,200,250,300}/<image>
  satellite-view/<location>/0.png

data/university1652/
  train/{drone,satellite}/<building>/<image>.jpg
  test/{query_drone,gallery_satellite,query_satellite,gallery_drone}/<building>/<image>.jpg

data/denseuav/
  train/{drone,satellite}/<location>/{H80,H90,H100}.{JPG,tif}
  test/query_drone/<location>/{H80,H90,H100}.JPG
  test/gallery_satellite/<location>/{H80,H90,H100}.tif
  Dense_GPS_ALL.txt                      # optional, only for SDM@K

data/fscoco/
  raster_sketches/<user>/<image>.jpg
  images/<user>/<image>.jpg
  val_normal.txt
  val_unseen_user.txt

data/sketchy_coco/
  Scene/Sketch/paper_version/{trainInTrain,val}/<stem>.png
  Scene/GT/{trainInTrain,val}/<stem>.{png,jpg}

data/cargo/
  {train,query,gallery}/**/Cam<camera>_<condition>_<person>_<frame>.jpg
```

The SUES-200 archive names its drone folder `drone_view_512`. Rename it:

```bash
mv data/sues200/drone_view_512 data/sues200/drone-view
```

## 3. Splits and pairs

| Dataset | Split used by the loader |
|---|---|
| SUES-200 | 120 training and 80 test locations. All 200 satellite tiles form the drone-to-satellite gallery. |
| University-1652 | The official train and test folders. There is no altitude label, so one altitude bin is used. |
| DenseUAV | The official train and test folders at three heights. Files with `_old` in the name are skipped. |
| FS-COCO | `val_normal.txt` is the test list. Training excludes the images in both list files. |
| SketchyCOCO | `trainInTrain` for training, `val` for testing. Sketch and photo are matched by file stem. |
| CARGO | Official folders. Cameras 1 to 5 are aerial, 6 to 13 are ground. Each training item is one aerial and one ground image of the same person. |

## 4. Image processing and training augmentation

Everything runs on the fly in the data loader, so no preprocessed copy has to be created. All images are normalized with the ImageNet mean and standard deviation. The input side is `IMG_SIZE` in each config: 448 for SUES-200, University-1652, DenseUAV and SketchyCOCO, 336 for CARGO, 224 for FS-COCO and the matched study.

**SUES-200, University-1652, DenseUAV, FS-COCO** ([`transforms.py`](../wbprior/data/transforms.py)). The image is resized to a square. For FS-COCO the sketch uses the drone column and the photo uses the satellite column.

| Step | Drone / sketch | Satellite / photo |
|---|---|---|
| Horizontal flip | p = 0.5 | p = 0.5 |
| Vertical flip | none | p = 0.5 |
| Rotation by 0, 90, 180 or 270 degrees | DenseUAV only | DenseUAV only |
| Random resized crop | scale 0.8 to 1.0 | scale 0.8 to 1.0 |
| Color jitter (brightness, contrast, saturation, hue) | 0.2, 0.2, 0.2, 0.05 | 0.2, 0.2, 0.2, 0.05 |
| Random grayscale | p = 0.02 | p = 0.02 |
| Random erasing | p = 0.1, area 0.02 to 0.15 | p = 0.1, area 0.02 to 0.15 |

**SketchyCOCO** ([`sketchy_coco.py`](../wbprior/data/sketchy_coco.py)). The longer side is resized to `IMG_SIZE` and the image is padded to a square, white for sketches and black for photos.

- Sketch: horizontal flip (p = 0.5), random affine (8 degrees, 4% shift, scale 0.92 to 1.08).
- Photo: horizontal flip (p = 0.5), color jitter (0.2, 0.2, 0.2, 0.05), grayscale (p = 0.1).
- Edge map: an extra positive for training. Canny edges of the photo, with a low threshold drawn from 50 to 100 and a high threshold from 150 to 200, thickened with a 2 x 2 dilation and inverted to black strokes on white. Then horizontal flip (p = 0.5).

**CARGO** ([`cargo.py`](../wbprior/data/cargo.py)). Aspect-preserving resize and padding to a square, 10 pixels of extra padding with a random crop back to size, horizontal flip (p = 0.5), color jitter (0.2, 0.2, 0.2, 0.05) and random erasing (p = 0.5, area 0.02 to 0.4). Ground images also get a random perspective change (distortion 0.3, p = 0.5).

**Testing.** Resize to a square, or resize and pad for SketchyCOCO and CARGO, then normalize. There is no test-time augmentation and no re-ranking.

## 5. Corrupted test images (Corruption-Geo)

The corruptions are not used in training. They are applied to the **drone test images only**, before resizing; satellite images stay clean. No download is needed: [`corruption_geo.py`](../wbprior/data/corruption_geo.py) generates them with fixed random seeds, so every model sees the same corrupted images. The table gives severity 5, the level used in the paper. Severities 1 to 4 scale each strength toward the clean image (`eval_severity.py`).

| Group | Corruption | Severity 5 |
|---|---|---|
| Sensor | Gaussian noise | additive, std 0.38 |
| | Shot noise | Poisson, rate 15 |
| | Speckle noise | multiplicative, std 0.35 |
| | ISO noise | brightness x 0.55, luma noise 0.10, chroma noise 0.18 |
| Optical | Defocus blur | disk of radius 10 pixels |
| | Motion blur | line kernel of 26 pixels |
| | Pixelate | downsample to 15%, then nearest-neighbor upsample |
| Geometric | Perspective | corners moved by up to 40% of the image size |
| | Rotation | angle drawn once from -30 to 30 degrees |

Noise levels are on a 0 to 1 pixel scale. To save corrupted copies of your own images:

```python
from PIL import Image
from wbprior.data.corruption_geo import CORRUPTION_CONDITIONS, build_corruption_augmenters, apply_corruption

image = Image.open("drone.png").convert("RGB")
for name, augment in zip(CORRUPTION_CONDITIONS, build_corruption_augmenters(severity=5)):
    apply_corruption(image, augment).save(f"drone_{name}.png")
```
