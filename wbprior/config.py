"""WBPrior configuration singleton.

Covers cross-view UAV (SUES-200 / University-1652 / DenseUAV), cross-domain
benchmarks (FSCOCO / SketchyCOCO / CARGO), and the Corruption-Geo robustness
benchmark (Hendrycks ImageNet-C convention, 9 conds x severity 5).
"""
from dataclasses import dataclass, field, fields, asdict
from typing import List, Dict
import yaml


DEFAULT_DINOV2_REPO = (
    "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
)
DEFAULT_DINOV2_STUDENT_MODEL = "dinov2_vits14"
DEFAULT_DINOV2_TEACHER_MODEL = "dinov2_vitb14"


@dataclass
class Config:
    DATASET: str = "sues200"  # sues200 | university1652 | denseuav | fscoco | sketchy_coco | cargo

    # Generic
    DATA_ROOT: str = "./data/university1652"
    OUTPUT_DIR: str = "./outputs"
    IMG_SIZE: int = 448
    SEED: int = 42
    USE_AMP: bool = True

    # ----- UAV (SUES-200) -----
    SUES_ROOT: str = "./data/sues200"
    DRONE_DIR: str = "drone-view"
    SAT_DIR: str = "satellite-view"
    ALTITUDES: List[str] = field(default_factory=lambda: ["150", "200", "250", "300"])
    ALT_TO_IDX: Dict[str, int] = field(default_factory=lambda: {"150": 0, "200": 1, "250": 2, "300": 3})
    NUM_ALTITUDES: int = 4
    NUM_CLASSES: int = 0   # set by trainer from train_ds.num_classes / num_ids
    TRAIN_LOCS: List[int] = field(default_factory=lambda: list(range(1, 121)))
    TEST_LOCS: List[int] = field(default_factory=lambda: list(range(121, 201)))

    # ----- DenseUAV -----
    DENSEUAV_ROOT: str = "./data/denseuav"
    HEIGHTS: List[str] = field(default_factory=lambda: ["H80", "H90", "H100"])
    DENSE_GPS_FILE: str = "Dense_GPS_ALL.txt"

    # ----- FSCOCO -----
    FSCOCO_ROOT: str = "./data/fscoco"

    # ----- SketchyCOCO Scene -----
    SKETCHY_COCO_ROOT: str = "./data/sketchy_coco"

    # ----- CARGO (VDT-AGPReID) -----
    CARGO_ROOT: str = "./data/cargo"
    CARGO_AERIAL_CAMS: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])

    # ----- Model -----
    N_PARTS: int = 12
    PART_DIM: int = 256
    EMBED_DIM: int = 768
    CLUSTER_TEMP: float = 0.07
    UNFREEZE_BLOCKS: int = 6
    DINOV2_REPO: str = DEFAULT_DINOV2_REPO
    DINOV2_STUDENT_MODEL: str = DEFAULT_DINOV2_STUDENT_MODEL
    DINOV2_TEACHER_MODEL: str = DEFAULT_DINOV2_TEACHER_MODEL

    # ----- WBP-specific (Bures-Wasserstein, spectral, functional map) -----
    BARY_STALK_DIM: int = 32
    BARY_FIXED_PT_ITERS: int = 1
    # Controlled representation ablations.  `bw` is the deployed path;
    # `mean_std` keeps the learned spread with a direct weighted average;
    # `mean` removes the spread channel while leaving assignment and readout
    # unchanged.  These flags are for matched experiments, not new modules.
    AGGREGATION: str = "bw"  # bw | mean_std | mean
    # Which patches feed which part: `spectral` reads the assignment from
    # Laplacian eigenvectors (deployed); `prototype` uses a learned bank of
    # part prototypes with a cosine softmax, for the assignment-by-aggregation
    # factorial.
    ASSIGNMENT: str = "spectral"  # spectral | prototype
    UAPA_WEIGHT: float = 1.0  # 0 removes the proxy-alignment term (minimal-recipe study)
    BW_WEIGHT: float = 1.0  # cross-view W2 consistency between paired parts
    SINKHORN_EPS: float = 0.1
    SINKHORN_ITERS: int = 20
    ASSIGN_TEMP: float = 0.07
    SPECTRAL_KNN: int = 8
    SPECTRAL_DOWNSAMPLE: int = 4

    # Functional-map cross-view alignment (Ovsjanikov 2012)
    FMAP_DESC_WEIGHT: float = 1.0
    FMAP_ORTH_WEIGHT: float = 0.1

    # Spectral part-quality regularizers
    RAYLEIGH_WEIGHT: float = 1.0
    ORTH_WEIGHT: float = 1.0
    EIGENGAP_WEIGHT: float = 0.1

    # Patch NCE
    PATCH_NCE_WEIGHT: float = 0.3
    PATCH_NCE_SAMPLES: int = 64

    # VICReg
    VICREG_WEIGHT: float = 0.5
    VICREG_SIM_COEFF: float = 25.0
    VICREG_STD_COEFF: float = 25.0
    VICREG_COV_COEFF: float = 1.0

    # Circle
    CIRCLE_MARGIN: float = 0.25
    CIRCLE_GAMMA: int = 256

    # Loss bookkeeping
    PROXY_MARGIN: float = 0.1
    PROXY_ALPHA: int = 32
    EMA_DECAY: float = 0.999
    MASK_RATIO: float = 0.30
    RECON_WARMUP: int = 10
    DISTILL_TEMP: float = 4.0
    NUM_LOSS_GROUPS: int = 4
    GATE_SPARSITY: float = 0.1

    # Hard mining
    MINE_INTERVAL: int = 10
    HARD_RATIO_START: float = 0.3
    HARD_RATIO_END: float = 0.8
    TOP_K_HARD: int = 10

    # Teacher
    TEACHER_DIM: int = 768

    # ----- Training -----
    NUM_EPOCHS: int = 60
    EVAL_INTERVAL: int = 5
    EVAL_BATCH_SIZE: int = 64
    EVAL_NUM_WORKERS: int = 2
    EVAL_S2D: bool = True  # False: D->S only (matched studies report D->S)
    EVAL_QUERY_STRIDE: int = 1  # keep every n-th SUES-200 test query (reduced-budget studies)
    P_CLASSES: int = 16
    K_SAMPLES: int = 4
    LR: float = 3e-4
    BACKBONE_LR: float = 3e-5
    WEIGHT_DECAY: float = 0.05
    WARMUP_EPOCHS: int = 5
    NUM_WORKERS: int = 2

    # ----- Corruption-Geo benchmark (Hendrycks, 9 conds x sev 5) -----
    # Test-time only on UAV datasets; train stays clean (MuSeNet excepted in
    # the paper, not relevant to WBPrior method).
    CORRUPTION_CONDITIONS: List[str] = field(default_factory=lambda: [
        "normal",
        "gaussian_noise", "shot_noise", "speckle_noise", "iso_noise",
        "defocus_blur", "motion_blur", "pixelate",
        "perspective", "rotation",
    ])
    CORRUPTION_SEVERITY: int = 5  # endpoint matches paper Sec. corruption_geo


CFG = Config()


def load_config(path: str) -> Config:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    known_fields = {config_field.name for config_field in fields(Config)}
    for key in data:
        if key not in known_fields:
            raise KeyError(f"Unknown config key: {key}")
    defaults = Config()
    for config_field in fields(Config):
        setattr(CFG, config_field.name, getattr(defaults, config_field.name))
    for k, v in data.items():
        setattr(CFG, k, v)
    return CFG


def dump_config() -> dict:
    return asdict(CFG)
