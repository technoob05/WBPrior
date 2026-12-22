"""Per-benchmark dataloaders for WBPrior.

Cross-view UAV  : sues200, university1652, denseuav
Cross-domain    : fscoco, sketchy_coco, cargo
Robustness      : corruption_geo (Hendrycks 9-cond test-time wrapper)
Shared          : transforms, samplers
"""
from .sues200 import SUES200Dataset, build_full_gallery_paths  # noqa: F401
from .university1652 import (  # noqa: F401
    University1652TrainDataset, University1652TestDataset,
)
from .denseuav import DenseUAVDataset  # noqa: F401
from .fscoco import FSCOCODataset  # noqa: F401
from .sketchy_coco import (  # noqa: F401
    SketchyCocoSceneDataset, photo_to_edge_map,
    build_sketch_transform, build_photo_transform, build_edge_transform,
)
from .cargo import (  # noqa: F401
    CARGOTrainPairDataset, CARGOEvalDataset, PKSampler as CARGOPKSampler,
    build_aerial_transform, build_ground_transform, build_eval_transform,
)
from .samplers import HardNegativeMiner, HardPKSampler, PKSampler  # noqa: F401
from .transforms import (  # noqa: F401
    DiscreteRotation, AspectPreservingPad,
    get_drone_transforms, get_sat_transforms,
)
from .corruption_geo import (  # noqa: F401
    CORRUPTION_CONDITIONS, GROUPS as CORRUPTION_GROUPS,
    build_corruption_augmenters, apply_corruption, mce_geo, group_means,
)

