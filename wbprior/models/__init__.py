"""WBPrior model components."""
from .backbone import DINOv2Backbone, DINOv2Teacher
from .film import ConditionalAltitudeFiLM
from .spectral_parts import LaplacianSpectralPartDiscovery
from .bw_barycenter import bw_barycenter
from .functional_map import functional_map, spectral_descriptors, fmap_losses
from .fusion import TwoWayFusionGate
from .heads import PartAwarePooling, MaskedPartReconstruction, AltitudePredictionHead
from .wbprior import WBPriorModel

__all__ = [
    "DINOv2Backbone", "DINOv2Teacher",
    "ConditionalAltitudeFiLM",
    "LaplacianSpectralPartDiscovery", "bw_barycenter",
    "functional_map", "spectral_descriptors", "fmap_losses",
    "TwoWayFusionGate",
    "PartAwarePooling", "MaskedPartReconstruction", "AltitudePredictionHead",
    "WBPriorModel",
]
