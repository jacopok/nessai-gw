"""origami's folds: the discrete symmetries of a detector network, as maps
of the physical parameters (:mod:`.generators`), assembled into the finite
group nessai's group mixture folds (:mod:`.group`), one per kind of network
(:mod:`.presets`), and acting on the flow's coordinates (:mod:`.prime`)."""

from .frame import FrameState, SiteFrame, interferometer_geometry
from .generators import (AzimuthQuarter, CrossBlindFlip, Exchange, Fold,
                         Mirror, PolarisationQuarter, exchange_shift)
from .group import FOLD_PARAMETERS, FoldGroup
from .prime import PhysicalFoldAction, PrimeSpaceFoldAction
from .presets import (NETWORK_FOLDS, coplanar_frame, coplanar_normal,
                      default_folds, fold_group, network_group, network_kind, single_frame,
                      triangle_frame)

__all__ = [
    "AzimuthQuarter", "CrossBlindFlip", "Exchange", "FOLD_PARAMETERS", "Fold",
    "FoldGroup", "FrameState", "Mirror", "NETWORK_FOLDS",
    "PhysicalFoldAction", "PolarisationQuarter", "PrimeSpaceFoldAction", "SiteFrame", "coplanar_frame", "coplanar_normal",
    "default_folds", "exchange_shift", "fold_group", "interferometer_geometry", "network_group",
    "network_kind", "single_frame", "triangle_frame",
]
