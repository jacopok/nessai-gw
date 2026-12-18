"""The old triangle actions' interfaces over :mod:`nessai_gw.folds`, for the
tests written against them (the coordinate and proposal tests, not the
group's: those are in test_folds*.py)."""

import numpy as np
import torch

from nessai_gw.folds import PrimeSpaceFoldAction, fold_group, triangle_frame
from nessai_gw.group_mixture import ET_EMR_PLANE_NORMAL, ET_EMR_VERTEX


def et_group(reference_time, polarisation_quarter=True, phase_reflection=None,
             phase=True, exchange=False, exchange_side="plateau",
             plane_normal=None, vertex=None, azimuth_offset=0.0,
             polarisation_offset=0.0):
    """The ET-EMR triangle's group (``a``, ``b1``, ``b2`` [, ``E``]);
    ``phase_reflection`` is ``a**2`` and ignored."""
    if not polarisation_quarter:
        raise ValueError("every fold group has the quarter turn a")
    frame = triangle_frame(
        ET_EMR_PLANE_NORMAL if plane_normal is None else np.asarray(plane_normal),
        ET_EMR_VERTEX if vertex is None else np.asarray(vertex),
        reference_time, azimuth_offset=azimuth_offset)
    return fold_group("triangle", frame,
                      folds=("a", "b1", "b2") + (("E",) if exchange else ()),
                      phase=phase, exchange_side=exchange_side,
                      polarisation_offset=polarisation_offset)


class OldAction:
    """A :class:`PrimeSpaceFoldAction` called as the old adapter was: the
    mapped dict alone, the group as ``_action``."""

    def __init__(self, action):
        self._new = action
        self._action = action.group

    def __call__(self, point_dict, modes, inverse=False):
        return self._new(point_dict, modes, inverse)[0]

    def preimages(self, point_dict, k):
        return self._new.preimages(point_dict, k)[0]

    def _cos_theta_jn(self, u, ra, sin_dec):
        """``cos theta_jn`` of the residual ``u``, unclamped for the cos
        coordinate (outside ``[-1, 1]`` off the prior)."""
        centre, k = self._new._theta_lock(ra, sin_dec, u)
        if self._new._ellipse is not None and self._new._ellipse_coordinate == "cos":
            return k * u + centre
        return torch.cos(k * u + centre)

    def __getattr__(self, name):
        return getattr(self._new, name)


def prime_action(group, prime_names, ellipse=None, ellipse_scale=1.0,
                 ellipse_coordinate="angle", sheet=None, time=None):
    """``PrimeSpaceTriangularGroupAction(base, ...)`` (``time`` ignored:
    the detector-centre time is passed through)."""
    return OldAction(PrimeSpaceFoldAction(
        group, prime_names, ellipse=ellipse, ellipse_scale=ellipse_scale,
        ellipse_coordinate=ellipse_coordinate, sheet=sheet))
