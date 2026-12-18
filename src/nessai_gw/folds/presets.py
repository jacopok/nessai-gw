"""The fold groups of the detector networks.

=========================  ===============================  ===========
network                    folds                            order
=========================  ===============================  ===========
triangle (ET-Delta)        a, b1, b2 [, E]                  32 [64]
one L-shaped detector      a, b1, c1, b2, c2                128
                           or a, b1, b2, E                  64
coplanar sites             a, b2                            8
other networks             a                                4
=========================  ===============================  ===========

(halve the orders when the phase is not a coordinate).  ``folds`` picks a
subset (``a`` is always kept), e.g. to show a run without one of them;
``"all"`` is every fold but the exchange ``E``, which is opt-in (the orders
without brackets).

For one L the exchange does not combine with ``c1`` or ``c2``: ``E c1
E^-1`` and ``E c2 E^-1`` are symmetries (a single detector records one
complex number, so the likelihood's level sets are continuous) but not
elements of the group.  ``E`` with ``c1`` (or ``c2``) generates a group of
order 256 whose elements that fix ``(cos vartheta, cos theta_jn)`` shift
``lambda``, ``psi`` and ``phase`` by amounts that depend on the point, so it
has no fundamental domain made of fixed cuts; ``E`` with both generates an
infinite group (the orbit of a point grows without bound).  The tests
check these statements numerically.
"""

from __future__ import annotations

import numpy as np

from .frame import SiteFrame, interferometer_geometry
from .generators import (AzimuthQuarter, CrossBlindFlip, Exchange, Mirror,
                         PolarisationQuarter)
from .group import FoldGroup

#: the folds each kind of network has, in the order they are applied (the
#: last first)
NETWORK_FOLDS = {
    "triangle": ("a", "b1", "b2", "E"),
    "single": ("a", "c2", "b1", "c1", "b2", "E"),
    "coplanar": ("a", "b2"),
    "network": ("a",),
}

#: the mode-index digits, least significant first (the triangle's are those
#: of the group it always had: rotation, reflection, exchange, quarter turn)
_DIGITS = {
    "triangle": ("b1", "b2", "E", "a"),
    "single": ("b1", "c1", "b2", "c2", "E", "a"),
    "coplanar": ("b2", "a"),
    "network": ("a",),
}

#: sign of the exchange's phase shift in bilby's phase convention (fixed by
#: the strain-invariance test)
EXCHANGE_PHASE_SIGN = -1.0

#: folds that "all" leaves out: the exchange is opt-in (for one L it excludes
#: c1 and c2, which "all" keeps)
_NOT_IN_ALL = {"triangle": ("E",), "single": ("E",)}

#: pairs of folds that cannot be combined
_EXCLUSIVE = {"single": (("E", "c1"), ("E", "c2"))}


def _make_fold(name, phase):
    if name == "a":
        return PolarisationQuarter(phase=phase)
    if name == "b1":
        return AzimuthQuarter()
    if name == "b2":
        return Mirror("b2", [0.0, 0.0, 1.0])
    if name == "c1":
        return Mirror("c1", [0.0, 1.0, 0.0], swaps_arms=True)
    if name == "c2":
        return CrossBlindFlip()
    if name == "E":
        return Exchange(phase_sign=EXCHANGE_PHASE_SIGN)
    raise ValueError(f"unknown fold {name!r}")


def default_folds(kind):
    """The folds ``"all"`` stands for in a network of the given ``kind``."""
    return tuple(n for n in NETWORK_FOLDS[kind]
                 if n not in _NOT_IN_ALL.get(kind, ()))


def fold_group(kind, frame, folds="all", phase=True, exchange_side="plateau",
               polarisation_offset=0.0, phase_offset=0.0):
    """The group of a network of the given ``kind`` (see the module table).

    ``folds``: ``"all"`` or an iterable of fold names, a subset of the
    network's (``a`` is added if missing)."""
    if kind not in NETWORK_FOLDS:
        raise ValueError(f"unknown network kind {kind!r}")
    available = NETWORK_FOLDS[kind]
    if folds == "all":
        chosen = set(default_folds(kind))
    else:
        chosen = set(folds) | {"a"}
    unknown = chosen - set(available)
    if unknown:
        raise ValueError(f"folds {sorted(unknown)} are not symmetries of a "
                         f"{kind} network (it has {list(available)})")
    for a, b in _EXCLUSIVE.get(kind, ()):
        if a in chosen and b in chosen:
            raise ValueError(
                f"folds {a} and {b} of a {kind} network do not generate a "
                f"group with a fundamental domain of fixed cuts (see "
                f"nessai_gw.folds.presets); use one or the other")
    names = [n for n in available if n in chosen]
    digits = [n for n in _DIGITS[kind] if n in chosen]
    return FoldGroup(None if kind == "network" else frame,
                     [_make_fold(n, phase) for n in names], digits=digits,
                     exchange_side=exchange_side,
                     polarisation_offset=polarisation_offset, phase=phase,
                     phase_offset=phase_offset)


def triangle_frame(plane_normal, vertex, reference_time, azimuth_offset=0.0):
    """The frame of a triangle (the Earth's axis projected as ``x``)."""
    return SiteFrame(plane_normal, vertex, reference_time,
                     azimuth_offset=azimuth_offset)


def single_frame(ifo, reference_time, vertex=None):
    """The frame of one L-shaped interferometer: its normal, with the arm
    bisector as ``x`` (``c1``'s mirror plane) and its tensor (``c2``)."""
    normal, bisector, site, tensor = interferometer_geometry(ifo)
    vertex = site if vertex is None else vertex
    return SiteFrame(normal, vertex, reference_time,
                     azimuth_reference=bisector, detector_tensor=tensor)


def coplanar_normal(interferometers, atol=1e-6):
    """The common plane normal of coplanar interferometers, which the
    baseline must lie in too; raises if they are not coplanar."""
    geo = [interferometer_geometry(ifo) for ifo in interferometers]
    n0 = geo[0][0]
    for n, _, vertex, _ in geo[1:]:
        if abs(abs(n @ n0) - 1.0) > atol:
            raise ValueError("the interferometers' planes are not parallel")
        if abs((vertex - geo[0][2]) @ n0) > atol * np.linalg.norm(vertex):
            raise ValueError("the baseline is not in the interferometers' plane")
    return n0


def coplanar_frame(interferometers, reference_time, vertex=None):
    """The frame of coplanar interferometers (by default at the mean
    vertex)."""
    geo = [interferometer_geometry(ifo) for ifo in interferometers]
    if vertex is None:
        vertex = np.mean([g[2] for g in geo], axis=0)
    return SiteFrame(coplanar_normal(interferometers), vertex, reference_time)


def network_kind(interferometers, atol=1e-6):
    """``"triangle"``, ``"single"``, ``"coplanar"`` or ``"network"`` for a
    list of bilby interferometers: a triangle is three co-located
    interferometers in one plane at 60 degrees."""
    ifos = list(interferometers)
    if len(ifos) == 1:
        return "single"
    vertices = np.array([np.asarray(i.geometry.vertex, float) for i in ifos])
    spread = np.max(np.linalg.norm(vertices - vertices.mean(0), axis=1))
    if len(ifos) == 3 and spread < 1e5:  # one site (an ET triangle: ~6 km)
        return "triangle"
    try:
        coplanar_normal(ifos, atol)
    except ValueError:
        return "network"
    return "coplanar"


def network_group(interferometers, reference_time, folds="all", phase=True,
                  exchange_side="plateau", polarisation_offset=0.0,
                  azimuth_offset=0.0, kind=None, vertex=None):
    """The fold group of a list of bilby interferometers (``kind`` overrides
    :func:`network_kind`).

    ``vertex``: where the frame's detector-centre time is taken (the
    proposal's ``vertex``), by default the site (the mean of the
    interferometers' vertices).  The folds keep that time only if they fix
    the point: ``b1``, ``c1`` and ``E`` need it on the plane normal through
    the site, ``b2`` anywhere in the plane (a coplanar pair's SNR-weighted
    barycentre is on its baseline)."""
    ifos = list(interferometers)
    kind = kind or network_kind(ifos)
    if vertex is not None:
        vertex = np.asarray(vertex, dtype=float)
    if kind == "single":
        frame = single_frame(ifos[0], reference_time, vertex)
    elif kind == "triangle":
        geo = [interferometer_geometry(i) for i in ifos]
        normal = np.mean([g[0] for g in geo], axis=0)
        if vertex is None:
            vertex = np.mean([g[2] for g in geo], axis=0)
        frame = triangle_frame(normal, vertex, reference_time, azimuth_offset)
    elif kind == "coplanar":
        frame = coplanar_frame(ifos, reference_time, vertex)
    else:
        frame = None
    return fold_group(kind, frame, folds=folds, phase=phase,
                      exchange_side=exchange_side,
                      polarisation_offset=polarisation_offset)
