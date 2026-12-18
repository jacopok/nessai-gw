"""The detector frame the folds act in.

A fold moves the source direction and the polarisation basis rigidly in the
frame of a detector (or of a set of coplanar detectors): its plane normal is
the frame's ``z`` axis, and an in-plane reference direction (the arm bisector
of an L, any fixed direction for a triangle) its ``x`` axis.  A point is
carried into the frame as a :class:`FrameState`, the Cartesian source
direction ``w`` and polarisation vector ``m`` (bilby's convention, Nishizawa et
al. 2009: ``m = -u sin psi - v cos psi``), acted on, and carried back.

Everything here is in the measure-preserving physical coordinates ``ra``,
``sin_dec``, ``cos_theta_jn``, ``psi``, ``phase``, ``phi_jl``,
``geocent_time``: rotations and reflections of the sphere preserve ``d(ra)
d(sin_dec)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .._geometry import SPEED_OF_LIGHT, greenwich_mean_sidereal_time

_TWO_PI = 2.0 * np.pi
_HALF_PI = 0.5 * np.pi


def uvw(phi, theta):
    """bilby's frame vectors ``(u, v, w)`` (``theta-hat``, ``phi-hat``, radial)
    for the colatitude ``theta`` and azimuth ``phi``."""
    cp, sp = torch.cos(phi), torch.sin(phi)
    ct, st = torch.cos(theta), torch.sin(theta)
    zero = torch.zeros_like(phi)
    u = torch.stack([cp * ct, ct * sp, -st], dim=-1)
    v = torch.stack([-sp, cp, zero], dim=-1)
    w = torch.stack([st * cp, st * sp, ct], dim=-1)
    return u, v, w


def polarisation_vector(psi, u, v):
    """bilby's ``m = -u sin psi - v cos psi``."""
    return -u * torch.sin(psi)[..., None] - v * torch.cos(psi)[..., None]


def polarisation_angle(m, u, v):
    """``psi`` in ``(-pi, pi]`` from ``m = -u sin psi - v cos psi``."""
    return torch.atan2(-(m * u).sum(-1), -(m * v).sum(-1))


def _angles(w):
    """``(phi, theta)`` of the unit vector ``w``."""
    theta = torch.acos(torch.clamp(w[..., 2], -1.0, 1.0))
    phi = torch.atan2(w[..., 1], w[..., 0])
    return phi, theta


@dataclass
class FrameState:
    """A point in the detector frame.

    ``w``: unit vector towards the source; ``m``: polarisation vector, both
    ``[N, 3]`` in the frame. ``c``: ``cos theta_jn``. ``phase`` / ``phi_jl``
    (``None`` when not coordinates) and ``extra``, the other coordinates,
    which no fold moves.
    """

    w: torch.Tensor
    m: torch.Tensor
    c: torch.Tensor
    phase: torch.Tensor | None = None
    phi_jl: torch.Tensor | None = None
    extra: dict = field(default_factory=dict)

    # -- frame angles ---------------------------------------------------

    @property
    def lam(self):
        """Azimuth about the normal, from the frame's ``x`` axis."""
        return torch.atan2(self.w[..., 1], self.w[..., 0])

    @property
    def s(self):
        """``cos vartheta``: the component along the normal."""
        return torch.clamp(self.w[..., 2], -1.0, 1.0)

    def basis(self):
        """bilby's ``(u, v)`` at the source direction, in the frame."""
        phi, theta = _angles(self.w)
        u, v, _ = uvw(phi, theta)
        return u, v

    @property
    def psi_d(self):
        """The polarisation angle in the frame, in ``(-pi, pi]``."""
        u, v = self.basis()
        return polarisation_angle(self.m, u, v)

    def with_psi_d(self, psi_d):
        """A copy with the frame polarisation angle ``psi_d``."""
        u, v = self.basis()
        return self.replace(m=polarisation_vector(psi_d, u, v))

    def with_sky(self, lam, s, psi_d):
        """A copy at the frame sky ``(lam, s)`` with polarisation ``psi_d``."""
        theta = torch.acos(torch.clamp(s, -1.0, 1.0))
        u, v, w = uvw(lam, theta)
        return self.replace(w=w, m=polarisation_vector(psi_d, u, v))

    def replace(self, **changes):
        out = FrameState(self.w, self.m, self.c, self.phase, self.phi_jl,
                         dict(self.extra))
        for k, val in changes.items():
            setattr(out, k, val)
        return out

    def where(self, mask, other):
        """Rows of ``other`` where ``mask``, of ``self`` elsewhere."""
        def pick(a, b):
            if a is None:
                return None
            return torch.where(mask[..., None] if a.dim() == 2 else mask, b, a)
        return FrameState(pick(self.w, other.w), pick(self.m, other.m),
                          pick(self.c, other.c), pick(self.phase, other.phase),
                          pick(self.phi_jl, other.phi_jl), dict(self.extra))


class SiteFrame:
    """The frame of a planar detector site (a triangle, an L, or coplanar
    Ls), at a fixed orientation of the Earth.

    Parameters
    ----------
    plane_normal : array_like
        Earth-fixed unit normal of the detectors' plane (the frame's ``z``).
    vertex : array_like
        Earth-fixed position (m) where the arrival time is held fixed when a
        fold moves the sky: ``geocent_time`` moves by the change of the
        geocentre-to-``vertex`` delay.  For coplanar sites any point of the
        baseline works, since the folds keep the delays between them.
    reference_time : float
        GPS time of the event: its GMST orients the Earth.
    azimuth_reference : array_like, optional
        Earth-fixed direction whose projection onto the plane is the frame's
        ``x`` axis (an L's arm bisector, about which its mirror fold
        reflects).  Default: the Earth's rotation axis projected, as the
        triangle's group always had.
    azimuth_offset : float, optional
        A further rotation (rad) of ``x`` about the normal, which moves the
        seams of the sky's fundamental domain.  Default 0.
    detector_tensor : array_like, optional
        Earth-fixed ``3 x 3`` tensor of a single interferometer: its
        cross-blind polarisation angle (the inclination flip ``c2``).
    """

    def __init__(self, plane_normal, vertex, reference_time,
                 azimuth_reference=None, azimuth_offset=0.0,
                 detector_tensor=None):
        e3 = np.asarray(plane_normal, dtype=float)
        e3 = e3 / np.linalg.norm(e3)
        ref = (np.array([0.0, 0.0, 1.0]) if azimuth_reference is None
               else np.asarray(azimuth_reference, dtype=float))
        e1 = ref - (ref @ e3) * e3
        if np.linalg.norm(e1) < 1e-12:
            raise ValueError("azimuth_reference is along the plane normal")
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(e3, e1)
        if azimuth_offset:
            co, so = np.cos(azimuth_offset), np.sin(azimuth_offset)
            e1, e2 = co * e1 + so * e2, -so * e1 + co * e2
        self.plane_normal = e3
        self.azimuth_offset = float(azimuth_offset)
        #: rows e1, e2, e3: Earth-fixed -> frame
        self.basis = np.stack([e1, e2, e3])
        self._basis = torch.as_tensor(self.basis, dtype=torch.float64)
        self.vertex = np.asarray(vertex, dtype=float)
        self._vertex = torch.as_tensor(self.vertex, dtype=torch.float64)
        self.detector_tensor = (None if detector_tensor is None
                                else np.asarray(detector_tensor, dtype=float))
        self._tensor_f = (
            None if detector_tensor is None
            else torch.as_tensor(self.basis @ self.detector_tensor @ self.basis.T,
                                 dtype=torch.float64))
        self.reference_time = float(reference_time)
        self.merger_gmst = greenwich_mean_sidereal_time(self.reference_time)
        self.set_gmst(self.merger_gmst)

    def set_gmst(self, gmst):
        """Place the frame at the Earth's orientation ``gmst``."""
        self.gmst = float(gmst)
        g = self.gmst
        rz = np.array([[np.cos(g), np.sin(g), 0.0],
                       [-np.sin(g), np.cos(g), 0.0],
                       [0.0, 0.0, 1.0]])
        #: equatorial Cartesian sky vector -> frame vector
        self.sky_frame_rotation = self.basis @ rz

    # -- physical point <-> frame state -----------------------------------

    def to_state(self, point):
        """The frame state of the physical point dict ``point`` (``ra``,
        ``sin_dec``, ``cos_theta_jn``, ``psi`` and, if present, ``phase``,
        ``phi_jl``; the other keys are carried in ``extra``)."""
        ra, sin_dec, psi = point["ra"], point["sin_dec"], point["psi"]
        basis = self._basis.to(ra.dtype)
        dec = torch.asin(torch.clamp(sin_dec, -1.0, 1.0))
        u, v, w = uvw(ra - self.gmst, _HALF_PI - dec)
        m = polarisation_vector(psi, u, v)
        known = {"ra", "sin_dec", "cos_theta_jn", "psi", "phase", "phi_jl"}
        return FrameState(
            w=w @ basis.T, m=m @ basis.T, c=point["cos_theta_jn"],
            phase=point.get("phase"), phi_jl=point.get("phi_jl"),
            extra={k: val for k, val in point.items() if k not in known})

    def to_point(self, state):
        """Inverse of :meth:`to_state` (``psi`` in ``[0, pi)``, ``phase`` and
        ``phi_jl`` in ``[0, 2 pi)``)."""
        basis = self._basis.to(state.w.dtype)
        w = state.w @ basis
        m = state.m @ basis
        phi, theta = _angles(w)
        u, v, _ = uvw(phi, theta)
        out = dict(state.extra)
        out["ra"] = torch.remainder(phi + self.gmst, _TWO_PI)
        out["sin_dec"] = torch.clamp(w[..., 2], -1.0, 1.0)
        out["cos_theta_jn"] = state.c
        out["psi"] = torch.remainder(polarisation_angle(m, u, v), np.pi)
        if state.phase is not None:
            out["phase"] = torch.remainder(state.phase, _TWO_PI)
        if state.phi_jl is not None:
            out["phi_jl"] = torch.remainder(state.phi_jl, _TWO_PI)
        return out

    def delay(self, w_frame):
        """Geocentre-to-vertex delay ``t_vertex - geocent_time`` of the
        source direction ``w_frame`` (bilby's ``time_delay_from_geocenter``,
        ``-(n . r) / c``)."""
        # frame -> Earth-fixed (the vertex is Earth-fixed)
        w_e = w_frame @ self._basis.to(w_frame.dtype)
        return -(w_e * self._vertex.to(w_frame.dtype)).sum(-1) / SPEED_OF_LIGHT

    # -- single interferometer --------------------------------------------

    def cross_blind_angle(self, state):
        """``psi_x``: the frame polarisation angle at which the detector
        tensor sees no cross polarisation (defined mod ``pi / 2``).

        With bilby's tensors ``F_+ = -cos 2psi p + sin 2psi x`` and ``F_x =
        sin 2psi p + cos 2psi x``, ``p = D:(uu - vv)``, ``x = D:(uv + vu)``,
        so ``F_x = 0`` at ``2 psi_x = atan2(-x, p)``."""
        if self._tensor_f is None:
            raise ValueError("cross_blind_angle needs the detector_tensor")
        d = self._tensor_f.to(state.w.dtype)
        u, v = state.basis()
        du, dv = u @ d, v @ d
        p = (u * du).sum(-1) - (v * dv).sum(-1)
        x = 2.0 * (u * dv).sum(-1)
        return 0.5 * torch.atan2(-x, p)


def interferometer_geometry(ifo):
    """``(plane_normal, bisector, vertex, tensor)`` of a bilby
    interferometer, Earth-fixed."""
    x = np.asarray(ifo.geometry.x, dtype=float)
    y = np.asarray(ifo.geometry.y, dtype=float)
    n = np.cross(x, y)
    n = n / np.linalg.norm(n)
    b = x + y
    b = b / np.linalg.norm(b)
    tensor = np.asarray(ifo.geometry.detector_tensor, dtype=float)
    return n, b, np.asarray(ifo.geometry.vertex, dtype=float), tensor
