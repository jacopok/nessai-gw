"""The folds: the generators of origami's symmetry groups.

Each fold is a map of the frame state (:class:`~.frame.FrameState`) that
leaves the (2, 2)-mode strain of its detectors unchanged in the idealised
model (long-wavelength response, a fixed Earth), together with its inverse.
Every one has unit Jacobian in ``(ra, sin_dec, cos_theta_jn, psi, phase)``.
The derivations are in the paper's appendix (symmetry groups); the names
follow its figure:

=====================  ==========================================  =====
fold                   map (frame angles)                          order
=====================  ==========================================  =====
``a``                  psi + pi/2, phase - pi/2                    4 (2)
``b1``                 lam + pi/2, psi_d + pi/2                    4
``b2``, ``c1``         mirror through a plane, theta_jn flipped     2
``c2``                 psi_d -> 2 psi_x - psi_d, theta_jn flipped   2
``E``                  cos vartheta <-> cos theta_jn, lam - delta,  2
                       phase + delta
=====================  ==========================================  =====

(``a`` has order 2 when the phase is not a coordinate.)  A flip of
``theta_jn`` is ``theta_jn -> pi - theta_jn`` with ``phi_jl -> phi_jl + pi``
(``N -> -N`` in the binary's frame, Roulet et al. 2022, Eq. 27b), which
negates ``h_x`` for every mode of a precessing binary.
"""

from __future__ import annotations

import numpy as np
import torch

_HALF_PI = 0.5 * np.pi


def _flip_inclination(state):
    phi_jl = None if state.phi_jl is None else state.phi_jl + np.pi
    return state.replace(c=-state.c, phi_jl=phi_jl)


class Fold:
    """A generator: :meth:`apply` and :meth:`apply_inverse` act on every row
    of a frame state.  ``moves_sky``: whether it moves the source
    direction (then the arrival time is carried along)."""

    name = None
    order = None
    moves_sky = False

    def apply(self, state, frame):
        raise NotImplementedError

    def apply_inverse(self, state, frame):
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r}, order={self.order})"


class Involution(Fold):
    order = 2

    def apply_inverse(self, state, frame):
        return self.apply(state, frame)


class PolarisationQuarter(Fold):
    """``a``: ``psi -> psi + pi/2``, ``phase -> phase - pi/2``.  Rotating the
    polarisation axes by ``pi/2`` and advancing the (2, 2) mode's phase by
    ``pi`` both flip the sign of the strain.  Exact for every network (for
    the modes with ``m = 2 mod 4``; its square for every even ``m``).
    Without the phase it is ``psi -> psi + pi/2`` alone, of order 2."""

    name = "a"

    def __init__(self, phase=True):
        self.phase = bool(phase)
        self.order = 4 if self.phase else 2

    def _shift(self, state, sign):
        out = state.with_psi_d(state.psi_d + sign * _HALF_PI)
        if self.phase and state.phase is not None:
            out.phase = state.phase - sign * _HALF_PI
        return out

    def apply(self, state, frame):
        return self._shift(state, 1.0)

    def apply_inverse(self, state, frame):
        return self._shift(state, -1.0)


class AzimuthQuarter(Fold):
    """``b1``: a quarter turn of the source about the plane normal with
    ``psi -> psi + pi/2``.  The triangle responds as a helicity-2 detector,
    isotropic in its plane, and an L's pattern functions change sign."""

    name = "b1"
    order = 4
    moves_sky = True
    _R = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                      dtype=torch.float64)

    def apply(self, state, frame):
        r = self._R.to(state.w.dtype)
        # rotating w and m together keeps psi_d; then the quarter turn of psi
        out = state.replace(w=state.w @ r.T, m=state.m @ r.T)
        return out.with_psi_d(out.psi_d + _HALF_PI)

    def apply_inverse(self, state, frame):
        r = self._R.to(state.w.dtype)
        out = state.with_psi_d(state.psi_d - _HALF_PI)
        return out.replace(w=out.w @ r, m=out.m @ r)


class Mirror(Involution):
    """A reflection of the source and its polarisation basis through the
    plane with frame normal ``normal``, with the inclination flipped.  It
    keeps the strain of every detector whose arms lie in the plane or along
    its normal, and the delays between sites joined by a baseline in the
    plane:

    * ``b2`` (``normal = z``): through the detectors' plane, for a
      triangle, an L, or coplanar Ls;
    * ``c1`` (``normal = y``, ``swaps_arms``): through the plane of an L's
      normal and arm bisector (the frame's ``x``).  It swaps the two arms,
      which negates the detector tensor, so ``psi`` also turns by ``pi/2``
      (it is still an involution: the mirror sends ``psi_d -> -psi_d``).
    """

    moves_sky = True

    def __init__(self, name, normal, swaps_arms=False):
        self.name = name
        self.swaps_arms = bool(swaps_arms)
        n = torch.as_tensor(normal, dtype=torch.float64)
        n = n / torch.linalg.norm(n)
        self._M = torch.eye(3, dtype=torch.float64) - 2.0 * torch.outer(n, n)

    def apply(self, state, frame):
        m = self._M.to(state.w.dtype)
        out = _flip_inclination(state.replace(w=state.w @ m, m=state.m @ m))
        if self.swaps_arms:
            out = out.with_psi_d(out.psi_d + _HALF_PI)
        return out


class CrossBlindFlip(Involution):
    """``c2`` (one interferometer): the inclination flipped and ``psi``
    reflected about ``psi_x``, where the detector is blind to the cross
    polarisation.  There it measures ``h_+`` alone, which is even in ``cos
    theta_jn``, and the reflection keeps ``F_+`` and negates ``F_x``."""

    name = "c2"

    def apply(self, state, frame):
        psi_x = frame.cross_blind_angle(state)
        out = state.with_psi_d(2.0 * psi_x - state.psi_d)
        return _flip_inclination(out)


def exchange_shift(s, c, psi_d):
    """``delta(s, c, psi_d) = arg(M3 e^{-2 i psi_d} + M4 e^{2 i psi_d}) / 2``,
    ``M3 = (1 - s)^2 (1 + c)^2``, ``M4 = (1 + s)^2 (1 - c)^2``: the
    sky--inclination exchange's shift, mod ``pi`` (a function of ``psi_d``
    mod ``pi`` alone)."""
    m3 = ((1.0 - s) * (1.0 + c)) ** 2
    m4 = ((1.0 + s) * (1.0 - c)) ** 2
    two = 2.0 * psi_d
    return 0.5 * torch.atan2((m4 - m3) * torch.sin(two),
                             (m3 + m4) * torch.cos(two))


class Exchange(Fold):
    """``E``: the sky--inclination exchange, ``(cos vartheta, cos theta_jn,
    lam, phase) -> (cos theta_jn, cos vartheta, lam - delta, phase + sigma
    delta)`` at fixed ``psi_d``, ``delta`` from :func:`exchange_shift`.
    Exact for the (2, 2) mode of a triangle and of a single L.  It is not in
    the group the other folds generate, but normalises it and squares into
    it (``E^2`` moves ``lam`` by a multiple of ``pi``), so it doubles it.

    ``phase_sign`` (``sigma``) is the sign of the phase shift in bilby's
    phase convention (the tests check it against the strain)."""

    name = "E"
    order = 2
    moves_sky = True

    def __init__(self, phase_sign=1.0):
        self.phase_sign = float(phase_sign)

    def _move(self, state, delta, s_new, c_new, sign):
        out = state.with_sky(state.lam - sign * delta, s_new, state.psi_d)
        out.c = c_new
        if state.phase is not None:
            out.phase = state.phase + sign * self.phase_sign * delta
        return out

    def apply(self, state, frame):
        s, c, psi_d = state.s, torch.clamp(state.c, -1.0, 1.0), state.psi_d
        return self._move(state, exchange_shift(s, c, psi_d), c, s, 1.0)

    def apply_inverse(self, state, frame):
        # the shift of the pre-image (s, c) = (c', s'), at the same psi_d
        s, c, psi_d = state.s, torch.clamp(state.c, -1.0, 1.0), state.psi_d
        return self._move(state, exchange_shift(c, s, psi_d), c, s, -1.0)
