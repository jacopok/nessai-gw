"""A fold group acting on the flow's (prime) coordinates.

:class:`PrimeSpaceFoldAction` decodes the prime coordinates the folds touch
into physical ones (``ra``, ``sin_dec``, ``cos_theta_jn``, ``psi``,
``phase``, ``phi_jl``), applies a :class:`~nessai_gw.folds.FoldGroup`, and
encodes the images.  Every other prime coordinate passes through unchanged:
the chirp distance, the detector-centre time and the intrinsic parameters
are invariant (every fold leaves each detector's strain unchanged; the
time coordinate must be the arrival time at the frame's vertex).  The decode
of the acted coordinates does not read them, so the map is a bijection of
the prime space for any values they take.

The charts (the reparameterisations' prime coordinates):

=================  ==========================================================
sky                ``sky_u``, ``sky_v`` (equal-area, in the frame of
                   ``sky_rotation``)
theta_jn           ``theta_jn_prime``: angle-sine, or about the polarisation
                   ellipse's lock (``"angle"`` / ``"cos"``)
psi                ``psi_x``, ``psi_y`` (an ``angle-pi`` pair) or
                   ``psi_prime``
phase              ``delta_phase = phase + sign(cos theta_jn) psi``
psi and phase      ``arg_alpha``, ``arg_beta``; or the sheet residuals
                   ``psi_res`` [, ``delta_phase_res``]
phi_jl             a pair (``s1_x``, ``s1_y`` or ``phi_jl_x``, ``phi_jl_y``)
                   or ``phi_jl_prime``; the cogwheel's ``phi_jl_angle`` is
                   invariant
=================  ==========================================================

A phase coordinate may carry an offset that depends on parameters the folds
do not touch (the waveform's phase at a reference frequency): every fold
moves the phase by an additive amount, so the offset is carried through.

Only ``theta_jn``'s chart has a Jacobian that is not constant (``log |d cos
theta_jn / d u|``), and the other charts are triangular in it, so the
prime-space map's log-Jacobian is that term at the input minus at the image.
It vanishes for the angle-sine chart without the exchange; then
:meth:`PrimeSpaceFoldAction.preimages_with_domain` gives nessai each
pre-image's domain membership with the pre-images.

Rows whose ``theta_jn`` coordinate decodes outside ``[0, pi]`` (outside the
prior) are left where they are by every element, and are outside the
fundamental domain.
"""

from __future__ import annotations

import numpy as np
import torch

from .._ellipse import shared_deepcopy

_TWO_PI = 2.0 * np.pi
_HALF_PI = 0.5 * np.pi
_EPS = 1e-30

#: ``psi`` is an angle of period ``pi``; nessai's ``angle-pi`` pair and the
#: single coordinate carry ``2 psi``
PSI_SCALE = 2.0
#: ``delta_phase_prime = (delta_phase * scale mod 2 pi) / pi - 1``
DELTA_PHASE_SCALE = 1.0

#: the detector-centre time's prime names (invariant, never decoded)
TIME_NAMES = ("t_det", "t_det_prime", "detector_time")


class PrimeSpaceFoldAction:
    """``group`` on the prime points of a flow with ``prime_names``.

    Parameters
    ----------
    group : nessai_gw.folds.FoldGroup
    prime_names : list of str
        The flow's prime coordinates, in order (:meth:`bind` again after the
        proposal is initialised).
    sky_rotation : array_like, optional
        ``(3, 3)``: the equal-area sky's frame, ``w_frame = R w_equatorial``.
        Default: the group's (:attr:`FoldGroup.sky_frame_rotation`); needed
        for a group without a frame when the sky is decoded (for the ellipse
        or the sheet).
    ellipse : nessai_gw._ellipse.PolarisationEllipse, optional
        For ``theta_jn`` about the ellipse's lock, with ``ellipse_scale`` and
        ``ellipse_coordinate`` (``"angle"`` or ``"cos"``) as the
        reparameterisation was built.
    sheet : nessai_gw._ellipse.SheetPhase, optional
        For the sheet residuals ``psi_res`` [, ``delta_phase_res``].
    """

    def __init__(self, group, prime_names, sky_rotation=None, ellipse=None,
                 ellipse_scale=1.0, ellipse_coordinate="angle", sheet=None):
        self.group = group
        self._ellipse = ellipse
        self._ellipse_scale = float(ellipse_scale)
        if ellipse_coordinate not in ("angle", "cos"):
            raise ValueError(f"ellipse_coordinate {ellipse_coordinate!r}")
        self._ellipse_coordinate = ellipse_coordinate
        self._sheet = sheet
        rotation = (group.sky_frame_rotation if sky_rotation is None
                    else sky_rotation)
        self._sky_R = (None if rotation is None
                       else torch.as_tensor(np.asarray(rotation),
                                            dtype=torch.float64))
        self._fixed_rotation = sky_rotation is not None
        self.bind(prime_names)

    def __deepcopy__(self, memo):
        # one action per proposal: the flow model holds it and the proposal
        # moves its frame and rebinds it (see nessai_gw._ellipse)
        return shared_deepcopy(self, memo)

    # -- what nessai and the proposal read ---------------------------------

    @property
    def group_size(self):
        return self.group.group_size

    @property
    def mode_factor_sizes(self):
        return self.group.mode_factor_sizes

    @property
    def sky_frame_rotation(self):
        return None if self._sky_R is None else self._sky_R.numpy()

    @property
    def sky_frame_merger_gmst(self):
        return self.group.merger_gmst

    def set_gmst(self, gmst):
        """Move the group's frame, and the sky chart's with it, to the
        Earth's orientation ``gmst``."""
        self.group.set_gmst(gmst)
        if not self._fixed_rotation and self.group.sky_frame_rotation is not None:
            self._sky_R = torch.as_tensor(self.group.sky_frame_rotation,
                                          dtype=torch.float64)

    @property
    def unit_jacobian(self):
        """Whether every element has unit Jacobian in the prime space."""
        return self._ellipse is None and "E" not in self.group.names

    # -- binding ------------------------------------------------------------

    def bind(self, prime_names):
        """(Re)bind to the flow's prime coordinates."""
        self._prime_names = list(prime_names)
        names = set(self._prime_names)
        g = self.group

        self._sky = ("sky_u", "sky_v") if {"sky_u", "sky_v"} <= names else None
        self._theta = next((n for n in ("theta_jn_prime", "theta_jn")
                            if n in names), None)
        self._psi_pair = (("psi_x", "psi_y") if {"psi_x", "psi_y"} <= names
                          else None)
        self._psi_single = "psi_prime" in names and self._psi_pair is None
        self._arg_ab = (("arg_alpha", "arg_beta")
                        if {"arg_alpha", "arg_beta"} <= names else None)
        self._sheet_res = None
        if "psi_res" in names:
            self._sheet_res = ("psi_res", "delta_phase_res"
                               if "delta_phase_res" in names else None)
        self._delta = next((n for n in ("delta_phase", "delta_phase_prime")
                            if n in names), None)
        self._phi_jl_pair = next(
            (p for p in (("s1_x", "s1_y"), ("phi_jl_x", "phi_jl_y"))
             if set(p) <= names), None)
        self._phi_jl_single = ("phi_jl_prime" if "phi_jl_prime" in names
                               and self._phi_jl_pair is None else None)

        problems = []
        if g.moves_sky and self._sky is None:
            problems.append("the sky as sky_u, sky_v")
        if self._theta is None:
            problems.append("theta_jn (theta_jn_prime)")
        psi_charts = [self._psi_pair is not None, self._psi_single,
                      self._arg_ab is not None, self._sheet_res is not None]
        if sum(psi_charts) != 1:
            problems.append("exactly one psi chart (psi_x/psi_y, psi_prime, "
                            "arg_alpha/arg_beta or psi_res)")
        phase_chart = (self._delta is not None or self._arg_ab is not None
                       or (self._sheet_res is not None
                           and self._sheet_res[1] is not None))
        if g.phase and not phase_chart:
            problems.append("a phase coordinate (the group acts on the phase)")
        if not g.phase and phase_chart:
            problems.append("no phase coordinate (the group does not act on "
                            "the phase)")
        if self._sheet_res is not None and self._sheet is None:
            problems.append("the sheet for psi_res")
        if (self._sheet_res is not None or self._ellipse is not None) and (
                self._sky is None or self._sky_R is None):
            problems.append("the sky (sky_u, sky_v and its rotation) for the "
                            "sheet or the ellipse")
        if problems:
            raise RuntimeError(
                "PrimeSpaceFoldAction cannot act on the prime coordinates "
                f"{self._prime_names}: it needs {problems}. Use the "
                "physical-space action (PhysicalFoldAction) instead.")

    # -- charts ---------------------------------------------------------------

    def _equatorial(self, u, v):
        R = self._sky_R.to(u.dtype)
        lam = _TWO_PI * u
        z = torch.clamp(1.0 - 2.0 * v, -1.0, 1.0)
        rho = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
        w = torch.stack([rho * torch.cos(lam), rho * torch.sin(lam), z], -1)
        e = w @ R  # R^T w
        norm = torch.sqrt((e * e).sum(-1) + _EPS)
        return (torch.remainder(torch.atan2(e[..., 1], e[..., 0]), _TWO_PI),
                torch.clamp(e[..., 2] / norm, -1.0, 1.0))

    def _sky_chart(self, ra, sin_dec):
        R = self._sky_R.to(ra.dtype)
        cos_dec = torch.sqrt(torch.clamp(1.0 - sin_dec * sin_dec, min=0.0))
        e = torch.stack([cos_dec * torch.cos(ra), cos_dec * torch.sin(ra),
                         sin_dec], -1)
        w = e @ R.T
        lam = torch.remainder(torch.atan2(w[..., 1], w[..., 0]), _TWO_PI)
        return lam / _TWO_PI, 0.5 * (1.0 - torch.clamp(w[..., 2], -1.0, 1.0))

    def _theta_lock(self, ra, sin_dec, like):
        """``(centre, k)``: ``theta_jn = k u + centre`` (``"angle"``, and
        angle-sine) or ``cos theta_jn = k u + centre`` (``"cos"``)."""
        if self._ellipse is None:
            half = torch.full_like(like, _HALF_PI)
            return half, half
        e = self._ellipse
        cos_raw = e.cos_iota_torch(ra, sin_dec)
        width = e.residual_width_torch(torch.abs(torch.clamp(cos_raw, -1.0, 1.0)))
        cos_star = e.lock_centre(cos_raw)
        if self._ellipse_coordinate == "cos":
            return cos_star, self._ellipse_scale * width
        return (torch.arccos(torch.clamp(cos_star, -1.0, 1.0)),
                (_HALF_PI * self._ellipse_scale) * width)

    def _decode_theta(self, u, ra, sin_dec):
        """``(cos theta_jn, valid, log |d cos theta_jn / d u|)``."""
        centre, k = self._theta_lock(ra, sin_dec, u)
        if self._ellipse is not None and self._ellipse_coordinate == "cos":
            c = k * u + centre
            return torch.clamp(c, -1.0, 1.0), torch.abs(c) <= 1.0, torch.log(k)
        theta = k * u + centre
        valid = (theta >= 0.0) & (theta <= np.pi)
        log_j = torch.log(torch.clamp(torch.abs(torch.sin(theta)), min=1e-300))
        return torch.cos(theta), valid, log_j + torch.log(k)

    def _encode_theta(self, c, ra, sin_dec):
        """``(u, log |d cos theta_jn / d u|)``, inverse of
        :meth:`_decode_theta` on valid points."""
        c = torch.clamp(c, -1.0, 1.0)
        centre, k = self._theta_lock(ra, sin_dec, c)
        if self._ellipse is not None and self._ellipse_coordinate == "cos":
            return (c - centre) / k, torch.log(k)
        theta = torch.arccos(c)
        log_j = torch.log(torch.clamp(torch.sin(theta), min=1e-300))
        return (theta - centre) / k, log_j + torch.log(k)

    def _sheet_predict(self, ra, sin_dec):
        s = self._sheet
        if hasattr(s, "sky_state_torch"):
            state = s.sky_state_torch(ra, sin_dec)
            return (*s.predict_torch(ra, sin_dec, state=state), state)
        return (*s.predict_torch(ra, sin_dec), None)

    def _sheet_phase(self, ra, sin_dec, c, psi, phase_s, state):
        """The sheet's ``phase*``: ``phase_s``, or at the orientation."""
        if not getattr(self._sheet, "orientation_dependent", False):
            return phase_s
        if state is None:
            return self._sheet.phase_torch(ra, sin_dec, c, psi)
        return self._sheet.phase_torch(ra, sin_dec, c, psi, state=state)

    @staticmethod
    def _sign(c):
        s = torch.sign(c)
        return torch.where(s == 0, torch.ones_like(s), s)

    # -- decode / encode -----------------------------------------------------

    def _decode(self, x):
        """``(phys, info)``: the physical point and what the encoding and
        the domain need (radii, ``valid``, ``log_j``, ``seams``)."""
        ref = x[self._theta]
        phys, info = {}, {"seams": {}}
        ra = sin_dec = None
        if self._sky is not None and self._sky_R is not None:
            ra, sin_dec = self._equatorial(x[self._sky[0]], x[self._sky[1]])
            phys["ra"], phys["sin_dec"] = ra, sin_dec
        c, valid, log_j = self._decode_theta(ref, ra, sin_dec)
        phys["cos_theta_jn"] = c
        info["valid"], info["log_j"] = valid, log_j

        if self._arg_ab is not None:
            au = torch.remainder((x[self._arg_ab[0]] + 1.0) * np.pi, _TWO_PI)
            av = torch.remainder((x[self._arg_ab[1]] + 1.0) * np.pi, _TWO_PI)
            # (arg_alpha, arg_beta) = (phase - psi, phase + psi) mod 2 pi
            psi = torch.remainder(0.5 * (av - au), np.pi)
            ph0 = torch.remainder(0.5 * (av + au), np.pi)
            e0 = torch.cos(torch.remainder(ph0 - psi, _TWO_PI) - au)
            e1 = torch.cos(torch.remainder(ph0 + np.pi - psi, _TWO_PI) - au)
            phys["psi"] = psi
            phys["phase"] = torch.where(e1 > e0, ph0 + np.pi, ph0)
        elif self._sheet_res is not None:
            psi_s, phase_s, state = self._sheet_predict(ra, sin_dec)
            r_psi = torch.remainder(
                (x[self._sheet_res[0]] + 1.0) * _HALF_PI, np.pi)
            psi = torch.remainder(r_psi + psi_s, np.pi)
            phys["psi"] = psi
            info["seams"]["psi"] = r_psi + self.group.polarisation_offset
            if self._sheet_res[1] is not None:
                r_sum = torch.remainder(
                    (x[self._sheet_res[1]] + 1.0) * np.pi, _TWO_PI)
                phase_s = self._sheet_phase(ra, sin_dec, c, psi, phase_s, state)
                phys["phase"] = r_sum - r_psi + phase_s
                info["seams"]["phase"] = r_sum
        else:
            if self._psi_single:
                psi = torch.remainder(
                    (x["psi_prime"] + 1.0) * np.pi / PSI_SCALE, np.pi)
            else:
                px, py = x[self._psi_pair[0]], x[self._psi_pair[1]]
                info["r_psi"] = torch.hypot(px, py)
                psi = torch.remainder(torch.atan2(py, px), _TWO_PI) / PSI_SCALE
            phys["psi"] = psi
            if self._delta is not None:
                delta = torch.remainder(
                    (x[self._delta] + 1.0) * np.pi / DELTA_PHASE_SCALE, _TWO_PI)
                phys["phase"] = delta - self._sign(c) * psi
                info["seams"]["phase"] = delta

        if self._phi_jl_pair is not None:
            px, py = x[self._phi_jl_pair[0]], x[self._phi_jl_pair[1]]
            info["r_phi_jl"] = torch.hypot(px, py)
            phys["phi_jl"] = torch.atan2(py, px)
        elif self._phi_jl_single is not None:
            phys["phi_jl"] = (x[self._phi_jl_single] + 1.0) * np.pi
        return phys, info

    def _encode(self, x, phys, info):
        """``(prime, log_j, seams)`` of the physical images ``phys``
        (``x`` the inputs, for the coordinates that pass through)."""
        out = dict(x)
        seams = {}
        ra, sin_dec = phys.get("ra"), phys.get("sin_dec")
        if self._sky is not None and ra is not None:
            out[self._sky[0]], out[self._sky[1]] = self._sky_chart(ra, sin_dec)
        c = phys["cos_theta_jn"]
        out[self._theta], log_j = self._encode_theta(c, ra, sin_dec)
        psi = torch.remainder(phys["psi"], np.pi)

        if self._arg_ab is not None:
            phase = phys["phase"]
            out[self._arg_ab[0]] = (torch.remainder(phase - psi, _TWO_PI)
                                    / np.pi - 1.0)
            out[self._arg_ab[1]] = (torch.remainder(phase + psi, _TWO_PI)
                                    / np.pi - 1.0)
        elif self._sheet_res is not None:
            psi_s, phase_s, state = self._sheet_predict(ra, sin_dec)
            r_psi = torch.remainder(psi - psi_s, np.pi)
            out[self._sheet_res[0]] = r_psi / _HALF_PI - 1.0
            seams["psi"] = r_psi + self.group.polarisation_offset
            if self._sheet_res[1] is not None:
                phase_s = self._sheet_phase(ra, sin_dec, c, psi, phase_s, state)
                r_sum = torch.remainder(r_psi + phys["phase"] - phase_s, _TWO_PI)
                out[self._sheet_res[1]] = r_sum / np.pi - 1.0
                seams["phase"] = r_sum
        else:
            if self._psi_single:
                out["psi_prime"] = (torch.remainder(psi * PSI_SCALE, _TWO_PI)
                                    / np.pi - 1.0)
            else:
                a = psi * PSI_SCALE
                r = info["r_psi"]
                out[self._psi_pair[0]] = r * torch.cos(a)
                out[self._psi_pair[1]] = r * torch.sin(a)
            if self._delta is not None:
                delta = torch.remainder(
                    phys["phase"] + self._sign(c) * psi, _TWO_PI)
                out[self._delta] = (torch.remainder(delta * DELTA_PHASE_SCALE,
                                                    _TWO_PI) / np.pi - 1.0)
                seams["phase"] = delta

        if self._phi_jl_pair is not None:
            r = info["r_phi_jl"]
            out[self._phi_jl_pair[0]] = r * torch.cos(phys["phi_jl"])
            out[self._phi_jl_pair[1]] = r * torch.sin(phys["phi_jl"])
        elif self._phi_jl_single is not None:
            out[self._phi_jl_single] = (torch.remainder(phys["phi_jl"], _TWO_PI)
                                        / np.pi - 1.0)
        return out, log_j, seams

    def _promote(self, x):
        """``x`` in float64 and its own dtype: the charts' poles (theta_jn
        and the sky's) amplify float32 round-off in the decode--encode round
        trip to ~1e-2 in log q, so the action works in float64 and rounds its
        images back."""
        dtype = x[self._theta].dtype
        if dtype == torch.float64:
            return x, dtype
        return {n: (t.to(torch.float64) if torch.is_floating_point(t) else t)
                for n, t in x.items()}, dtype

    def _act(self, x, modes, inverse):
        """``(images, logdet, phys_images, seams, valid)``, the images and
        logdet in the dtype of ``x``."""
        x, dtype = self._promote(x)
        phys, info = self._decode(x)
        mapped = self.group(phys, modes, inverse=inverse)
        out, log_j, seams = self._encode(x, mapped, info)
        valid = info["valid"]
        out = {n: torch.where(valid, out[n], x[n]) for n in self._prime_names}
        logdet = torch.where(valid, info["log_j"] - log_j,
                             torch.zeros_like(log_j))
        if dtype != torch.float64:
            out = {n: t.to(dtype) for n, t in out.items()}
            logdet = logdet.to(dtype)
        return out, logdet, mapped, seams, valid

    # -- interface ------------------------------------------------------------

    def __call__(self, point_dict, modes, inverse=False):
        """``(images, logdet)``: the elements ``modes`` (or their inverses)
        applied to the prime points."""
        out, logdet, _, _, _ = self._act(point_dict, modes, inverse)
        return out, logdet

    def _tile(self, point_dict, k):
        b = point_dict[self._theta].shape[0]
        tiled = {n: point_dict[n].repeat(k) for n in self._prime_names}
        modes = torch.arange(k, device=point_dict[self._theta].device)
        return tiled, modes.repeat_interleave(b)

    def preimages(self, point_dict, k):
        """The ``B`` points tiled ``k`` times, row ``j * B + i`` point ``i``
        under the inverse of element ``j``: ``(pre-images, logdet)``."""
        tiled, modes = self._tile(point_dict, k)
        out, logdet, _, _, _ = self._act(tiled, modes, inverse=True)
        return out, logdet

    def _preimages_with_domain(self, point_dict, k):
        tiled, modes = self._tile(point_dict, k)
        out, _, mapped, seams, valid = self._act(tiled, modes, inverse=True)
        mask = self.group.in_fundamental_domain(mapped, seams=seams) & valid
        return out, mask

    @property
    def preimages_with_domain(self):
        """:meth:`preimages` with each pre-image's domain membership, for
        nessai, which takes the pre-images as unit-Jacobian: ``None`` unless
        :attr:`unit_jacobian`."""
        return self._preimages_with_domain if self.unit_jacobian else None

    def split_coordinates(self, point_dict):
        """``(cos theta_jn, z)`` at prime points, ``z = 1 - 2 sky_v`` the
        sky's component along the frame's pole: the coordinates of
        :class:`nessai_gw.clustering.DiagonalSplitClusterWrapper`."""
        x, dtype = self._promote(point_dict)
        u, v = x["sky_u"], x["sky_v"]
        ra = sin_dec = None
        if self._ellipse is not None:
            ra, sin_dec = self._equatorial(u, v)
        c, _, _ = self._decode_theta(x[self._theta], ra, sin_dec)
        return c.to(dtype), torch.clamp(1.0 - 2.0 * v, -1.0, 1.0).to(dtype)

    def sky_cell(self):
        """``(u_scale, v_scale)``: the reciprocal widths of the sky's cell
        in ``(sky_u, sky_v)`` (for the sky probit), ``(1, 1)`` when no fold
        moves the sky."""
        names = set(self.group.names)
        u = 1.0
        if "b1" in names:
            u = 8.0 if "c1" in names else 4.0
        elif "c1" in names:
            u = 2.0
        return u, 2.0 if "b2" in names else 1.0

    def in_fundamental_domain(self, point_dict):
        phys, info = self._decode(self._promote(point_dict)[0])
        return (self.group.in_fundamental_domain(phys, seams=info["seams"])
                & info["valid"])


class PhysicalFoldAction:
    """``group`` on nessai's physical parameters (``ra``, ``dec``,
    ``theta_jn``, ``psi``, ``phase``, ``phi_jl``, ``geocent_time``), for
    nessai's reparameterisation bridge (``group_action_fn`` /
    ``in_fundamental_domain``): it works with any prime coordinates.

    Returns ``(images, logdet)``, ``logdet`` the physical map's (the group
    has unit Jacobian in ``sin_dec`` and ``cos_theta_jn``, not in ``dec``
    and ``theta_jn``)."""

    def __init__(self, group):
        self.group = group

    @property
    def group_size(self):
        return self.group.group_size

    @property
    def mode_factor_sizes(self):
        return self.group.mode_factor_sizes

    def _to_group(self, point):
        p = dict(point)
        log_j = torch.zeros_like(point["psi"])
        if "dec" in p:
            dec = p.pop("dec")
            p["sin_dec"] = torch.sin(dec)
            log_j = log_j + torch.log(torch.clamp(torch.abs(torch.cos(dec)),
                                                  min=1e-300))
        if "theta_jn" in p:
            theta = p.pop("theta_jn")
            p["cos_theta_jn"] = torch.cos(theta)
            log_j = log_j + torch.log(torch.clamp(torch.abs(torch.sin(theta)),
                                                  min=1e-300))
        return p, log_j

    def _from_group(self, p, names):
        out = dict(p)
        log_j = torch.zeros_like(p["psi"])
        if "dec" in names:
            s = torch.clamp(out.pop("sin_dec"), -1.0, 1.0)
            out["dec"] = torch.asin(s)
            log_j = log_j + torch.log(torch.clamp(torch.sqrt(1.0 - s * s),
                                                  min=1e-300))
        if "theta_jn" in names:
            c = torch.clamp(out.pop("cos_theta_jn"), -1.0, 1.0)
            out["theta_jn"] = torch.arccos(c)
            log_j = log_j + torch.log(torch.clamp(torch.sqrt(1.0 - c * c),
                                                  min=1e-300))
        return out, log_j

    def __call__(self, point_dict, modes, inverse=False):
        p, log_in = self._to_group(point_dict)
        mapped = self.group(p, modes, inverse=inverse)
        out, log_out = self._from_group(mapped, point_dict)
        return {n: out[n] for n in point_dict}, log_in - log_out

    def in_fundamental_domain(self, point_dict):
        p, _ = self._to_group(point_dict)
        return self.group.in_fundamental_domain(p)
