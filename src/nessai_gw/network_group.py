"""Group-mixture proposal for a network of separated detectors.

:mod:`nessai_gw.group_mixture` is built around a single triangular site, whose
32-element group mixes a sky ``Z4 x Z2`` (the triangle's rotation / plane
reflection) with a polarisation/phase ``Z4``.  Only the latter survives for a
general network: the quarter turn

    g : psi -> psi + pi/2,   phase -> phase - pi/2

flips the sign of both antenna patterns ``F_+, F_x ~ (cos 2 psi, sin 2 psi)``
*and* of the ``m = 2`` mode ``~ e^{-2 i phase}``, so it leaves every
detector's (2, 2)-mode response unchanged whatever the detector geometry.
Its square ``g^2 : phase -> phase + pi`` is the familiar ``(2, 2)``
reflection.  Higher modes break it weakly, which the mixture absorbs in its
per-element weights (and importance sampling corrects exactly), just as on the
triangular path.  This module provides that 4-element group
(:class:`PolarisationPhaseGroupAction`, :class:`PrimeSpacePolarisationPhaseAction`)
together with the two frame choices a separated network wants:

* **time at the SNR-weighted barycentre.**  ``t_bar = geocent_time +
  delay(n; r_bar)`` with ``r_bar = sum_i w_i r_i``, ``w_i ~ rho_i**2``.
  ``delay`` is linear in the vertex, so ``t_bar = sum_i w_i t_i`` is the
  inverse-variance average of the per-detector arrival times (timing
  precision scales as ``1 / rho_i`` for detectors of similar bandwidth).  It
  is the ``detector-center-time`` reparameterisation with ``vertex = r_bar``.
* **sky aligned to the baseline** of the two highest-SNR sites.  Their
  arrival-time difference fixes the angle ``alpha`` to the baseline, so the
  posterior is a (piece of a) ring about it: ``cos alpha`` is sharp and all
  remaining structure sits on the azimuth ``beta`` about the baseline.  It is
  :class:`~nessai_gw.reparameterisations.sky.EqualAreaSky` with the baseline
  as the frame's ``z`` axis, ``sky_v = (1 - cos alpha) / 2`` and
  ``sky_u = beta / (2 pi)``.
* **chirp distance** at the loudest detector (Roulet et al. 2022,
  arXiv:2207.03508, Eq. 18; the ``chirp-distance`` reparameterisation):
  ``luminosity_distance / (chirp_mass^{5/6} |R_k0|)``, which divides out the
  antenna-pattern amplitude the reference detector sees and with it the
  ``luminosity_distance`` <-> ``theta_jn`` correlation.  ``|R_k0|`` is
  invariant under ``g`` (``F_+, F_x -> -F_+, -F_x``), so the group action
  passes the coordinate through untouched.  It needs the detector tensors
  (read by :meth:`DetectorNetworkGeometry.from_interferometers`).
* **effective spins** (Roulet et al. Sec. IV; the ``effective-spin``
  reparameterisation): aligned ``chi_1``, ``chi_2`` become
  ``chi_eff_prime`` (a function of ``chi_eff`` at fixed mass ratio) and
  ``chi_diff_prime`` (the prior-weighted ``cumchidiff``), both ``N(0, 1)``
  under the ``AlignedSpin`` prior, so a well-measured ``chi_eff`` is one axis
  instead of a curved ridge.  Spins, aligned or precessing (the
  ``precessing-spin`` reparameterisation), are invariant under ``g``, which
  only moves ``psi`` and ``phase``.

Co-located interferometers (the three of a triangular ET) are merged into one
*site* first, so the baseline always joins two distinct locations.  With a
single site there is no baseline and the sky falls back to the equatorial
equal-area frame; use :mod:`nessai_gw.group_mixture` for a lone triangle.

Measured on the ET 2L (Sardinia + Lusatia) injections ``ET_2L_MisA_v70-v108``
(``xg_inference.nongaussianity.twoL_frames``): relative to the physical frame,
detector time lowers the peak ``KL(p || Gaussian)`` of the constrained prior by
~3.4 nats (median), the baseline sky by another ~1.4, while the ``Angle`` /
``AnglePair`` Cartesian lifts *raise* it by 1-2 nats at low SNR and 8-12 nats
at SNR ~ 700.
"""

from __future__ import annotations

import inspect

import numpy as np
import torch

from . import nessai_logger
from ._geometry import greenwich_mean_sidereal_time
from .group_mixture import (
    _DELTA_PHASE_SCALE,
    _MIN_CANON_STD,
    POLARISATION_PHASE_CIRCLE,
    CircularCanonicalTransform,
    SkyOctantProbit,
    _make_group_proposal_class,
    _prime_parameter_names,
    _select_flow_model_factory,
    curvature_shear_kwargs,
    detector_tensors,
    spin_angle_circles,
    triangular_group_reparameterisations,
)


logger = nessai_logger.getChild(__name__)

_TWO_PI = 2.0 * np.pi

#: Size of the polarisation/phase group.
POLARISATION_PHASE_GROUP_SIZE = 4
#: Size of each of the two-site reflections (``inclination_flip``,
#: ``sky_reflection``) of :class:`PrimeSpacePolarisationPhaseAction`.
REFLECTION_GROUP_SIZE = 2

#: Interferometers closer than this (metres) are one site (ET's triangle arms
#: are ~10 km apart; the closest planned separated sites are ~1000 km).
DEFAULT_SITE_TOLERANCE = 100e3


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
class DetectorNetworkGeometry:
    """Timing barycentre and baseline sky frame of a detector network.

    Parameters
    ----------
    vertices : array_like
        ``(n, 3)`` Earth-fixed detector positions in metres.
    snrs : array_like
        ``(n,)`` per-detector SNRs (optimal or matched-filter; only their
        relative sizes matter).
    reference_time : float
        Geocentric GPS time of the event; its GMST rotates the Earth-fixed
        baseline frame to equatorial coordinates.
    names : list of str, optional
        Detector names, for logging.
    site_tolerance : float, optional
        Detectors within this distance (metres) of a site's loudest member are
        merged into that site (default :data:`DEFAULT_SITE_TOLERANCE`).
    azimuth_offset : float, optional
        Rotation (rad) of the baseline frame about the baseline, i.e. where the
        ``sky_u`` seam sits.  At ``0`` the seam (``beta = 0``) is the horizontal
        direction perpendicular to the baseline at its midpoint, where
        ground-based antenna patterns are weakest; ``beta = pi/2`` is the local
        vertical.
    tensors : array_like, optional
        ``(n, 3, 3)`` Earth-fixed detector tensors, needed for the
        ``chirp-distance`` reparameterisation (see
        :func:`network_group_reparameterisations`).

    Attributes
    ----------
    timing_vertex : numpy.ndarray
        ``sum_i w_i r_i`` with ``w_i = rho_i**2 / sum_j rho_j**2``.
    sites : list of dict
        ``{"vertex", "snr", "members"}`` per site, loudest first; a site's
        SNR is the quadrature sum of its members'.
    baseline : numpy.ndarray or None
        Unit vector from the second- to the loudest site, or ``None`` with a
        single site.
    sky_frame_rotation : numpy.ndarray
        ``(3, 3)`` equatorial -> sky-frame rotation (GMST folded in) for
        :class:`~nessai_gw.reparameterisations.sky.EqualAreaSky`.
    reference_detector : int
        Index of the loudest detector, the chirp distance's reference ``k0``
        (Roulet et al. sort the detectors by SNR).
    tensors : numpy.ndarray or None
        The ``(n, 3, 3)`` detector tensors, if given.
    """

    def __init__(
        self,
        vertices,
        snrs,
        reference_time,
        names=None,
        site_tolerance=DEFAULT_SITE_TOLERANCE,
        azimuth_offset=0.0,
        tensors=None,
    ):
        vertices = np.atleast_2d(np.asarray(vertices, dtype=float))
        snrs = np.atleast_1d(np.asarray(snrs, dtype=float))
        if vertices.shape[1] != 3 or len(vertices) != len(snrs):
            raise ValueError(
                f"need (n, 3) vertices and n SNRs; got {vertices.shape} and "
                f"{snrs.shape}"
            )
        if np.any(snrs < 0) or not np.all(np.isfinite(snrs)):
            raise ValueError(f"SNRs must be finite and non-negative; got {snrs}")
        if tensors is not None:
            tensors = np.asarray(tensors, dtype=float)
            if tensors.shape != (len(snrs), 3, 3):
                raise ValueError(
                    f"need ({len(snrs)}, 3, 3) detector tensors; got "
                    f"{tensors.shape}"
                )
        self.tensors = tensors
        self.reference_detector = int(np.argmax(snrs))
        self.vertices = vertices
        self.snrs = snrs
        self.names = (
            list(names) if names is not None
            else [f"det{i}" for i in range(len(snrs))]
        )
        self.reference_time = float(reference_time)
        self.gmst = greenwich_mean_sidereal_time(self.reference_time)
        self.azimuth_offset = float(azimuth_offset)

        w = snrs**2
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
        self.timing_weights = w
        self.timing_vertex = w @ vertices

        self.sites = self._group_sites(float(site_tolerance))
        if len(self.sites) >= 2:
            b = self.sites[0]["vertex"] - self.sites[1]["vertex"]
            self.baseline = b / np.linalg.norm(b)
        else:
            self.baseline = None
            logger.warning(
                "Single-site network (%s): no baseline, the sky stays in the "
                "equatorial equal-area frame.",
                ", ".join(self.names),
            )
        self.sky_frame_rotation = self._sky_frame_rotation()

    @classmethod
    def from_interferometers(cls, interferometers, reference_time, snrs=None,
                             **kwargs):
        """Build from bilby ``Interferometer`` objects.

        ``snrs`` may be a sequence (in interferometer order), a dict keyed by
        interferometer name, or ``None`` to read each interferometer's
        ``meta_data["optimal_SNR"]`` (set by bilby on injection).  The detector
        tensors are read too (for the chirp distance) unless ``tensors`` is
        passed.
        """
        ifos = list(interferometers)
        names = [ifo.name for ifo in ifos]
        vertices = [
            np.asarray(
                getattr(ifo, "geometry", ifo).vertex, dtype=float
            )
            for ifo in ifos
        ]
        if kwargs.get("tensors") is None:
            try:
                kwargs["tensors"] = detector_tensors(ifos)
            except AttributeError:
                kwargs["tensors"] = None
        if snrs is None:
            try:
                snrs = [float(ifo.meta_data["optimal_SNR"]) for ifo in ifos]
            except (AttributeError, KeyError) as exc:
                raise ValueError(
                    "no `snrs` given and the interferometers carry no "
                    "meta_data['optimal_SNR']; pass the per-detector SNRs."
                ) from exc
        elif isinstance(snrs, dict):
            snrs = [float(snrs[n]) for n in names]
        return cls(vertices, snrs, reference_time, names=names, **kwargs)

    def _group_sites(self, tol):
        sites = []
        for i in np.argsort(-self.snrs, kind="stable"):
            for site in sites:
                if np.linalg.norm(self.vertices[i] - site["anchor"]) < tol:
                    site["members"].append(int(i))
                    break
            else:
                sites.append(
                    {"anchor": self.vertices[i], "members": [int(i)]}
                )
        out = []
        for site in sites:
            m = site["members"]
            w = self.snrs[m] ** 2
            w = w / w.sum() if w.sum() > 0 else np.full(len(m), 1.0 / len(m))
            out.append({
                "vertex": w @ self.vertices[m],
                "snr": float(np.sqrt(np.sum(self.snrs[m] ** 2))),
                "members": [self.names[j] for j in m],
            })
        return sorted(out, key=lambda s: -s["snr"])

    def _sky_frame_rotation(self):
        g = self.gmst
        # equatorial -> Earth-fixed (ra -> ra - gmst)
        rz = np.array(
            [[np.cos(g), np.sin(g), 0.0], [-np.sin(g), np.cos(g), 0.0],
             [0.0, 0.0, 1.0]]
        )
        if self.baseline is None:
            return np.eye(3)
        b = self.baseline
        up = self.sites[0]["vertex"] + self.sites[1]["vertex"]
        up = up - (up @ b) * b
        e2 = up / np.linalg.norm(up)
        e1 = np.cross(e2, b)
        if self.azimuth_offset:
            c, s = np.cos(self.azimuth_offset), np.sin(self.azimuth_offset)
            e1, e2 = c * e1 + s * e2, -s * e1 + c * e2
        return np.stack([e1, e2, b]) @ rz

    def __repr__(self):
        sites = "; ".join(
            f"{'+'.join(s['members'])} (SNR {s['snr']:.1f})" for s in self.sites
        )
        return f"DetectorNetworkGeometry({sites})"


# ---------------------------------------------------------------------------
# group actions
# ---------------------------------------------------------------------------
def _wrap(x, period):
    """``x mod period`` in ``[0, period)``, also when rounding hits ``period``."""
    y = torch.remainder(x, period)
    return torch.where(y >= period, y - period, y)


def _quarter_turns(modes, inverse, like):
    k = torch.as_tensor(modes, device=like.device)
    if inverse:
        k = torch.remainder(-k, POLARISATION_PHASE_GROUP_SIZE)
    return (0.5 * np.pi) * torch.remainder(k, 4).to(like.dtype)


def _sign_cos(cos_theta_jn):
    return torch.where(cos_theta_jn < 0, -1.0, 1.0).to(cos_theta_jn.dtype)


class PolarisationPhaseGroupAction:
    """The polarisation/phase ``Z4`` in physical coordinates.

    Mode ``k`` in ``0..3`` applies ``g^k``: ``psi -> psi + k pi/2 (mod pi)``,
    ``phase -> phase - k pi/2 (mod 2 pi)``; ``cos_theta_jn`` is unchanged and
    only enters the fundamental domain, which is taken on the flow coordinates
    ``psi`` and ``delta_phase = phase + sign(cos theta_jn) psi``::

        (psi - psi_offset) mod pi < pi/2   and
        (delta_phase - delta_offset) mod 2 pi < pi

    ``g`` moves ``psi`` by ``pi/2`` and ``g^2`` moves ``delta_phase`` by
    ``pi`` with ``psi`` fixed, so exactly one of the four images of a point
    satisfies both.  The action is a piecewise translation: unit Jacobian.
    """

    parameters = ("cos_theta_jn", "psi", "phase")
    group_size = POLARISATION_PHASE_GROUP_SIZE
    mode_factor_sizes = (POLARISATION_PHASE_GROUP_SIZE,)

    def __init__(self, psi_offset=0.0, delta_offset=0.0):
        self.psi_offset = float(psi_offset)
        self.delta_offset = float(delta_offset)

    def __call__(self, point_dict, modes, inverse=False):
        psi, phase = point_dict["psi"], point_dict["phase"]
        q = _quarter_turns(modes, inverse, psi)
        out = dict(point_dict)
        out["psi"] = _wrap(psi + q, np.pi)
        out["phase"] = _wrap(phase - q, _TWO_PI)
        return out

    def in_fundamental_domain(self, point_dict):
        psi = point_dict["psi"]
        delta = point_dict["phase"] + _sign_cos(point_dict["cos_theta_jn"]) * psi
        return (_wrap(psi - self.psi_offset, np.pi) < 0.5 * np.pi) & (
            _wrap(delta - self.delta_offset, _TWO_PI) < np.pi
        )


class PrimeSpacePolarisationPhaseAction:
    """:class:`PolarisationPhaseGroupAction` on the nessai-gw prime coordinates.

    Acts on ``psi_prime = (2 psi mod 2 pi) / pi - 1``
    (:class:`~nessai_gw.reparameterisations.phase.SingleAngleReparameterisation`)
    and ``delta_phase = (delta mod 2 pi) / pi - 1``
    (``polarisation-phase``), reading ``sign(cos theta_jn) = -sign(u)`` from the
    fixed-bounds ``angle-sine`` coordinate ``u = theta_jn_prime``.  Every other
    prime coordinate -- sky, barycentre time, distance, masses -- passes
    through untouched, so the map is a piecewise translation of two
    coordinates with unit Jacobian.

    The fundamental domain is ``psi_prime, delta_phase in [-1, 0)`` shifted by
    ``psi_offset`` / ``delta_offset`` (radians of ``psi`` / ``delta_phase``).

    Two optional reflections, for a network of two (nearly aligned) sites,
    each an involution commuting with the quarter turn ``g`` and with each
    other, so the group is ``Z4 x Z2 [x Z2]``, mode ``k + 4 f_I [+ 4 n_I f_S]``
    applying ``g^k I^f_I S^f_S`` (factor sizes ``(4, 2[, 2])``):

    * ``inclination_flip`` ``I``: ``theta_jn_prime -> -theta_jn_prime``,
      ``psi -> -psi``, ``phase -> phase + pi`` (``delta_phase`` unchanged
      off the ``psi = 0`` seam; ``psi_prime -> -psi_prime``).  For one
      detector, or two whose arms are nearly aligned (LIGO Hanford and
      Livingston), flipping the inclination at a fixed sky is a near-exact
      degeneracy of the response (``F_x h_x`` changes sign, ``psi`` absorbs
      it): the face-on / face-off modes.  On psi and phase relative to a
      :class:`~nessai_gw._ellipse.ResponseFit`, the residuals transform as
      the angles.  The precessing-spin coordinates pass through (the
      ``cogwheel`` chart's ``phi_jl`` angle already follows the flip:
      measured on GW150914 / GW190521 live sets, adding ``phi_jl + pi``
      takes a third to half of the images below the likelihood threshold).
      The domain gains ``theta_jn_prime <= 0`` (face-on half, the seam at
      edge-on), which :class:`~nessai_gw.group_mixture.SkyOctantProbit`
      (``theta_half=True``) maps to a normal, so the flow sees no wall.
    * ``sky_reflection`` ``S``: ``sky_u -> -sky_u`` (mod 1), the reflection
      of the baseline-frame sky through the plane that contains the baseline
      and is perpendicular to the sites' mean vertical (cogwheel's
      ``phi_net -> -phi_net``, Roulet et al. 2022, Eq. 27a): overhead <->
      underfoot.  It keeps the angle to the baseline, so both arrival times
      at a fixed barycentre time, and for detectors with arms in the local
      horizontal it flips ``F_x`` alone (exact for one site, approximate
      for two).  The domain gains ``sky_u mod 1 < 1/2``; seams at
      ``beta = 0, pi``, the horizon directions perpendicular to the
      baseline where the antenna patterns are weakest.  Needs a probit
      ``sky_u`` (not a circular one).

    How far the data break either is absorbed by the per-element weights;
    importance sampling corrects the rest.
    """

    def __init__(self, prime_names, psi_offset=0.0, delta_offset=0.0,
                 inclination_flip=False, sky_reflection=False):
        self.psi_offset = float(psi_offset)
        self.delta_offset = float(delta_offset)
        self.inclination_flip = bool(inclination_flip)
        self.sky_reflection = bool(sky_reflection)
        sizes = [POLARISATION_PHASE_GROUP_SIZE]
        if self.inclination_flip:
            sizes.append(REFLECTION_GROUP_SIZE)
        if self.sky_reflection:
            sizes.append(REFLECTION_GROUP_SIZE)
        self.mode_factor_sizes = tuple(sizes)
        self.group_size = int(np.prod(sizes))
        self.bind(prime_names)

    def __setstate__(self, state):
        # pickled before the reflections existed
        state.setdefault("inclination_flip", False)
        state.setdefault("sky_reflection", False)
        self.__dict__.update(state)

    @property
    def sky_u_period(self):
        """Width of the fundamental domain in ``sky_u``."""
        return 0.5 if getattr(self, "sky_reflection", False) else 1.0

    def bind(self, prime_names):
        names = list(prime_names)
        self._prime_names = names
        self._delta = next(
            (c for c in ("delta_phase", "delta_phase_prime") if c in names),
            None,
        )
        missing = [
            n for n, ok in (
                ("psi_prime", "psi_prime" in names),
                ("delta_phase", self._delta is not None),
                ("theta_jn_prime", "theta_jn_prime" in names),
                ("sky_u", "sky_u" in names
                 or not getattr(self, "sky_reflection", False)),
            ) if not ok
        ]
        if missing:
            raise RuntimeError(
                f"prime space is missing {missing}, which the polarisation/"
                "phase group action needs (single-angle psi, "
                "polarisation-phase phase, fixed-bounds angle-sine theta_jn"
                "; the baseline-frame sky_u with sky_reflection); "
                f"got {names}."
            )

    @staticmethod
    def _sign(theta_jn_prime, dtype):
        return torch.where(theta_jn_prime > 0, -1.0, 1.0).to(dtype)

    def _decode(self, point_dict):
        psi = _wrap((point_dict["psi_prime"] + 1.0) * (0.5 * np.pi), np.pi)
        delta = _wrap(
            (point_dict[self._delta] + 1.0) * np.pi / _DELTA_PHASE_SCALE,
            _TWO_PI,
        )
        sign = self._sign(point_dict["theta_jn_prime"], psi.dtype)
        return psi, delta - sign * psi, sign

    def _factors(self, modes):
        """``(k, f_I, f_S)`` of the mode index (``f`` None when off)."""
        k = torch.remainder(modes, POLARISATION_PHASE_GROUP_SIZE)
        rest = torch.div(modes, POLARISATION_PHASE_GROUP_SIZE,
                         rounding_mode="floor")
        f_i = f_s = None
        if getattr(self, "inclination_flip", False):
            f_i = torch.remainder(rest, REFLECTION_GROUP_SIZE) == 1
            rest = torch.div(rest, REFLECTION_GROUP_SIZE, rounding_mode="floor")
        if getattr(self, "sky_reflection", False):
            f_s = torch.remainder(rest, REFLECTION_GROUP_SIZE) == 1
        return k, f_i, f_s

    def __call__(self, point_dict, modes, inverse=False):
        psi, phase, sign = self._decode(point_dict)
        out = dict(point_dict)
        modes = torch.as_tensor(modes, device=psi.device)
        # g, I and S commute and I, S are involutions: the inverse of
        # g^k I^a S^b is g^-k I^a S^b, so the reflections go first either way
        k, f_i, f_s = self._factors(modes)
        if f_i is not None:
            theta = point_dict["theta_jn_prime"]
            out["theta_jn_prime"] = torch.where(f_i, -theta, theta)
            psi = torch.where(f_i, _wrap(-psi, np.pi), psi)
            phase = torch.where(f_i, _wrap(phase + np.pi, _TWO_PI), phase)
            sign = self._sign(out["theta_jn_prime"], psi.dtype)
        if f_s is not None:
            u = point_dict["sky_u"]
            out["sky_u"] = torch.where(f_s, _wrap(-u, 1.0), u)
        q = _quarter_turns(k, inverse, psi)
        psi_t = _wrap(psi + q, np.pi)
        delta_t = _wrap((phase - q + sign * psi_t) * _DELTA_PHASE_SCALE, _TWO_PI)
        out["psi_prime"] = _wrap(2.0 * psi_t, _TWO_PI) / np.pi - 1.0
        out[self._delta] = delta_t / np.pi - 1.0
        return {n: out[n] for n in self._prime_names}

    def in_fundamental_domain(self, point_dict):
        psi, phase, sign = self._decode(point_dict)
        delta = phase + sign * psi
        ok = (_wrap(psi - self.psi_offset, np.pi) < 0.5 * np.pi) & (
            _wrap(delta - self.delta_offset, _TWO_PI) < np.pi
        )
        if getattr(self, "inclination_flip", False):
            ok = ok & (point_dict["theta_jn_prime"] <= 0)
        if getattr(self, "sky_reflection", False):
            ok = ok & (_wrap(point_dict["sky_u"], 1.0) < 0.5)
        return ok


# ---------------------------------------------------------------------------
# reparameterisations + proposal
# ---------------------------------------------------------------------------
def _chirp_distance_kwargs(geometry, chirp_distance):
    """``triangular_group_reparameterisations`` chirp-distance arguments."""
    if not chirp_distance:
        return {"chirp_distance": False}
    if geometry.tensors is None:
        raise ValueError(
            "chirp_distance needs the detector tensors: build the geometry "
            "with DetectorNetworkGeometry.from_interferometers (or pass "
            "`tensors`), or pass chirp_distance=False."
        )
    return {
        "chirp_distance": True,
        "chirp_distance_tensors": geometry.tensors,
        "chirp_distance_k0": geometry.reference_detector,
    }


def network_group_reparameterisations(
    sampling_parameters,
    geometry,
    chirp_distance=True,
    effective_spin=True,
    log_mass_ratio=True,
    precessing_spin=False,
    effective_tidal_deformability=False,
    doppler_vector=None,
    time_reference_frequency=None,
    time_to_merger=None,
    waveform_phase=None,
    observed_phase=None,
    chirp_distance_response="loudest",
    spin_chart="effective",
    fixed_sky=None,
    log_chirp_distance=False,
    chirp_mass_probit=None,
):
    """``reparameterisations`` dict for :func:`make_network_group_flow_proposal`.

    The triangular profile
    (:func:`~nessai_gw.group_mixture.triangular_group_reparameterisations`)
    with the ``detector-center-time`` vertex at the network's SNR-weighted
    barycentre: ``delta_phase`` (``polarisation-phase``) for ``phase``,
    fixed-bounds ``angle-sine`` for ``theta_jn``, ``aligned-spin`` for aligned
    spins, ``logit`` for tides, ``log-mass-ratio`` (``ln q``) for
    ``mass_ratio`` and, by default, the ``chirp-distance`` at the
    loudest detector (``geometry.reference_detector``) for
    ``luminosity_distance`` and the joint ``effective-spin``
    ``(chi_eff_prime, chi_diff_prime)`` for aligned ``chi_1``, ``chi_2``.  ``psi`` and the sky are added by the proposal
    (single-angle ``psi_prime``; baseline-frame
    :class:`~nessai_gw.reparameterisations.sky.EqualAreaSky`).

    Parameters
    ----------
    sampling_parameters : list of str
        Every parameter nessai samples.
    geometry : DetectorNetworkGeometry
        The network; must carry ``tensors`` when ``chirp_distance`` is set.
    chirp_distance : bool, optional
        Reparameterise ``luminosity_distance`` as the Roulet et al. chirp
        distance (needs ``chirp_mass``, ``theta_jn``, ``ra``, ``dec`` and
        ``psi`` to be sampled).  Ignored when ``luminosity_distance`` is not
        sampled.  Must match :func:`make_network_group_flow_proposal`.
        Default ``True``.
    effective_spin : bool, optional
        Carry aligned ``chi_1``, ``chi_2`` as the effective-spin pair (needs
        ``mass_ratio``).  Ignored without both spins.  Must match
        :func:`make_network_group_flow_proposal`.  Default ``True``.
    log_mass_ratio : bool, optional
        Sample ``mass_ratio`` as ``ln q`` (``log-mass-ratio``).  Must match
        :func:`make_network_group_flow_proposal`.  Default ``True``.
    precessing_spin : bool or str, optional
        Carry the six precessing spin parameters as the ``precessing-spin``
        coordinates (needs ``mass_ratio``), in the ``cogwheel`` chart
        (``True``, also needs ``theta_jn``) or the ``cartesian`` one; see
        :func:`~nessai_gw.group_mixture.triangular_group_reparameterisations`.
        Must match :func:`make_network_group_flow_proposal`.  Default
        ``False``.
    effective_tidal_deformability : bool, optional
        Carry ``lambda_1``, ``lambda_2`` as ``(lambda_tilde_prime,
        lambda_diff_prime)`` (needs ``mass_ratio``).  Must match
        :func:`make_network_group_flow_proposal`.  Default ``False``.
    doppler_vector : array_like, optional
        The Earth's barycentric velocity over ``c`` at the coalescence time:
        sample the Doppler-corrected chirp mass (runs with the orbital motion
        only).  Must match :func:`make_network_group_flow_proposal`.  Default
        ``None``.
    time_reference_frequency : float or "adaptive", optional
        Measure the arrival time at the barycentre when the 22 mode passes
        this frequency instead of at merger (``"adaptive"``: the frequency of
        least spread over the training points, chosen before every training);
        see :func:`~nessai_gw.group_mixture.triangular_group_reparameterisations`.
        Default ``None``.
    time_to_merger : str, optional
        The waveform's time to merger, ``"module:function"``, as in
        :func:`~nessai_gw.group_mixture.triangular_group_reparameterisations`.
        Default ``None`` (2PN).
    waveform_phase : str, optional
        The waveform's 22-mode phase, ``"module:function"``, as in
        :func:`~nessai_gw.group_mixture.triangular_group_reparameterisations`.
        Default ``None`` (merger phase).
    observed_phase : :class:`~nessai_gw._ellipse.ObservedPhase` or :class:`~nessai_gw._ellipse.ResponseFit`, optional
        Take the predicted phase out of ``delta_phase`` (its ``term``, fitted
        at every training) and, for a ResponseFit with ``psi_mode = "sky"``,
        the sky's ``psi*(n)`` out of ``psi``.  Both predictions are unchanged
        by the quarter turn, so the group action is the same.  Default None.
    chirp_distance_response : {"loudest", "network"}, optional
        The chirp distance's response, as in
        :func:`~nessai_gw.group_mixture.triangular_group_reparameterisations`
        (``"network"``: over the sites' tensors).  Default ``"loudest"``.
    spin_chart : {"effective", "spin-orbit"}, optional
        The aligned-spin chart, as in
        :func:`~nessai_gw.group_mixture.triangular_group_reparameterisations`.
        Default ``"effective"``.
    fixed_sky : (float, float), optional
        ``(ra, dec)`` of a sky that is not sampled, for the detector-centre
        time's delay, as in
        :func:`~nessai_gw.group_mixture.triangular_group_reparameterisations`.
    log_chirp_distance : bool, optional
        Carry the chirp distance as its logarithm (the prime name stays
        ``chirp_distance``): a broad distance posterior is right-skewed in
        the linear coordinate.  Default ``False``.
    chirp_mass_probit : float, optional
        Carry ``chirp_mass`` as the probit of its prior CDF
        (``chirp-mass-probit``), for a prior ``p(M) ~ M**chirp_mass_probit``
        on its bounds (bilby's ``UniformInComponentsChirpMass``: ``1``), so
        a live set still pressed against a prior edge meets no wall.
        Default ``None`` (the bounded rescaling).
    """
    reps = triangular_group_reparameterisations(
        sampling_parameters,
        geometry.reference_time,
        vertex=geometry.timing_vertex,
        phase_coordinates="polarisation-phase",
        effective_spin=effective_spin,
        log_mass_ratio=log_mass_ratio,
        precessing_spin=precessing_spin,
        effective_tidal_deformability=effective_tidal_deformability,
        doppler_vector=doppler_vector,
        time_reference_frequency=time_reference_frequency,
        time_to_merger=time_to_merger,
        waveform_phase=waveform_phase,
        chirp_distance_response=chirp_distance_response,
        spin_chart=spin_chart,
        fixed_sky=fixed_sky,
        **_chirp_distance_kwargs(
            geometry,
            chirp_distance and "luminosity_distance" in sampling_parameters,
        ),
    )
    if observed_phase is not None and "phase" in reps:
        reps["phase"]["observed"] = observed_phase
        if getattr(observed_phase, "psi_mode", "none") != "none" and "psi" in sampling_parameters:
            # psi relative to the sky's prediction (a ResponseFit): after the
            # phase, which reads psi on its inverse, ahead of the sky
            reps["psi"] = {"reparameterisation": "single-angle", "offset": observed_phase}
    if log_chirp_distance:
        if reps.get("luminosity_distance", {}).get("reparameterisation") != "chirp-distance":
            raise ValueError("log_chirp_distance needs the chirp distance.")
        reps["luminosity_distance"]["log"] = True
    if chirp_mass_probit is not None and "chirp_mass" in sampling_parameters:
        if "chirp_mass" in reps:
            raise ValueError(
                f"chirp_mass already carries {reps['chirp_mass']}; "
                "chirp_mass_probit replaces the default rescaling only.")
        reps["chirp_mass"] = {"reparameterisation": "chirp-mass-probit",
                              "power": float(chirp_mass_probit)}
    return reps


def make_network_group_flow_proposal(
    sampling_parameters,
    geometry,
    gaussianise_sky=True,
    psi_offset=0.0,
    delta_offset=0.0,
    n_clusters_max=1,
    flow_model_factory=None,
    chirp_distance=True,
    effective_spin=True,
    log_mass_ratio=True,
    precessing_spin=False,
    effective_tidal_deformability=False,
    doppler_vector=None,
    circular_psi_phase=False,
    circular_sky_u=False,
    circular_standardisation=False,
    mass_ratio_shear=False,
    time_reference_frequency=None,
    time_to_merger=None,
    waveform_phase=None,
    inclination_flip=False,
    sky_reflection=False,
):
    """``FlowProposal`` subclass for any detector network.

    Pass the returned class as ``flow_proposal_class`` to
    ``bilby.run_sampler(sampler="nessai", ...)`` together with
    ``reparameterisations=network_group_reparameterisations(names, geometry)``.

    The flow sees the barycentre time ``t_det``, the baseline-frame sky
    ``(sky_u, sky_v)``, ``psi_prime``, ``delta_phase`` and (by default)
    ``chirp_distance`` and ``chi_eff_prime`` / ``chi_diff_prime``; the group
    mixture folds the polarisation/phase ``Z4``
    (4 elements) and learns its weights.

    Parameters
    ----------
    sampling_parameters : list of str
        Every parameter nessai samples.  Must contain ``theta_jn``, ``psi`` and
        ``phase``; ``ra`` / ``dec`` / ``geocent_time`` get the baseline sky and
        barycentre time when present.
    geometry : DetectorNetworkGeometry
        The network (timing barycentre, baseline sky frame).
    gaussianise_sky : bool, optional
        Probit the equal-area ``(sky_u, sky_v)`` square to two standard normals
        in front of the base flow (:class:`~nessai_gw.group_mixture.SkyOctantProbit`
        with unit scales), so the base flow sees no hard prior edge.  Default
        ``True``.
    psi_offset, delta_offset : float, optional
        Fixed seams (radians) of the base fundamental domain; see
        :class:`PrimeSpacePolarisationPhaseAction`.
    n_clusters_max, flow_model_factory
        Clustered base flow, as in
        :func:`~nessai_gw.group_mixture.make_triangular_group_flow_proposal`.
    chirp_distance : bool, optional
        Whether ``luminosity_distance`` is carried as the chirp distance; must
        match :func:`network_group_reparameterisations`.  Default ``True``.
    effective_spin : bool, optional
        Whether aligned spins are carried as ``(chi_eff_prime,
        chi_diff_prime)``; must match :func:`network_group_reparameterisations`.
        Default ``True``.
    log_mass_ratio : bool, optional
        Whether ``mass_ratio`` is sampled as ``ln q``; must match
        :func:`network_group_reparameterisations`.  Default ``True``.
    precessing_spin : bool or str, optional
        Whether precessing spins are carried as the ``precessing-spin``
        coordinates; must match :func:`network_group_reparameterisations`.
        The ``cogwheel`` chart's two angles are periodic dimensions of the
        flow, which then needs a circular base flow
        (``flow_config['ftype'] = 'circular'``).  Default ``False``.
    effective_tidal_deformability, doppler_vector : optional
        Must match :func:`network_group_reparameterisations`.
    circular_psi_phase : bool, optional
        Carry ``psi_prime`` and ``delta_phase`` as angles of a circular base
        flow (:class:`~nessai_gw.group_mixture.CircularCanonicalTransform`):
        the quarter turn folds them to a torus, which the base flow models
        without seams.
        Needs a circular flow (``flow_config['ftype'] = 'circular'``) and zero
        ``psi_offset`` / ``delta_offset``.  Default ``False``.
    circular_sky_u : bool, optional
        Also carry the baseline azimuth ``sky_u`` as an angle (the posterior
        ring about the baseline then has no cut); ``sky_v`` alone is
        probit-mapped.
        Needs ``circular_psi_phase``.  Default ``False``.
    circular_standardisation : bool, optional
        Standardise the circular angles as well: each is rotated to its mean
        direction and spread over the circle by a Möbius map fitted to the
        live points (nessai's ``circular_standardisation``), so a tightly
        measured angle (``delta_phase``, ``sky_u`` late in a run) reaches the
        uniform latent as an O(1) shape rather than a spike.  Needs circular
        angles.  Default ``False``.
    mass_ratio_shear : bool, optional
        Shear the other non-circular standardised coordinates by an even
        polynomial in ``mass_ratio_prime`` about the ``q = 1`` edge (see
        :func:`~nessai_gw.group_mixture.curvature_shear_kwargs`).  Default
        ``False``.
    time_reference_frequency : optional
        Must match :func:`network_group_reparameterisations` (the prime names
        do not depend on it; the probe checks the order of the inverse pass
        with it).  Default ``None``.
    inclination_flip, sky_reflection : bool, optional
        Fold the two-site reflections as well (see
        :class:`PrimeSpacePolarisationPhaseAction`): 8 or 16 elements.  Both
        need ``gaussianise_sky``; ``sky_reflection`` needs a probit
        ``sky_u`` (no ``circular_sky_u``).  Default ``False``.
    """
    try:
        from nessai.flowmodel.group_mixture import make_group_mixture_flow
    except ImportError as exc:  # pragma: no cover - depends on nessai version
        raise RuntimeError(
            "make_network_group_flow_proposal requires a version of nessai "
            "that ships nessai.flowmodel.group_mixture."
        ) from exc

    names = list(sampling_parameters)
    missing = sorted({"theta_jn", "psi", "phase"} - set(names))
    if missing:
        raise RuntimeError(
            f"The sampling space is missing {missing}, which the "
            "polarisation/phase group action needs."
        )

    make_flow = _select_flow_model_factory(
        n_clusters_max,
        flow_model_factory,
    )
    prime_names = _prime_parameter_names(
        names, geometry.reference_time, vertex=geometry.timing_vertex,
        psi_single=True, effective_spin=effective_spin,
        precessing_spin=precessing_spin,
        log_mass_ratio=log_mass_ratio,
        effective_tidal_deformability=effective_tidal_deformability,
        doppler_vector=doppler_vector,
        time_reference_frequency=time_reference_frequency,
        time_to_merger=time_to_merger,
        waveform_phase=waveform_phase,
        **_chirp_distance_kwargs(
            geometry, chirp_distance and "luminosity_distance" in names
        ),
    )
    action = PrimeSpacePolarisationPhaseAction(
        prime_names, psi_offset=psi_offset, delta_offset=delta_offset,
        inclination_flip=inclination_flip, sky_reflection=sky_reflection,
    )
    if (inclination_flip or sky_reflection) and not (
            gaussianise_sky and "sky_u" in prime_names):
        raise ValueError(
            "inclination_flip / sky_reflection need gaussianise_sky and the "
            "sky: SkyOctantProbit maps their fold seams to normals.")
    if sky_reflection and circular_sky_u:
        raise ValueError(
            "sky_reflection folds sky_u to a half circle: no circular_sky_u.")
    physical = PolarisationPhaseGroupAction(psi_offset, delta_offset)

    if circular_sky_u and not circular_psi_phase:
        raise ValueError("circular_sky_u needs circular_psi_phase.")
    if circular_sky_u and "sky_u" not in prime_names:
        raise RuntimeError(
            "circular_sky_u needs the sky (ra, dec) in the sampling parameters."
        )
    if circular_psi_phase and (psi_offset or delta_offset):
        raise ValueError(
            "circular_psi_phase needs psi_offset = delta_offset = 0 (the "
            "circular base flow has no seams to move)."
        )

    gm_params = inspect.signature(make_group_mixture_flow).parameters
    gm_kwargs = {"mode_factor_sizes": action.mode_factor_sizes}
    canonical = None
    if gaussianise_sky and "sky_u" in prime_names:
        canonical = SkyOctantProbit(
            prime_names,
            u_scale=None if circular_sky_u else 1.0 / action.sky_u_period,
            v_scale=1.0,
            theta_half=inclination_flip,
        )
    circles = {}
    if circular_psi_phase:
        circles["psi_prime"] = POLARISATION_PHASE_CIRCLE
        circles[action._delta] = POLARISATION_PHASE_CIRCLE
    if circular_sky_u:
        # the whole circle, starting at the fundamental domain's seam
        circles["sky_u"] = (0.0, 1.0, (0.0, 1.0))
    circles |= spin_angle_circles(prime_names)
    if circles:
        if "circular_parameters" not in gm_params:
            raise RuntimeError(
                f"the circular coordinates {list(circles)} require a version "
                "of nessai whose make_group_mixture_flow accepts "
                "`circular_parameters`."
            )
        canonical = CircularCanonicalTransform(
            circles, prime_names, inner=canonical
        )
        gm_kwargs["circular_parameters"] = list(circles)
        if circular_standardisation:
            if "circular_standardisation" not in gm_params:
                raise RuntimeError(
                    "circular_standardisation requires a version of nessai "
                    "whose make_group_mixture_flow accepts it."
                )
            gm_kwargs["circular_standardisation"] = True
    elif circular_standardisation:
        raise ValueError("circular_standardisation needs circular angles.")
    if canonical is not None:
        if "canonical_transform" not in gm_params:
            raise RuntimeError(
                "gaussianise_sky requires a version of nessai whose "
                "make_group_mixture_flow accepts `canonical_transform`."
            )
        gm_kwargs["canonical_transform"] = canonical
    gm_kwargs.update(
        curvature_shear_kwargs(mass_ratio_shear, prime_names, gm_params)
    )
    flow_model_cls = make_flow(
        group_action_fn=physical,  # ignored on the prime-space path
        group_size=action.group_size,
        param_names=prime_names,
        prime_space_action=action,
        prime_space_in_domain=action.in_fundamental_domain,
        min_canon_std=_MIN_CANON_STD,
        **gm_kwargs,
    )
    logger.info("Network group proposal for %r (%d elements, factors %s)",
                geometry, action.group_size, action.mode_factor_sizes)
    return _make_group_proposal_class(
        "NetworkGroupFlowProposal",
        flow_model_cls,
        action,
        sky_rotation=geometry.sky_frame_rotation,
        psi_single=True,
        phase_coordinates="polarisation-phase",
    )


