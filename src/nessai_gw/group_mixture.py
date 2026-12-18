"""Group-mixture flow proposals for a planar detector site: a triangle
(the Einstein Telescope), one L-shaped interferometer (Cosmic Explorer) or
coplanar ones.

nessai's :mod:`nessai.flowmodel.group_mixture` learns a discrete mixture over
a finite symmetry group of the likelihood, so the normalising flow models a
single mode and the mixture the others.  The groups -- the folds of
:mod:`nessai_gw.folds` (the polarisation quarter turn ``a``, the azimuth
quarter turn ``b1``, the plane mirror ``b2``, an L's mirror ``c1`` and
inclination flip ``c2``, the sky--inclination exchange ``E``) -- act on the
physical parameters; :class:`nessai_gw.folds.PrimeSpaceFoldAction` carries
them onto the flow's coordinates.  This module holds the factories
(:func:`make_triangular_group_flow_proposal`,
:func:`make_et_group_flow_proposal`), their reparameterisations
(:func:`triangular_group_reparameterisations`), the canonical transforms of
the folded coordinates (:class:`SkyOctantProbit`,
:class:`CircularCanonicalTransform`) and the ET-EMR geometry
(:data:`ET_EMR_PLANE_NORMAL`, :data:`ET_EMR_VERTEX`).

Polarisation-phase coordinate
-----------------------------
For the dominant (2, 2) mode the extrinsic likelihood constrains only
``phase + sign(cos theta_jn) * psi`` (``phase + psi`` face-on, ``phase - psi``
face-off); the orthogonal combination is nearly flat.  The group wiring
therefore carries ``phase`` as the single bounded coordinate
``delta_phase = phase + sign(cos theta_jn) * psi``
(:class:`~nessai_gw.reparameterisations.phase.PolarisationPhaseReparameterisation`,
``polarisation-phase``), so that ridge is a flow axis and ``psi`` is the broad
orthogonal coordinate.  It is not an ``Angle`` Cartesian pair: with the ridge
well measured, the pair's free ``chi(2)`` radius makes the flow-facing
marginal a leptokurtic scale mixture (a cusp at the origin).  The cut of
``a**2`` (``phase -> phase + pi``) is ``delta_phase in [0, pi)``, on the flow
coordinate rather than on ``phase``: the two differ by
``sign(cos theta_jn) * psi`` with ``psi`` unconstrained, so a cut on ``phase``
would not fold the degeneracy the base flow sees.

Timing coordinate
-----------------
A ground-based site sits at an appreciable offset ``r_det`` (the detector
``vertex``) from the geocenter, so the sky folds are degeneracies of the
arrival time at the detector, ``t_det``, not of the geocentric time
``geocent_time`` that bilby samples.  With ``n`` the unit vector towards the
source,

    t_det = geocent_time + delay(n),   delay(n) = -(n . r_det) / c

(``delay`` is bilby's ``time_delay_from_geocenter``; cf. Eq. 22 of
Santoliquido et al. 2025, arXiv:2504.21087, whose bimodal ``geocent_time``
posterior is this offset seen in the wrong coordinate).  The prime-space
wiring therefore reparameterises ``geocent_time`` to ``t_det``
(:class:`~nessai_gw.reparameterisations.time.DetectorCenterTimeReparameterisation`,
``detector-center-time``; Tissino et al. 2026, arXiv:2606.04918), which every
fold leaves alone; the physical-space action moves ``geocent_time`` by the
change of the delay instead.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from . import nessai_logger
from ._geometry import gmst_hours_before
from .reparameterisations.spin import (
    PRECESSING_SPIN_ANGLES,
    PRECESSING_SPIN_COORDINATES,
    PrecessingSpinReparameterisation,
)
from .reparameterisations.time import TIME_PARAMETERS

logger = nessai_logger.getChild(__name__)

_TWO_PI = 2.0 * np.pi

#: nessai ``Angle`` reparameterisation convention: the Cartesian angle stored by
#: the flow is ``physical_angle * scale``.  ``angle-pi`` (used for ``psi``) has
#: ``scale = 2``.  ``psi`` is the only acted coordinate that can be an
#: ``Angle`` Cartesian pair (without ``psi_single``).
_ANGLE_SCALE = {"psi": 2.0}

#: ``polarisation-phase`` scale (must match the value the ``polarisation-phase``
#: reparameterisation is registered with).  The flow coordinate is
#: ``delta_phase_prime = (((phase + sign(cos theta_jn) * psi) * scale) mod 2*pi)
#: / pi - 1`` in ``[-1, 1)``; ``scale = 1`` -> period ``2*pi`` (bijective).
_DELTA_PHASE_SCALE = 1.0

#: ``geocent_time`` prime coordinate is ``(geocent_time - reference_time) /
#: _GEOCENT_SCALE``.  A fixed scale (rather than data-driven bounds) keeps the
#: group's additive light-travel-delay shift exact under a constant offset.
#: Tuned for an ET-scale site; a very different geometry may want it revisited.
_GEOCENT_SCALE = 5e-3

#: Floor on the canonical std estimated by nessai's
#: ``DiscreteGroupMixtureFlowWrapper`` (only to avoid a std of 0); it should
#: stay far below any real posterior width.
_MIN_CANON_STD = 1e-6


def detector_plane_normal(interferometers) -> np.ndarray:
    """Unit normal to the plane of a triangular interferometer.

    Parameters
    ----------
    interferometers : iterable
        Iterable of bilby / bilby_xG ``Interferometer`` objects (the three
        nested detectors of the triangle), each exposing ``geometry.x`` and
        ``geometry.y`` unit arm vectors in the Earth-fixed frame.

    Returns
    -------
    numpy.ndarray
        The mean arm-plane normal, normalised to unit length.
    """
    normals = []
    for ifo in interferometers:
        x = np.asarray(ifo.geometry.x, dtype=float)
        y = np.asarray(ifo.geometry.y, dtype=float)
        n = np.cross(x, y)
        normals.append(n / np.linalg.norm(n))
    n = np.mean(normals, axis=0)
    return n / np.linalg.norm(n)


def detector_tensors(interferometers) -> np.ndarray:
    """Earth-fixed detector tensors, shape ``(n_det, 3, 3)``.

    Parameters
    ----------
    interferometers : iterable
        Iterable of bilby / bilby_xG ``Interferometer`` objects, each exposing
        ``detector_tensor`` (or ``geometry.detector_tensor``).

    Returns
    -------
    numpy.ndarray
        The stacked tensors, in interferometer order.  Used by the
        ``chirp-distance`` reparameterisation
        (:class:`~nessai_gw.reparameterisations.ChirpDistanceReparameterisation`).
    """
    return np.array([
        np.asarray(
            getattr(ifo, "detector_tensor", None)
            if getattr(ifo, "detector_tensor", None) is not None
            else ifo.geometry.detector_tensor,
            dtype=float,
        )
        for ifo in interferometers
    ])


def detector_vertex(interferometers) -> np.ndarray:
    """Mean geocentric vertex position (metres) of a triangular interferometer.

    Parameters
    ----------
    interferometers : iterable
        Iterable of bilby / bilby_xG ``Interferometer`` objects, each exposing
        ``geometry.vertex`` (its Earth-fixed position in metres).

    Returns
    -------
    numpy.ndarray
        The mean of the three vertex positions.
    """
    vertices = [
        np.asarray(ifo.geometry.vertex, dtype=float) for ifo in interferometers
    ]
    return np.mean(vertices, axis=0)


def detector_vertex_from_geodetic(
    latitude: float, longitude: float, height: float = 0.0
) -> np.ndarray:
    """Earth-fixed position (metres) from WGS84 geodetic coordinates.

    Parameters
    ----------
    latitude, longitude : float
        Geodetic latitude and longitude in radians.
    height : float, optional
        Height above the WGS84 ellipsoid in metres (default 0).
    """
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    sin_lat = np.sin(latitude)
    n = a / np.sqrt(1.0 - e2 * sin_lat**2)
    return np.array(
        [
            (n + height) * np.cos(latitude) * np.cos(longitude),
            (n + height) * np.cos(latitude) * np.sin(longitude),
            (n * (1.0 - e2) + height) * sin_lat,
        ]
    )


def _detector_frame_basis(
    plane_normal: np.ndarray, azimuth_offset: float = 0.0
) -> np.ndarray:
    """Orthonormal Earth-fixed basis ``[e1, e2, e3]`` with ``e3`` the normal.

    ``e1`` is the (Earth-fixed) z-axis projected into the plane, then rotated
    about ``e3`` by ``azimuth_offset``.  The physical group action is
    equivariant under this in-plane rotation (it only shifts ``lambda`` and
    ``psi`` by a constant), but the *fundamental domain* -- detector-frame
    azimuth in ``[0, pi/2)`` -- is not: ``azimuth_offset`` moves the Z4 seams
    by a fixed amount.
    """
    e3 = np.asarray(plane_normal, dtype=float)
    e3 = e3 / np.linalg.norm(e3)
    e1 = np.array([0.0, 0.0, 1.0]) - e3[2] * e3
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    if azimuth_offset:
        c, s = np.cos(azimuth_offset), np.sin(azimuth_offset)
        e1, e2 = c * e1 + s * e2, -s * e1 + c * e2
    return np.stack([e1, e2, e3])


_LOG_2PI = float(np.log(2.0 * np.pi))
_HALF_LOG_2PI = 0.5 * _LOG_2PI


def _log_std_normal_pdf(x):
    return -0.5 * x * x - _HALF_LOG_2PI


_SKY_PROBIT_EPS = 1e-7


class SkyOctantProbit:
    """Probit of the folded equal-area sky sub-square (2-coordinate sky path).

    ``canonical_transform`` companion to
    :class:`nessai_gw.reparameterisations.sky.EqualAreaSky`.  After the
    triangular-detector group has folded the equal-area sky coordinates to the
    fundamental sub-square ``sky_u in [0, 1/4), sky_v in [0, 1/2)`` (the ``Z4``
    in-plane rotation acts by ``u -> u + k/4 mod 1`` and the ``Z2`` reflection
    by ``v -> 1 - v``), this maps that sub-square back to two independent
    standard normals::

        a = Phi^-1(4 * sky_u)          sky_u in [0, 1/4)  ->  N(0, 1)
        b = Phi^-1(2 * sky_v)          sky_v in [0, 1/2)  ->  N(0, 1)

    Under the uniform-on-sphere prior ``4 sky_u`` and ``2 sky_v`` are exactly
    ``U(0, 1)`` so ``a`` and ``b`` are exactly ``N(0, 1)`` and the base flow
    sees no octant edge.  There is no radial coordinate: the base-flow sky
    block is 2-D.

    Jacobian (sky block only)::

        log|d(a, b)/d(sky_u, sky_v)| = log 8 - log phi(a) - log phi(b)

    ``u_scale`` / ``v_scale`` (default ``4`` / ``2``, the triangular fold) are
    the reciprocal widths of the sub-square; a sky that no group folds (e.g.
    the baseline-aligned sky of :mod:`nessai_gw.network_group`) uses ``1`` /
    ``1``, the probit of the whole unit square.  ``u_scale=None`` leaves
    ``sky_u`` alone (it is then an angle of a
    :class:`CircularCanonicalTransform`) and probits ``sky_v`` only.

    ``theta_half=True`` (for a group that folds ``cos theta_jn >= 0``) also
    maps the canonical ``theta_jn_prime in [-1, 0]`` to
    ``Phi^-1(1 + theta_jn_prime)``, so the base flow sees no wall at edge-on
    either.
    """

    def __init__(self, param_names=None, u_scale=4.0, v_scale=2.0,
                 theta_half=False):
        self._iu = self._iv = self._ith = None
        self.theta_half = bool(theta_half)
        self.u_scale = None if u_scale is None else float(u_scale)
        self.v_scale = float(v_scale)
        self._log_scale = float(
            np.log((1.0 if self.u_scale is None else self.u_scale)
                   * self.v_scale)
        )
        if param_names is not None:
            self.bind(param_names)

    def bind(self, param_names):
        names = list(param_names)
        if "sky_u" not in names or "sky_v" not in names:
            raise RuntimeError(
                "SkyOctantProbit needs sky_u / sky_v in the prime parameters; "
                f"got {names}."
            )
        self._iu = names.index("sky_u")
        self._iv = names.index("sky_v")
        if self.theta_half:
            if "theta_jn_prime" not in names:
                raise RuntimeError(
                    "SkyOctantProbit(theta_half=True) needs theta_jn_prime "
                    f"in the prime parameters; got {names}.")
            self._ith = names.index("theta_jn_prime")

    def forward(self, canon):
        """``canon -> (t, log|det dt/dcanon|)`` (sky block probit-mapped)."""
        t, log_j = self._forward_sky(canon)
        if self._ith is None:
            return t, log_j
        c = torch.clamp(1.0 + canon[:, self._ith], _SKY_PROBIT_EPS,
                        1.0 - _SKY_PROBIT_EPS)
        t[:, self._ith] = torch.special.ndtri(c)
        return t, log_j - _log_std_normal_pdf(t[:, self._ith])

    def inverse(self, t):
        """``t -> (canon, log|det dcanon/dt|)``."""
        canon, log_j = self._inverse_sky(t)
        if self._ith is None:
            return canon, log_j
        b = t[:, self._ith]
        canon[:, self._ith] = torch.special.ndtr(b) - 1.0
        return canon, log_j + _log_std_normal_pdf(b)

    def _forward_sky(self, canon):
        iu, iv = self._iu, self._iv
        if self.u_scale is None:
            v = torch.clamp(
                self.v_scale * canon[:, iv], _SKY_PROBIT_EPS,
                1.0 - _SKY_PROBIT_EPS,
            )
            b = torch.special.ndtri(v)
            t = canon.clone()
            t[:, iv] = b
            return t, self._log_scale - _log_std_normal_pdf(b)
        u = torch.clamp(
            self.u_scale * canon[:, iu], _SKY_PROBIT_EPS, 1.0 - _SKY_PROBIT_EPS
        )
        v = torch.clamp(
            self.v_scale * canon[:, iv], _SKY_PROBIT_EPS, 1.0 - _SKY_PROBIT_EPS
        )
        a = torch.special.ndtri(u)
        b = torch.special.ndtri(v)
        t = canon.clone()
        t[:, iu] = a
        t[:, iv] = b
        log_j = (
            self._log_scale
            - _log_std_normal_pdf(a)
            - _log_std_normal_pdf(b)
        )
        return t, log_j

    def _inverse_sky(self, t):
        iu, iv = self._iu, self._iv
        if self.u_scale is None:
            b = t[:, iv]
            canon = t.clone()
            canon[:, iv] = torch.special.ndtr(b) / self.v_scale
            return canon, -self._log_scale + _log_std_normal_pdf(b)
        a, b = t[:, iu], t[:, iv]
        canon = t.clone()
        canon[:, iu] = torch.special.ndtr(a) / self.u_scale
        canon[:, iv] = torch.special.ndtr(b) / self.v_scale
        log_j = (
            -self._log_scale
            + _log_std_normal_pdf(a)
            + _log_std_normal_pdf(b)
        )
        return canon, log_j


def _wrap_angle(t):
    """Wrap to ``[-pi, pi)``, also when rounding hits ``pi``."""
    y = torch.remainder(t + np.pi, _TWO_PI)
    return torch.where(y >= _TWO_PI, y - _TWO_PI, y) - np.pi


class CircularCanonicalTransform:
    """Periodic canonical coordinates as angles for a circular base flow.

    ``canonical_transform`` for
    :class:`nessai.flowmodel.group_mixture.DiscreteGroupMixtureFlowWrapper`,
    to be used with its ``circular_parameters`` and a circular base flow
    (:class:`nessai.flows.circular.CircularNeuralSplineFlow`).  Each
    coordinate ``c`` in ``circles`` maps to the angle

        t = 2 pi (c - start) / length - pi   (mod 2 pi, in [-pi, pi))

    so that ``[start, start + length)`` -- in the network and triangular
    groups the fundamental-domain interval of ``psi_prime`` or
    ``delta_phase``, whose ends the polarisation/phase quarter turn glues --
    goes once round the circle, and the base flow sees no seam.  The inverse
    returns the representative in ``[start, start + length)`` wrapped into
    the coordinate's range.  Any other coordinate goes through ``inner`` (e.g.
    :class:`SkyOctantProbit` for the sky), which must leave the circular ones
    untouched.

    Parameters
    ----------
    circles : dict
        ``{name: (start, length, (low, high))}`` in prime units: the interval
        that wraps once round the circle and the coordinate's full range.
    param_names : list of str, optional
        The prime-parameter names (re-bind with :meth:`bind`).
    inner : canonical transform, optional
        Applied to the remaining coordinates.
    """

    def __init__(self, circles, param_names=None, inner=None):
        self.circles = {
            str(n): (float(a), float(b), (float(r[0]), float(r[1])))
            for n, (a, b, r) in circles.items()
        }
        self.inner = inner
        self._idx = None
        self._log_scale = float(
            sum(np.log(_TWO_PI / b) for _, b, _ in self.circles.values())
        )
        if param_names is not None:
            self.bind(param_names)

    @property
    def circular_parameters(self):
        """Names of the coordinates mapped to angles."""
        return list(self.circles)

    def bind(self, param_names):
        names = list(param_names)
        missing = [n for n in self.circles if n not in names]
        if missing:
            raise RuntimeError(
                f"CircularCanonicalTransform needs {missing} in the prime "
                f"parameters; got {names}."
            )
        self._idx = {n: names.index(n) for n in self.circles}
        if self.inner is not None and hasattr(self.inner, "bind"):
            self.inner.bind(names)

    def forward(self, canon):
        """``canon -> (t, log|det dt/dcanon|)``."""
        if self.inner is None:
            t, log_j = canon.clone(), canon.new_zeros(canon.shape[0])
        else:
            t, log_j = self.inner.forward(canon)
            t = t.clone()
        for name, (start, length, _) in self.circles.items():
            i = self._idx[name]
            t[:, i] = _wrap_angle(
                _TWO_PI * (canon[:, i] - start) / length - np.pi
            )
        return t, log_j + self._log_scale

    def inverse(self, t):
        """``t -> (canon, log|det dcanon/dt|)``."""
        if self.inner is None:
            canon, log_j = t.clone(), t.new_zeros(t.shape[0])
        else:
            canon, log_j = self.inner.inverse(t)
            canon = canon.clone()
        for name, (start, length, (low, high)) in self.circles.items():
            i = self._idx[name]
            c = start + (_wrap_angle(t[:, i]) + np.pi) * (length / _TWO_PI)
            c = low + torch.remainder(c - low, high - low)
            canon[:, i] = torch.where(c >= high, c - (high - low), c)
        return canon, log_j - self._log_scale


#: ``circles`` entry of the ``psi_prime`` / ``delta_phase`` coordinates in a
#: fundamental domain folded by the polarisation/phase quarter turn (and the
#: (2, 2) reflection) with zero offsets: ``[-1, 0)`` of the range ``[-1, 1)``.
POLARISATION_PHASE_CIRCLE = (-1.0, 1.0, (-1.0, 1.0))

#: ``circles`` entry of the ``arg_amp_k`` coordinates (``network-amplitudes``):
#: their whole range.
AMPLITUDE_ARGUMENT_CIRCLE = (-np.pi, _TWO_PI, (-np.pi, np.pi))

#: ``circles`` entry of the cogwheel precessing-spin angles: their whole range.
PRECESSING_SPIN_ANGLE_CIRCLE = AMPLITUDE_ARGUMENT_CIRCLE


#: Parameters the ``chirp-distance`` coordinate is a function of, besides
#: ``luminosity_distance`` itself.
CHIRP_DISTANCE_REQUIRES = ("chirp_mass", "theta_jn", "ra", "dec", "psi")


#: The LVK precessing spin parameters, in the order
#: :class:`~nessai_gw.reparameterisations.PrecessingSpinReparameterisation`
#: takes them.
PRECESSING_SPIN_PARAMETERS = ("a_1", "tilt_1", "a_2", "tilt_2", "phi_12", "phi_jl")


def precessing_spin_coordinates(precessing_spin):
    """The ``precessing-spin`` chart a ``precessing_spin`` option asks for:
    ``None`` (off), ``"cogwheel"`` (``True``) or ``"cartesian"``."""
    if precessing_spin is None or precessing_spin is False:
        return None
    if precessing_spin is True:
        return "cogwheel"
    if precessing_spin not in PRECESSING_SPIN_COORDINATES:
        raise ValueError(
            f"precessing_spin must be a bool or one of "
            f"{PRECESSING_SPIN_COORDINATES}, not {precessing_spin!r}"
        )
    return precessing_spin


def spin_angle_circles(prime_names):
    """``circles`` (:class:`CircularCanonicalTransform`) of the cogwheel
    precessing-spin angles among ``prime_names``: their whole range, the
    group actions leave them alone."""
    return {name: PRECESSING_SPIN_ANGLE_CIRCLE
            for name in PRECESSING_SPIN_ANGLES if name in prime_names}


def _time_parameter(sampling_parameters):
    """The coalescence-time parameter sampled: ``geocent_time_offset`` if
    present, else ``geocent_time`` (see :data:`TIME_PARAMETERS`)."""
    names = set(sampling_parameters)
    return next((name for name in reversed(TIME_PARAMETERS) if name in names),
                "geocent_time")


def _spin_names(sampling_parameters):
    """The spins the waveform's time and phase are fitted on: the aligned
    ``chi_1``, ``chi_2``, or the precessing ``(a_1, tilt_1, a_2, tilt_2)``,
    whose components along L are the coprecessing frame's aligned spins
    (:func:`~nessai_gw.reparameterisations.mass.aligned_spins`); None
    without spins."""
    names = set(sampling_parameters)
    if {"chi_1", "chi_2"} <= names:
        return ["chi_1", "chi_2"]
    if {"a_1", "tilt_1", "a_2", "tilt_2"} <= names:
        return ["a_1", "tilt_1", "a_2", "tilt_2"]
    return None


#: ``phase_coordinates`` choices of the triangle group proposal.
PHASE_COORDINATES = ("polarisation-phase", "arg-alpha-beta", "sheet-residual")
#: The choices that replace both ``psi`` and ``phase`` by a pair.
_JOINT_PHASE_COORDINATES = ("arg-alpha-beta", "sheet-residual")


def triangular_group_reparameterisations(
    sampling_parameters,
    reference_time,
    vertex=None,
    phase_coordinates="polarisation-phase",
    polarisation_ellipse=None,
    polarisation_ellipse_scale=1.0,
    polarisation_ellipse_coordinate="angle",
    polarisation_ellipse_adaptive_width=False,
    chirp_distance=False,
    chirp_distance_tensors=None,
    chirp_distance_k0=None,
    chirp_distance_fiducial=None,
    effective_spin=False,
    log_mass_ratio=True,
    precessing_spin=False,
    effective_tidal_deformability=False,
    doppler_vector=None,
    time_reference_frequency=None,
    time_frequency_range=(8.0, 300.0),
    time_to_merger=None,
    time_pn_reference_frequency=None,
    waveform_phase=None,
    sheet_phase=None,
    chirp_distance_response="loudest",
    spin_chart="effective",
    fixed_sky=None,
):
    """Reparameterisation overrides that keep the acted parameters isometric.

    The triangular-detector group action has unit Jacobian in
    ``(ra, sin_dec, cos_theta_jn, psi, phase, geocent_time)``.  Each of those
    maps to the nessai-gw prime coordinates by an isometry *provided* the right
    reparameterisation is used:

    * ``chi_1`` / ``chi_2`` -> ``aligned-spin`` (nessai-gw CDF -> inverse-normal
      map; standard-normal prime prior, removes the log cusp at ``chi = 0``).
    * ``lambda_1`` / ``lambda_2`` -> ``logit`` with ``update_bounds=False``
      (fixed hard bounds, prime coordinate on the whole real line).
    * ``theta_jn`` -> ``angle-sine`` with ``update_bounds=False``.  The fixed,
      symmetric bounds keep the group's ``theta_jn -> pi - theta_jn`` reflection
      an exact sign flip of the prime coordinate; ``update_bounds=True`` would
      let the empirical bounds drift off ``pi/2`` and break that.
    * ``geocent_time`` -> ``detector-center-time``: the flow coordinate is the
      (affine-rescaled) arrival time at the detector centre,
      ``t_det = geocent_time + delay(ra, dec)``, which is **invariant** under the
      group -- so :class:`nessai_gw.folds.PrimeSpaceFoldAction` carries it through
      untouched and time is not acted on at all (Tissino et al. 2026,
      arXiv:2606.04918).  Constant ``reference_time`` shift and fixed
      :data:`_GEOCENT_SCALE` keep the GPS epoch off the flow.
    * ``phase`` -> ``polarisation-phase``: a **single** ``[-1, 1)`` coordinate
      ``delta_phase = phase + sign(cos theta_jn) * psi``, making the
      likelihood-constrained polarisation/phase combination a flow axis
      instead of a thin diagonal ridge (see the module docstring).  ``psi``
      (``angle-pi``) and ``theta_jn`` (``angle-sine``) are prerequisites of
      this coordinate.
    * ``luminosity_distance`` -> ``chirp-distance`` (only if ``chirp_distance``
      is set): the Roulet et al. 2022 (arXiv:2207.03508, Eqs. 9, 18) coordinate
      ``chirp_distance = luminosity_distance / (chirp_mass^{5/6} |R_k0|)``,
      which strips out the dominant-mode antenna-pattern amplitude at a fixed
      reference detector ``k0``, removing the ``luminosity_distance`` <->
      ``theta_jn`` degeneracy that otherwise dominates a single triangular
      detector's posterior.  ``chirp_mass`` (``mass``), ``theta_jn`` and
      ``ra``/``dec``/``psi`` are prerequisites, so this is ranked ahead of
      everything else in the returned dict.  ``|R_k0|`` is invariant under
      the group (see :mod:`nessai_gw._effective_distance`), so the prime-space
      action passes ``chirp_distance`` through untouched.  With no
      ``luminosity_distance`` in ``sampling_parameters`` (e.g. a
      distance-marginalised run) the switch does nothing.
    * ``chi_1``, ``chi_2`` -> ``effective-spin`` (only if ``effective_spin`` is
      set; replaces the per-spin ``aligned-spin`` below): the Roulet et al.
      effective-spin coordinates for the ``AlignedSpin`` prior,
      ``chi_eff_prime`` (a monotonic function of ``chi_eff`` at fixed ``q``)
      and ``chi_diff_prime`` (the prior-weighted ``cumchidiff``), both
      ``N(0, 1)`` under the prior; see
      :class:`~nessai_gw.reparameterisations.EffectiveSpinReparameterisation`.
      ``mass_ratio`` is a prerequisite, so this is ranked ahead as well.
    * ``a_1``, ``tilt_1``, ``a_2``, ``tilt_2``, ``phi_12``, ``phi_jl`` ->
      ``precessing-spin`` (only if ``precessing_spin`` is set and all six are
      sampled): the effective spins of the components along ``L`` and, in
      the ``cogwheel`` chart (the default), a standard normal per in-plane
      spin magnitude and the two azimuths as angles, ``phi_jl_angle``
      (``phi_jl`` shifted by ``pi`` where ``theta_jn > pi / 2``) and
      ``phi_12_angle``, which the proposals make periodic dimensions of the
      flow; see
      :class:`~nessai_gw.reparameterisations.PrecessingSpinReparameterisation`.
      ``mass_ratio`` and ``theta_jn`` are prerequisites.  The plane
      reflection of the group sends ``theta_jn -> pi - theta_jn`` and
      ``phi_jl -> phi_jl + pi``, which leaves ``phi_jl_angle`` unchanged.  In
      the ``cartesian`` chart the in-plane spins are a 2D standard normal
      each, ``(s1_x, s1_y)`` about ``phi_jl`` and ``(s2_x, s2_y)`` about
      ``phi_12``, and the reflection sends ``(s1_x, s1_y) -> -(s1_x,
      s1_y)``, which :class:`nessai_gw.folds.PrimeSpaceFoldAction` applies.
    * ``mass_ratio`` -> ``log-mass-ratio`` (unless ``log_mass_ratio`` is
      unset): ``ln q`` rescaled to its bounds, as Roulet et al. sample it, with
      the ``mass_ratio`` edge detection / boundary inversion (the ``q = 1``
      edge) done in log space.
    * ``lambda_1``, ``lambda_2`` -> ``effective-tidal-deformability`` (only if
      ``effective_tidal_deformability`` is set; replaces the per-star ``logit`` above):
      ``lambda_tilde_prime`` (a monotonic function of the binary
      deformability at fixed ``q``) and ``lambda_diff_prime`` (the position
      along the line of constant binary deformability), both ``N(0, 1)``
      under uniform priors; see
      :class:`~nessai_gw.reparameterisations.EffectiveTidalDeformabilityReparameterisation`.
      ``mass_ratio`` is a prerequisite.
    * ``chirp_mass`` -> ``doppler-chirp-mass`` (only if ``doppler_vector`` is
      given): the chirp mass in a frame comoving with the Earth,
      ``chirp_mass * (1 - n . v / c)``, rescaled to its bounds, for runs whose
      detector response follows the Earth's orbit (the sampled masses are then
      barycentric, and their posterior a thin ridge along the sky); see
      :class:`~nessai_gw.reparameterisations.DopplerChirpMassReparameterisation`.
      ``ra`` / ``dec`` are prerequisites.

    Every other parameter is left to
    :meth:`nessai_gw.proposals.GWReparamMixin.add_default_reparameterisations`
    (``sky-ra-dec`` for ``ra``/``dec``, ``angle-pi`` for ``psi``,
    ``distance`` / ``mass`` for the intrinsic parameters, ...).

    This is independent of the group size: with a 16-element action
    (``phase_reflection=True``) the mixture folds ``phase <-> phase + pi``, so
    ``polarisation-phase`` stays at its default (bijective) period ``2*pi``.

    Parameters
    ----------
    sampling_parameters : iterable of str
        Every parameter nessai samples.
    reference_time : float
        Geocentric GPS time; subtracted from ``t_det`` in prime space and its
        GMST rotates the ``detector-center-time`` delay into the Earth frame.
    vertex : array_like, optional
        Earth-fixed detector position (metres) for the ``detector-center-time``
        reparameterisation.  Defaults to :data:`ET_EMR_VERTEX`; pass the value
        from :func:`detector_vertex` for a different geometry.
    phase_coordinates : {"polarisation-phase", "arg-alpha-beta", "sheet-residual"}, optional
        ``"polarisation-phase"`` (default): the single ``delta_phase`` coordinate
        described above, ``psi`` carried separately (``angle-pi`` /
        ``SingleAngle``).  ``"arg-alpha-beta"``: replace **both** ``psi`` and
        ``phase`` with the two circular-polarisation phases ``arg_alpha =
        (phase - psi)`` and ``arg_beta = (phase + psi)``
        (:class:`~nessai_gw.reparameterisations.phase.ArgAlphaBetaReparameterisation`),
        which put the likelihood ridge on a flow axis.  ``"sheet-residual"``:
        replace both with ``psi`` and ``phase`` minus the values the sky
        position predicts on the edge-on sheet
        (:class:`~nessai_gw.reparameterisations.phase.SheetResidualReparameterisation`,
        needs ``sheet_phase``).  Must match the ``phase_coordinates`` passed
        to :func:`make_triangular_group_flow_proposal`.
    chirp_distance : bool, optional
        Reparameterise ``luminosity_distance`` as the Roulet et al. chirp
        distance instead of the default ``distance`` reparameterisation.
        Default ``False``.
    chirp_distance_tensors : array_like, optional
        ``(n_det, 3, 3)`` Earth-fixed detector tensors the reference detector
        is chosen from and ``R_k0`` is evaluated on (:func:`detector_tensors`).
        Defaults to :data:`ET_EMR_DETECTOR_TENSORS`, like ``vertex``.  Must be
        the real tensors, not the idealised triangle's (see
        :mod:`nessai_gw._effective_distance`).
    chirp_distance_k0 : int, optional
        The reference detector index (into ``chirp_distance_tensors``)
        directly.  One of ``chirp_distance_k0`` / ``chirp_distance_fiducial``
        must be given when ``chirp_distance`` is set; ``k0`` wins if both are.
    chirp_distance_fiducial : mapping, optional
        ``ra``, ``dec``, ``psi``, ``theta_jn`` of a reference signal (typically
        the injection or the maximum-likelihood point), used to pick
        ``k0 = argmax_k |R_k|`` once at construction.
    effective_spin : bool or "tabulated", optional
        Reparameterise the aligned spins ``chi_1``, ``chi_2`` jointly as
        ``(chi_eff_prime, chi_diff_prime)`` (``effective-spin``) instead of
        one ``aligned-spin`` coordinate each.  Needs ``mass_ratio`` to be
        sampled; does nothing without both spins.  ``"tabulated"`` uses the
        tabulated transform (exactly invertible, approximately normal prior,
        cheaper inverse).  Default ``False``.
    log_mass_ratio : bool, optional
        Sample ``mass_ratio`` as ``ln q`` (``log-mass-ratio``) rather than
        ``q`` (``mass_ratio``).  The prime name stays ``mass_ratio_prime``.
        Default ``True``.
    precessing_spin : bool or str, optional
        Reparameterise the six precessing spin parameters jointly
        (``precessing-spin``, above): ``True`` or ``"cogwheel"`` for the
        cogwheel chart, ``"cartesian"`` for the Cartesian in-plane spins
        (the older chart).  Needs ``mass_ratio`` to be
        sampled; does nothing unless all six are.  Default ``False``.
    effective_tidal_deformability : bool, optional
        Reparameterise ``lambda_1``, ``lambda_2`` jointly as
        ``(lambda_tilde_prime, lambda_diff_prime)`` (``effective-tidal-deformability``)
        instead of one ``logit`` coordinate each.  Needs ``mass_ratio``; does
        nothing without both deformabilities.  Default ``False``.
    doppler_vector : array_like, optional
        The Earth's barycentric velocity over ``c`` (3 components, in the axes
        of ``ra`` / ``dec``) at the coalescence time.  When given, sample the
        Doppler-corrected chirp mass (``doppler-chirp-mass``).  Only for runs
        whose detector response includes the orbital motion.  Default
        ``None``.
    time_reference_frequency : float or "adaptive", optional
        Measure the ``t_det`` coordinate at the moment the 22 mode passes this
        frequency (Hz) instead of at merger, which takes out its degeneracy
        with the masses and spins (Tissino et al. 2026, Eq. 18); ``"adaptive"``
        picks the frequency of least spread over the training points before
        every training.  The 2PN time to merger uses the chirp mass in the
        Earth's frame when ``doppler_vector`` is given, so ``t_det`` stays
        invariant under the group.  Needs ``chirp_mass`` and ``mass_ratio``
        (and reads ``chi_1`` / ``chi_2`` if sampled).  Default ``None`` (merger).
    time_frequency_range : tuple of float, optional
        Search range (Hz) for ``time_reference_frequency="adaptive"``, and
        for the reference frequency of the phase with ``waveform_phase``.
    chirp_distance_response : {"loudest", "network"}, optional
        With ``chirp_distance``: divide by the reference detector's ``|R_k0|``
        (``"loudest"``, the default) or by the network's
        ``sqrt(mean_k |R_k|^2)`` over ``chirp_distance_tensors``
        (``"network"``; see
        :class:`~nessai_gw.reparameterisations.ChirpDistanceReparameterisation`).
    spin_chart : {"effective", "spin-orbit"}, optional
        The aligned-spin pair of ``effective-spin`` and ``precessing-spin``:
        ``chi_eff``'s probit (``"effective"``, the default) or the 1.5PN
        spin-orbit phase coefficient's (``"spin-orbit"``; tabulated spins
        only, see
        :class:`~nessai_gw.reparameterisations.EffectiveSpinReparameterisation`).
    time_to_merger : str, optional
        ``"module:function"`` giving the waveform's time from each frequency to
        the merger (see
        :class:`~nessai_gw.reparameterisations.DetectorCenterTimeReparameterisation`):
        the time is then 2PN plus a correction fitted to the waveform at every
        training, tides included.  Needs ``time_reference_frequency``.
        Default ``None`` (2PN).
    time_pn_reference_frequency : float, optional
        The frequency (Hz) at which the sampled time is already the
        waveform's own arrival time (mlgw_bns' ``time_reference_frequency``):
        the 2PN time is counted from it, so the coordinate is exact there
        (``pn_reference_frequency`` of
        :class:`~nessai_gw.reparameterisations.DetectorCenterTimeReparameterisation`).
        Needs ``time_reference_frequency``.  Default ``None``.
    waveform_phase : str, optional
        ``"module:function"`` giving the phase of the waveform's 22 mode (see
        :class:`~nessai_gw.reparameterisations.PolarisationPhaseReparameterisation`):
        ``delta_phase`` is then measured at a reference frequency chosen and
        fitted at every training, which unwinds its helix around the
        intrinsic parameters.  Needs ``phase_coordinates="polarisation-phase"``,
        ``chirp_mass`` and ``mass_ratio``.  Default ``None`` (merger phase).
    sheet_phase : :class:`~nessai_gw._ellipse.SheetPhase`, optional
        The prediction for ``phase_coordinates="sheet-residual"``; the same
        instance must go to :func:`make_triangular_group_flow_proposal`.
    fixed_sky : (float, float), optional
        ``(ra, dec)`` of a sky that is not sampled (``ra`` and ``dec`` not in
        ``sampling_parameters``): the detector-centre time's delay at it.
        Needed for the time then; default None.

    Returns
    -------
    dict
        A ``reparameterisations`` mapping for ``bilby.run_sampler`` / nessai.
    """
    if chirp_distance_response not in ("loudest", "network"):
        raise ValueError(
            "chirp_distance_response must be 'loudest' or 'network', not "
            f"{chirp_distance_response!r}"
        )
    if spin_chart not in ("effective", "spin-orbit"):
        raise ValueError(
            f"spin_chart must be 'effective' or 'spin-orbit', not {spin_chart!r}"
        )
    if vertex is None:
        vertex = ET_EMR_VERTEX
    chirp_distance = bool(chirp_distance) and (
        "luminosity_distance" in sampling_parameters
    )
    if chirp_distance:
        if chirp_distance_k0 is None and chirp_distance_fiducial is None:
            raise ValueError(
                "chirp_distance requires either chirp_distance_k0 or "
                "chirp_distance_fiducial."
            )
        missing = sorted(set(CHIRP_DISTANCE_REQUIRES) - set(sampling_parameters))
        if missing:
            raise ValueError(
                f"chirp_distance needs {missing} in the sampling parameters "
                "(the chirp distance is d_L / (chirp_mass^{5/6} |R_k0|)); "
                "pass chirp_distance=False."
            )
    tabulated_spin = effective_spin == "tabulated"
    effective_spin = bool(effective_spin) and {"chi_1", "chi_2"} <= set(
        sampling_parameters
    )
    if effective_spin and "mass_ratio" not in sampling_parameters:
        raise ValueError(
            "effective_spin needs 'mass_ratio' in the sampling parameters "
            "(chi_eff = (chi_1 + q chi_2) / (1 + q)); pass "
            "effective_spin=False."
        )
    spin_coordinates = precessing_spin_coordinates(precessing_spin)
    precessing_spin = spin_coordinates is not None and set(
        PRECESSING_SPIN_PARAMETERS
    ) <= set(sampling_parameters)
    if precessing_spin and "mass_ratio" not in sampling_parameters:
        raise ValueError(
            "precessing_spin needs 'mass_ratio' in the sampling parameters; "
            "pass precessing_spin=False."
        )
    if (precessing_spin and spin_coordinates == "cogwheel"
            and "theta_jn" not in sampling_parameters):
        raise ValueError(
            "the cogwheel precessing-spin chart needs 'theta_jn' in the "
            "sampling parameters; pass precessing_spin='cartesian'."
        )
    effective_tidal_deformability = bool(effective_tidal_deformability) and {
        "lambda_1", "lambda_2"
    } <= set(sampling_parameters)
    if effective_tidal_deformability and "mass_ratio" not in sampling_parameters:
        raise ValueError(
            "effective_tidal_deformability needs 'mass_ratio' in the sampling "
            "parameters (lambda_tilde depends on q); pass "
            "effective_tidal_deformability=False."
        )
    doppler_chirp_mass = doppler_vector is not None and (
        "chirp_mass" in sampling_parameters
    )
    if doppler_chirp_mass and not {"ra", "dec"} <= set(sampling_parameters):
        raise ValueError(
            "doppler_vector needs 'ra' and 'dec' in the sampling parameters "
            "(the Doppler factor depends on the sky position)."
        )
    if phase_coordinates not in PHASE_COORDINATES:
        raise ValueError(
            f"phase_coordinates must be one of {PHASE_COORDINATES}; "
            f"got {phase_coordinates!r}"
        )
    if (phase_coordinates == "sheet-residual") != (sheet_phase is not None):
        raise ValueError(
            "phase_coordinates='sheet-residual' goes with sheet_phase, and "
            "sheet_phase only with it"
        )

    # Order of the entries: ``CombinedReparameterisation.check_order`` walks
    # the reparameterisations in reverse for the inverse pass, so each must
    # sort ahead of everything it reads on its inverse.  The sorter only
    # orders by forward-input arity (ties keep insertion order) and ignores
    # inverse inputs, so the entries are emitted in rank order here (lower
    # first; unranked names get 2).  Entries added later by
    # ``add_default_reparameterisations`` (``psi``, the sky, the masses)
    # come after all of these.  ``polarisation-phase`` reads ``psi`` and
    # ``theta_jn``; ``detector-center-time`` and ``polarisation-ellipse`` read
    # ``ra`` / ``dec``, and ``polarisation-ellipse`` supplies the ``theta_jn``
    # that ``polarisation-phase`` needs, so it sits between the two.
    # The coalescence time: bilby's GPS time or its offset from an origin.
    time_name = _time_parameter(sampling_parameters)
    if fixed_sky is not None and {"ra", "dec"} & set(sampling_parameters):
        raise ValueError("fixed_sky with 'ra' and 'dec' sampled")
    _rank = {"phase": 0, time_name: 0}
    if polarisation_ellipse is not None:
        _rank[time_name] = 1
        _rank["theta_jn"] = 1
    if chirp_distance:
        # Depends on chirp_mass, theta_jn, ra, dec and psi on its inverse --
        # all either default-added (after every explicit entry here) or, for
        # theta_jn, itself explicit at rank <= 1 above -- so rank it ahead of
        # everything, including phase/geocent_time (no dependency either way).
        _rank["luminosity_distance"] = -1
    if effective_spin:
        # Reads mass_ratio (default-added, hence after every explicit entry)
        # on its inverse.
        _rank["chi_1"] = -1
    if precessing_spin:
        # likewise; the cogwheel chart also reads theta_jn (rank >= 1)
        _rank["a_1"] = -1
    if effective_tidal_deformability:
        # Reads mass_ratio on its inverse, as the effective spin.
        _rank["lambda_1"] = -1
    # ``doppler-chirp-mass`` reads ra / dec (default-added sky) on its
    # inverse, and ``chirp-distance`` (rank -1) reads chirp_mass: the default
    # rank puts it between the two.
    if time_reference_frequency is not None:
        missing = {"chirp_mass", "mass_ratio"} - set(sampling_parameters)
        if missing or time_name not in sampling_parameters:
            raise ValueError(
                "time_reference_frequency needs the time (one of "
                f"{TIME_PARAMETERS}), 'chirp_mass' and 'mass_ratio' in the "
                f"sampling parameters; missing "
                f"{sorted(missing | ({time_name} - set(sampling_parameters)))}"
            )
        # The time at a frequency reads the chirp mass, mass ratio, spins and
        # (with time_to_merger) tides on its inverse (effective-spin and
        # effective-tidal-deformability are rank -1): rank it ahead of them.
        _rank[time_name] = -2
    elif time_to_merger is not None:
        raise ValueError("time_to_merger needs time_reference_frequency")
    if time_pn_reference_frequency is not None and time_reference_frequency is None:
        raise ValueError("time_pn_reference_frequency needs time_reference_frequency")
    if waveform_phase is not None:
        missing = {"chirp_mass", "mass_ratio", "phase"} - set(sampling_parameters)
        if missing or phase_coordinates == "arg-alpha-beta":
            raise ValueError(
                "waveform_phase needs phase_coordinates='polarisation-phase' "
                "or 'sheet-residual' and 'phase', 'chirp_mass' and "
                "'mass_ratio' in the sampling parameters; missing "
                f"{sorted(missing)}"
            )
        # The phase at a frequency reads the chirp mass, mass ratio, spins
        # and tides on its inverse, as the time at a frequency does.
        _rank["phase"] = -2
    ordered_names = sorted(
        sampling_parameters, key=lambda n: _rank.get(n, 2)
    )
    reps = {}
    for name in ordered_names:
        if name == "luminosity_distance" and chirp_distance:
            reps[name] = {
                "reparameterisation": "chirp-distance",
                "tensors": (
                    ET_EMR_DETECTOR_TENSORS if chirp_distance_tensors is None
                    else np.asarray(chirp_distance_tensors, dtype=float)
                ),
                "reference_time": float(reference_time),
                "k0": chirp_distance_k0,
                "fiducial": chirp_distance_fiducial,
            }
            if chirp_distance_response != "loudest":
                reps[name]["response"] = chirp_distance_response
        elif name == "chi_1" and effective_spin:
            reps[name] = {
                "reparameterisation": "effective-spin",
                "parameters": ["chi_1", "chi_2"],
            }
            if tabulated_spin:
                reps[name]["tabulated"] = True
        elif name == "chi_2" and effective_spin:
            continue  # covered by the joint ``effective-spin`` entry
        elif name == "a_1" and precessing_spin:
            reps[name] = {
                "reparameterisation": "precessing-spin",
                "parameters": list(PRECESSING_SPIN_PARAMETERS),
                "coordinates": spin_coordinates,
            }
        elif name in PRECESSING_SPIN_PARAMETERS and precessing_spin:
            continue  # covered by the joint ``precessing-spin`` entry
        elif name in ("chi_1", "chi_2"):
            reps[name] = {"reparameterisation": "aligned-spin"}
        elif name == "mass_ratio" and log_mass_ratio:
            reps[name] = {"reparameterisation": "log-mass-ratio"}
        elif name == "lambda_1" and effective_tidal_deformability:
            reps[name] = {
                "reparameterisation": "effective-tidal-deformability",
                "parameters": ["lambda_1", "lambda_2"],
            }
        elif name == "lambda_2" and effective_tidal_deformability:
            continue  # covered by the joint ``effective-tidal-deformability`` entry
        elif name == "chirp_mass" and doppler_chirp_mass:
            reps[name] = {
                "reparameterisation": "doppler-chirp-mass",
                "doppler_vector": [
                    float(v) for v in np.asarray(doppler_vector, dtype=float)
                ],
            }
        elif name in ("lambda_1", "lambda_2"):
            reps[name] = {
                "reparameterisation": "logit",
                "update_bounds": False,
            }
        elif name == "theta_jn":
            if polarisation_ellipse is not None:
                # The sky position *forces* the inclination (the continuous
                # frozen-limit degeneracy); sample the residual about it.  Still
                # odd under the plane reflection and invariant under the quarter
                # turn, so the group action on the coordinate is unchanged.
                # ``ra`` / ``dec`` (sky-ra-dec) are prerequisites.
                reps[name] = {
                    "reparameterisation": "polarisation-ellipse",
                    "ellipse": polarisation_ellipse,
                    "coordinate": polarisation_ellipse_coordinate,
                    "scale": float(polarisation_ellipse_scale),
                    "adaptive_width": bool(
                        polarisation_ellipse_adaptive_width
                    ),
                }
            else:
                reps[name] = {
                    "reparameterisation": "angle-sine",
                    "update_bounds": False,
                }
        elif name in TIME_PARAMETERS:
            # t_det = geocent_time + delay(ra, dec): the invariant
            # detector-centre arrival time.  ``ra`` / ``dec`` (sky-ra-dec) are
            # prerequisites.
            reps[name] = {
                "reparameterisation": "detector-center-time",
                "vertex": [float(v) for v in np.asarray(vertex)],
                "reference_time": float(reference_time),
                "scale": _GEOCENT_SCALE,
            }
            if fixed_sky is not None:
                reps[name]["fixed_sky"] = [float(v) for v in fixed_sky]
            if time_reference_frequency is not None:
                reps[name]["reference_frequency"] = (
                    "adaptive" if time_reference_frequency == "adaptive"
                    else float(time_reference_frequency)
                )
                reps[name]["frequency_range"] = [
                    float(f) for f in time_frequency_range
                ]
                reps[name]["spins"] = _spin_names(sampling_parameters)
                if doppler_chirp_mass:
                    reps[name]["doppler_vector"] = [
                        float(v) for v in np.asarray(doppler_vector, dtype=float)
                    ]
                if time_pn_reference_frequency is not None:
                    reps[name]["pn_reference_frequency"] = float(
                        time_pn_reference_frequency
                    )
                if time_to_merger is not None:
                    reps[name]["time_to_merger"] = time_to_merger
                    reps[name]["tides"] = (
                        ["lambda_1", "lambda_2"]
                        if {"lambda_1", "lambda_2"} <= set(sampling_parameters)
                        else None
                    )
        elif name == "phase":
            if phase_coordinates in _JOINT_PHASE_COORDINATES:
                # Added after the loop, keyed by the reparameterisation name
                # (not "phase") with an explicit ``parameters`` list, which
                # nessai threads through verbatim (keyed by "phase", some
                # nessai versions would append "phase" a second time).
                continue
            # delta_phase = phase + sign(cos theta_jn) * psi
            # (polarisation-phase): makes the likelihood-constrained
            # polarisation/phase combination a flow axis.  ``psi`` (angle-pi)
            # and ``theta_jn`` (angle-sine) are prerequisites.
            reps[name] = {"reparameterisation": "polarisation-phase"}
            if waveform_phase is not None:
                reps[name]["waveform_phase"] = waveform_phase
                reps[name]["frequency_range"] = [
                    float(f) for f in time_frequency_range
                ]
                reps[name]["spins"] = _spin_names(sampling_parameters)
                reps[name]["tides"] = (
                    ["lambda_1", "lambda_2"]
                    if {"lambda_1", "lambda_2"} <= set(sampling_parameters)
                    else None
                )
                if doppler_chirp_mass:
                    reps[name]["doppler_vector"] = [
                        float(v)
                        for v in np.asarray(doppler_vector, dtype=float)
                    ]

    if phase_coordinates == "arg-alpha-beta" and "phase" in sampling_parameters:
        reps["arg-alpha-beta"] = {"parameters": ["psi", "phase"]}
    if phase_coordinates == "sheet-residual" and "phase" in sampling_parameters:
        # reads ra / dec (default-added, so behind every explicit entry) and,
        # with waveform_phase, the intrinsic parameters on its inverse:
        # ahead of them (check_order inverts in reverse)
        entry = {"parameters": ["psi", "phase"], "sheet": sheet_phase}
        if waveform_phase is not None:
            entry |= dict(
                waveform_phase=waveform_phase,
                frequency_range=[float(f) for f in time_frequency_range],
                spins=_spin_names(sampling_parameters),
                tides=(["lambda_1", "lambda_2"]
                       if {"lambda_1", "lambda_2"} <= set(sampling_parameters)
                       else None),
            )
            if doppler_chirp_mass:
                entry["doppler_vector"] = [
                    float(v) for v in np.asarray(doppler_vector, dtype=float)
                ]
        # chirp-distance reads psi on its inverse, so it goes ahead
        head = {k: v for k, v in reps.items()
                if v.get("reparameterisation") == "chirp-distance"}
        reps = {**head, "sheet-residual": entry,
                **{k: v for k, v in reps.items() if k not in head}}
    elif phase_coordinates == "sheet-residual":
        # the phase marginalised: psi alone, relative to the sky's psi*
        if waveform_phase is not None:
            raise ValueError("waveform_phase needs the phase sampled")
        head = {k: v for k, v in reps.items()
                if v.get("reparameterisation") == "chirp-distance"}
        reps = {**head, "sheet-residual": {"parameters": ["psi"], "sheet": sheet_phase},
                **{k: v for k, v in reps.items() if k not in head}}
    return _with_spin_chart(reps, spin_chart)


def _with_spin_chart(reps, spin_chart):
    """``reps`` with ``spin_chart`` on its ``effective-spin`` and
    ``precessing-spin`` entries (left out for the default, ``"effective"``,
    so default specs carry no ``spin_chart`` key)."""
    if spin_chart != "effective":
        for spec in reps.values():
            if spec.get("reparameterisation") in ("effective-spin", "precessing-spin"):
                spec["spin_chart"] = spin_chart
    return reps


#: Dummy prior bounds for the throwaway reparameterisation build in
#: :func:`_prime_parameter_names`.  Values are irrelevant; each just has to be a
#: finite range valid for that parameter's reparameterisation.
_DUMMY_PRIOR_BOUNDS = {
    "ra": (0.0, _TWO_PI),
    "dec": (-np.pi / 2, np.pi / 2),
    "theta_jn": (0.0, np.pi),
    "iota": (0.0, np.pi),
    "tilt_1": (0.0, np.pi),
    "tilt_2": (0.0, np.pi),
    "psi": (0.0, np.pi),
    # ``phase`` bounds also serve the derived ``delta_phase`` coordinate
    # (``polarisation-phase``), which needs no entry of its own.
    "phase": (0.0, _TWO_PI),
    "phi_12": (0.0, _TWO_PI),
    "phi_jl": (0.0, _TWO_PI),
    "a_1": (0.0, 0.99),
    "a_2": (0.0, 0.99),
    "chi_1": (-0.99, 0.99),
    "chi_2": (-0.99, 0.99),
    "luminosity_distance": (10.0, 5000.0),
    "chirp_mass": (1.0, 2.0),
    "mass_ratio": (0.125, 1.0),
    "mass_1": (1.0, 3.0),
    "mass_2": (1.0, 3.0),
    "lambda_1": (0.0, 2500.0),
    "lambda_2": (0.0, 2500.0),
}


def _prime_parameter_names(
    sampling_parameters, reference_time, vertex=None,
    psi_single=False, phase_coordinates="polarisation-phase",
    polarisation_ellipse=None, polarisation_ellipse_scale=1.0,
    polarisation_ellipse_coordinate="angle",
    polarisation_ellipse_adaptive_width=False,
    chirp_distance=False,
    chirp_distance_tensors=None,
    chirp_distance_k0=None,
    chirp_distance_fiducial=None,
    effective_spin=False,
    log_mass_ratio=True,
    precessing_spin=False,
    effective_tidal_deformability=False,
    doppler_vector=None,
    time_reference_frequency=None,
    time_to_merger=None,
    waveform_phase=None,
    sheet_phase=None,
):
    """Prime-parameter names *and order* nessai produces for this wiring.

    Computed by configuring a throwaway
    :class:`nessai_gw.proposals.GWFlowProposal` with the same
    reparameterisation dict / fallback the real proposal uses and reading back
    ``prime_parameters``.  The order matters: the group-mixture wrapper builds
    its base-flow ``point_dict`` from ``param_names`` before
    :meth:`TriangularGroupFlowProposal.initialise` re-binds to the live
    ``prime_parameters``.

    Falls back to a name-order heuristic (right count, order not guaranteed) if
    the throwaway build fails.
    """
    names = list(sampling_parameters)

    try:
        from nessai.model import Model

        from .proposals import GWFlowProposal

        bounds = {
            name: np.asarray(
                _DUMMY_PRIOR_BOUNDS.get(name, (0.0, 1.0)), dtype=float
            )
            for name in names
        }

        class _StubModel(Model):
            def __init__(self):
                self.names = list(names)
                self.bounds = bounds

            def log_prior(self, x):
                return np.zeros(len(np.atleast_1d(x)))

            def log_likelihood(self, x):
                return np.zeros(len(np.atleast_1d(x)))

        probe = GWFlowProposal(
            _StubModel(),
            poolsize=100,
            reparameterisations=triangular_group_reparameterisations(
                names, reference_time, vertex=vertex,
                phase_coordinates=phase_coordinates,
                polarisation_ellipse=polarisation_ellipse,
                polarisation_ellipse_scale=polarisation_ellipse_scale,
                polarisation_ellipse_coordinate=polarisation_ellipse_coordinate,
                polarisation_ellipse_adaptive_width=polarisation_ellipse_adaptive_width,
                chirp_distance=chirp_distance,
                chirp_distance_tensors=chirp_distance_tensors,
                # Only the prime *name* is read back, so any reference
                # detector will do when the caller has not picked one.
                chirp_distance_k0=(
                    0 if chirp_distance_k0 is None
                    and chirp_distance_fiducial is None
                    else chirp_distance_k0
                ),
                chirp_distance_fiducial=chirp_distance_fiducial,
                effective_spin=effective_spin,
                log_mass_ratio=log_mass_ratio,
                precessing_spin=precessing_spin,
                effective_tidal_deformability=effective_tidal_deformability,
                doppler_vector=doppler_vector,
                time_reference_frequency=time_reference_frequency,
                time_to_merger=time_to_merger,
                waveform_phase=waveform_phase,
                sheet_phase=sheet_phase,
                # a sky that is not sampled: only the names are read back,
                # so any (ra, dec) will do
                fixed_sky=(
                    None if {"ra", "dec"} & set(names) else (0.0, 0.0)
                ),
            ),
            fallback_reparameterisation="zscore",
        )
        probe.set_rescaling()
        prime = list(probe.prime_parameters)
        if prime:
            # The probe builds the 3-coordinate ``sky-ra-dec`` AnglePair
            # (it has no knowledge of the group proposal's EqualAreaSky
            # override); swap the triple for the 2-coordinate names in
            # place so the pre-bind placeholder has the right count/order.
            prime = _swap_sky_triple_for_pair(prime)
            if (
                phase_coordinates not in _JOINT_PHASE_COORDINATES
                and psi_single
                and "psi_x" in prime
                and "psi_y" in prime
            ):
                i = prime.index("psi_x")
                prime = prime[:i] + ["psi_prime"] + [
                    n for n in prime[i:] if n not in ("psi_x", "psi_y")
                ]
            return prime
    except Exception as exc:  # pragma: no cover - defensive
        import warnings

        warnings.warn(
            "Could not probe nessai for the real prime-parameter order "
            f"({exc!r}); falling back to a name-order heuristic. Buffers are "
            "re-bound at initialise, so only the pre-bind placeholder is "
            "affected.",
            RuntimeWarning,
        )

    out = []
    spin_coordinates = precessing_spin_coordinates(precessing_spin)
    precessing = spin_coordinates is not None and set(
        PRECESSING_SPIN_PARAMETERS
    ) | {"mass_ratio"} <= set(names)
    if precessing:
        out += list(PrecessingSpinReparameterisation(
            prior_bounds={k: _DUMMY_PRIOR_BOUNDS[k]
                          for k in PRECESSING_SPIN_PARAMETERS},
            coordinates=spin_coordinates,
        ).prime_parameters)
    if "ra" in names and "dec" in names:
        out += ["sky_u", "sky_v"]
    for name in names:
        if name in ("ra", "dec"):
            continue
        if precessing and name in PRECESSING_SPIN_PARAMETERS:
            continue
        if name == "phase":
            if phase_coordinates == "arg-alpha-beta":
                # arg-alpha-beta consumes both psi and phase -> emit the pair
                # here and skip psi below.
                out += ["arg_alpha", "arg_beta"]
            elif phase_coordinates == "sheet-residual":
                out += ["psi_res", "delta_phase_res"]
            else:
                # single ``delta_phase`` polarisation-phase coordinate
                out.append("delta_phase")
        elif (name == "psi" and phase_coordinates == "sheet-residual"
              and "phase" not in names):
            out.append("psi_res")  # psi alone, the phase marginalised
        elif name == "psi" and phase_coordinates in _JOINT_PHASE_COORDINATES:
            continue  # folded into the pair
        elif name in TIME_PARAMETERS:
            # detector-center-time: single ``t_det`` coordinate (no suffix)
            out.append("t_det")
        elif name in _ANGLE_SCALE:
            out += (
                [f"{name}_prime"]
                if (psi_single and name == "psi")
                else [f"{name}_x", f"{name}_y"]
            )
        elif name == "luminosity_distance" and chirp_distance:
            out.append("chirp_distance")
        elif name in ("chi_1", "chi_2") and effective_spin and {
            "chi_1", "chi_2", "mass_ratio"
        } <= set(names):
            out.append(
                "chi_eff_prime" if name == "chi_1" else "chi_diff_prime"
            )
        elif name in ("lambda_1", "lambda_2") and effective_tidal_deformability and {
            "lambda_1", "lambda_2", "mass_ratio"
        } <= set(names):
            out.append(
                "lambda_tilde_prime" if name == "lambda_1"
                else "lambda_diff_prime"
            )
        else:
            out.append(f"{name}_prime")
    return out


def _swap_sky_triple_for_pair(prime):
    """Replace ``ra_dec_{x,y,z}`` (or ``dec_ra_*``) with ``sky_u, sky_v``."""
    for prefix in ("ra_dec", "dec_ra"):
        trip = [f"{prefix}_{c}" for c in ("x", "y", "z")]
        if all(t in prime for t in trip):
            i = prime.index(trip[0])
            return prime[:i] + ["sky_u", "sky_v"] + [
                n for n in prime[i:] if n not in trip
            ]
    return prime


def recommended_polarisation_offset(psi):
    """Fold ``psi`` to its canonical half and report where it sits.

    For the ``polarisation_offset`` seam of
    :class:`nessai_gw.folds.FoldGroup`: under the quarter turn ``a`` the
    ``psi`` images of a physical point are ``pi/2`` apart (mod ``pi``), so
    ``psi_f = psi mod pi/2`` is the folded coordinate and ``4 psi_f`` an
    angle on the circle.  The recommended offset puts the circular mean of
    ``psi_f`` in the middle of the fundamental interval, as far from the
    seam as possible.

    Returns a dict with ``concentration`` (of ``4 psi_f``),
    ``circ_mean_lambda`` (the circular mean of ``psi_f``),
    ``recommended_azimuth_offset`` (the recommended ``polarisation_offset``),
    ``fraction_near_seam`` (within 0.15 rad of it) and ``n``.

    Parameters
    ----------
    psi : array_like
        Live-point ``psi`` values (radians) from a canonically folded,
        reasonably localised run.  With the posterior split into branches,
        pass one branch's ``psi``: branches can want different offsets.
    """
    psi = np.asarray(psi, dtype=float)
    psi_f = np.mod(psi, 0.5 * np.pi)
    z = np.mean(np.exp(4j * psi_f))
    circ_mean = np.mod(np.angle(z) / 4.0, 0.5 * np.pi)
    return {
        "concentration": float(np.abs(z)),
        "circ_mean_lambda": float(circ_mean),
        "recommended_azimuth_offset": float(
            np.mod(circ_mean - 0.25 * np.pi, 0.5 * np.pi)
        ),
        "fraction_near_seam": float(
            np.mean((psi_f < 0.15) | (psi_f > 0.5 * np.pi - 0.15))
        ),
        "n": int(psi.size),
    }


def _select_flow_model_factory(n_clusters_max, flow_model_factory=None):
    """The ``make_*_group_mixture_flow`` callable a group proposal factory uses:
    nessai's single-flow factory, or a user ``flow_model_factory`` (needed for
    ``n_clusters_max > 1``, e.g.
    :func:`~nessai_gw.clustering.make_diagonal_split_cluster_flow`)."""
    from nessai.flowmodel.group_mixture import make_group_mixture_flow

    if int(n_clusters_max) > 1:
        if flow_model_factory is None:
            raise RuntimeError(
                "n_clusters_max > 1 needs a flow_model_factory (e.g. "
                "nessai_gw.clustering.make_diagonal_split_cluster_flow)."
            )
        return flow_model_factory
    return make_group_mixture_flow


class ReferenceEpoch:
    """The Earth orientation the frame-dependent coordinates refer to.

    A long signal (hours, for a 3 Hz lower frequency) is seen by a detector
    that turns with the Earth: the antenna pattern it is measured with
    changes over the signal, and the epoch whose pattern the data constrain
    the most moves with the information the live points carry -- in an
    early-warning mixture, from the first hours of the signal (only the
    earliest thresholds constrain the first live points) towards the merger.
    The chirp distance's response, the flow's sky frame, the group's frame
    and the detector-centre time's delay are all taken at this one epoch, so
    the chirp distance and the detector-centre time stay invariant under
    the group.

    :meth:`choose` (before every training, on the training points) moves the
    epoch to the one that minimises the spread of the log chirp distance,
    the coordinate that strips the antenna pattern from the amplitude the
    data measure, searched on a grid of ``n_grid`` epochs from the merger to
    ``max_hours`` before it and refined between the neighbours of the best.
    It moves only when that lowers the spread by more than ``tolerance``
    (relative): every move changes the flow's coordinates, so the flow is
    trained afresh.  A move that is held back (``hold``: the training that
    came with it was discarded by nessai's training guard) raises the bar:
    the next needs its gain to have grown by ``tolerance`` again.

    Parameters
    ----------
    merger_gmst : float
        GMST (rad) at the merger.
    max_hours : float
        Earliest epoch searched, in hours before the merger (e.g. the
        signal's duration from the lower frequency).
    n_grid : int, optional
        Grid size of the search (default 97).
    tolerance : float, optional
        Relative spread reduction needed to move (default 0.05).
    hours : float, optional
        Initial epoch, hours before the merger (default 0: the merger).
    fixed : bool, optional
        Never move (:meth:`choose` returns ``False``): the epoch stays at
        ``hours``, e.g. one chosen once from the fiducial signal's SNR
        accumulation.  Default ``False``.
    """

    #: whether the epoch never moves (class default for older pickles)
    fixed = False

    def __init__(self, merger_gmst, max_hours, n_grid=97, tolerance=0.05,
                 hours=0.0, fixed=False):
        if max_hours <= 0:
            raise ValueError("max_hours must be positive")
        self.merger_gmst = float(merger_gmst)
        self.max_hours = float(max_hours)
        self.n_grid = int(n_grid)
        self.tolerance = float(tolerance)
        #: the current epoch, hours before the merger
        self.hours = float(hours)
        self.fixed = bool(fixed)
        if not 0.0 <= self.hours <= self.max_hours:
            raise ValueError("hours must lie in [0, max_hours]")

    #: relative gain of the last move that was held back
    declined = 0.0

    @property
    def gmst(self):
        return gmst_hours_before(self.merger_gmst, self.hours)

    def _gmsts(self, hours):
        return [gmst_hours_before(self.merger_gmst, h) for h in hours]

    def choose(self, spread, hold=False):
        """Move to the epoch of least ``spread(gmsts) -> spreads``; returns
        whether the epoch moved.  With ``hold`` it stays, and a move that
        would have been made is recorded as declined.  A ``fixed`` epoch
        never moves."""
        if self.fixed:
            return False
        hours = np.linspace(0.0, self.max_hours, self.n_grid)
        s = np.asarray(spread(self._gmsts(hours)), dtype=float)
        if not np.isfinite(s).any():
            return False
        i = int(np.nanargmin(np.where(np.isfinite(s), s, np.nan)))
        fine = np.linspace(hours[max(i - 1, 0)],
                           hours[min(i + 1, len(hours) - 1)], 17)
        sf = np.asarray(spread(self._gmsts(fine)), dtype=float)
        j = int(np.nanargmin(np.where(np.isfinite(sf), sf, np.nan)))
        best_hours, best = float(fine[j]), float(sf[j])
        current = float(np.asarray(spread([self.gmst]), dtype=float)[0])
        moved = not current <= (
            1.0 + self.tolerance + self.declined
        ) * best
        if moved and hold:
            self.declined = current / best - 1.0
            logger.debug(
                "Reference epoch held at %.2f h before merger: the training "
                "that moved it to %.2f h was discarded; it moves once the "
                "log chirp-distance spread falls by more than %.3f "
                "(relative)", self.hours, best_hours,
                self.tolerance + self.declined,
            )
            return False
        if moved:
            self.declined = 0.0
            logger.debug(
                "Reference epoch %.2f h before merger (was %.2f h): log "
                "chirp-distance spread %.3f (%.3f at the previous epoch, "
                "%.3f at merger)", best_hours, self.hours, best, current,
                float(s[0]),
            )
            self.hours = best_hours
        else:
            logger.debug(
                "Reference epoch kept at %.2f h before merger: log "
                "chirp-distance spread %.3f (best %.3f at %.2f h, %.3f at "
                "merger)", self.hours, current, best, best_hours, float(s[0]),
            )
        return moved


def _make_group_proposal_class(
    class_name,
    flow_model_cls,
    action,
    sky_rotation,
    psi_single,
    phase_coordinates,
    reference_epoch=None,
):
    """``FlowProposal`` subclass for a nessai-gw group-mixture flow.

    Shared by :func:`make_triangular_group_flow_proposal` and
    :func:`nessai_gw.network_group.make_network_group_flow_proposal`: the sky
    is carried in the frame ``sky_rotation`` (equatorial -> flow frame, GMST
    folded in) by :class:`~nessai_gw.reparameterisations.sky.EqualAreaSky`,
    ``psi`` optionally by a single ``psi_prime`` coordinate, and the prime-space
    ``action`` is re-bound to nessai's
    actual prime-parameter order after every (re-)initialisation.  The class is
    published at module scope as ``class_name`` so checkpoints unpickle.

    ``reference_epoch`` (a dict of :class:`ReferenceEpoch` arguments other
    than ``merger_gmst``) moves the Earth orientation of the sky frame, the
    group's frame, the chirp distance's response and the detector-centre
    time's delay before every training (:meth:`check_state`); a move trains
    the flow afresh.  It needs the prime-space ``action`` and the
    chirp distance.
    """
    from nessai.flowmodel.group_mixture import GroupFlowProposalMixin
    from nessai.proposal import FlowProposal

    from .proposals import GWReparamMixin

    class _GroupFlowProposal(
        GWReparamMixin, GroupFlowProposalMixin, FlowProposal
    ):
        """``FlowProposal`` wired for a nessai-gw group-mixture flow with the
        nessai-gw GW reparameterisations."""

        _FlowModelClass = flow_model_cls

        def add_default_reparameterisations(self):
            # Sky: carried in the ``sky_rotation`` frame (for a triangle, the
            # detector frame, so the group's fundamental domain is
            # axis-aligned rather than an oblique equatorial wedge).
            rep = self._reparameterisation
            model_names = set(self.model.names)
            if (
                phase_coordinates not in _JOINT_PHASE_COORDINATES
                and psi_single
                and "psi" in model_names
                and "psi" not in set(rep.parameters)
            ):
                # Single ``psi_prime`` coordinate instead of the angle-pi
                # Cartesian pair, whose free chi(2) radius gives an origin
                # cusp.
                from .reparameterisations.phase import (
                    SingleAngleReparameterisation,
                )

                rep.add_reparameterisation(
                    SingleAngleReparameterisation(
                        parameters=["psi"],
                        prior_bounds={"psi": self.model.bounds["psi"]},
                        scale=2.0,
                    )
                )
            if {"ra", "dec"} <= model_names and not (
                {"ra", "dec"} & set(rep.parameters)
            ):
                sky_bounds = {
                    k: self.model.bounds[k] for k in ("ra", "dec")
                }
                from .reparameterisations.sky import EqualAreaSky

                rep.add_reparameterisation(
                    EqualAreaSky(
                        parameters=["ra", "dec"],
                        prior_bounds=sky_bounds,
                        rotation=sky_rotation,
                        rng=self.rng,
                    )
                )
            super().add_default_reparameterisations()

        def _shared_training_state(self):
            """What a copy of the flow and of the reparameterisations does
            not keep: the fits held by shared objects (sheet, ellipse) and
            the reference epoch."""
            from ._ellipse import shared_state

            reps = getattr(self, "_reparameterisation", None) or {}
            epoch = getattr(self, "reference_epoch", None)
            return (
                shared_state(reps.values()),
                None if epoch is None else epoch.hours,
            )

        def _restore_shared_training_state(self, state):
            from ._ellipse import restore_shared_state

            shared, hours = state
            restore_shared_state(shared)
            epoch = getattr(self, "reference_epoch", None)
            if epoch is not None and hours is not None:
                # the action is not copied with the flow: back to the frame
                # of the flow and reparameterisations that are restored
                epoch.hours = hours
                self._apply_reference_epoch()

        def _realign_prime_space_action(self):
            """Realign the prime-space action and model to nessai's actual
            prime parameter order, rather than the order
            :func:`_prime_parameter_names` predicted when ``flow_model_cls``
            was built.  ``get_model()`` (called by ``initialise()`` and by
            ``FlowModel.reset_model()`` on every reset) falls back to the
            predicted order via the ``param_names`` class attribute, so this
            runs after every reset too; also points the action at the
            reparameterisations' (possibly unpickled) sheet and ellipse.
            """
            # sheet-residual: the action reads the reparameterisation's
            # SheetPhase -- after a resume that is the unpickled, fitted one,
            # not the instance the class was built with
            from .reparameterisations.inclination import (
                PolarisationEllipseReparameterisation,
            )
            from .reparameterisations.phase import (
                SheetResidualReparameterisation,
            )

            for rep in (getattr(self, "_reparameterisation", None) or {}).values():
                if isinstance(rep, SheetResidualReparameterisation):
                    action._sheet = rep.sheet
                elif (
                    isinstance(rep, PolarisationEllipseReparameterisation)
                    and getattr(action, "_ellipse", None) is not None
                ):
                    # likewise the ellipse (fitted lock slope and width)
                    action._ellipse = rep.ellipse
            model = getattr(self.flow, "model", None)
            prime = list(getattr(self, "prime_parameters", []) or [])
            if model is not None and prime:
                action.bind(prime)
                if hasattr(model, "set_param_names"):
                    model.set_param_names(prime)
                else:
                    model.param_names = prime

        def own_group_action(self):
            """Give this proposal's flow model a group action of its own,
            wired to this proposal's fits (its reparameterisations' ellipse
            and sheet). The flow model is built with the class's single
            action, shared by every proposal of the class; one proposal per
            sampler (nessai) is fine, but each i-nessai level is a proposal
            with fits of its own, and a resume rebuilds every level's model
            with the class's action."""
            from ._ellipse import INDEPENDENT_COPY
            from .reparameterisations.inclination import (
                PolarisationEllipseReparameterisation,
            )
            from .reparameterisations.phase import (
                SheetResidualReparameterisation,
            )

            flow = getattr(self, "flow", None)
            model = getattr(flow, "model", None)
            if model is None or action is None:
                return
            memo = {INDEPENDENT_COPY: True}
            for rep in (getattr(self, "_reparameterisation", None) or {}).values():
                if isinstance(rep, SheetResidualReparameterisation) and (
                    getattr(action, "_sheet", None) is not None
                ):
                    memo[id(action._sheet)] = rep.sheet
                elif isinstance(rep, PolarisationEllipseReparameterisation) and (
                    getattr(action, "_ellipse", None) is not None
                ):
                    memo[id(action._ellipse)] = rep.ellipse
            flow.model = copy.deepcopy(model, memo)
            if hasattr(flow, "get_optimiser"):
                flow._optimiser = flow.get_optimiser()

        def update_flow_config(self):
            """Also build the flow model in nessai's actual prime order (its
            ``param_names``), which the configuration keeps for every
            rebuild (reset, resume): a circular base flow fixes which of
            its inputs are angles when it is built, so it cannot be
            realigned afterwards like the rest of the model."""
            super().update_flow_config()
            prime = list(getattr(self, "prime_parameters", []) or [])
            if action is not None and prime:
                self.flow_config["param_names"] = prime

        def initialise(self, *args, **kwargs):
            super().initialise(*args, **kwargs)
            self._realign_prime_space_action()
            if reference_epoch is not None:
                if getattr(self, "reference_epoch", None) is None:
                    self.reference_epoch = ReferenceEpoch(
                        action.sky_frame_merger_gmst, **reference_epoch
                    )
                elif reference_epoch.get("fixed", False):
                    # a resumed run keeps the epoch its flow was trained at
                    # (jumping to the configured one would be a move), but
                    # never moves again
                    epoch = self.reference_epoch
                    if not epoch.fixed:
                        logger.info(
                            "Reference epoch fixed at the resumed %.4f h "
                            "before merger (configured %.4f h)", epoch.hours,
                            float(reference_epoch.get("hours", 0.0)))
                    epoch.fixed = True
                # a resumed proposal's epoch: the action is rebuilt at the
                # merger's, and the reparameterisations may be too
                self._apply_reference_epoch()

        def _apply_reference_epoch(self):
            """Put every frame-dependent piece at the current epoch."""
            epoch = getattr(self, "reference_epoch", None)
            if epoch is None:
                return
            action.set_gmst(epoch.gmst)
            rotation = action.sky_frame_rotation
            for rep in self._reparameterisation.values():
                if hasattr(rep, "set_rotation"):
                    rep.set_rotation(rotation)
                elif hasattr(rep, "set_gmst"):
                    rep.set_gmst(epoch.gmst)

        def _reset_for_reference_epoch(self):
            """A new frame: train every expert afresh (none kept warm or
            frozen) and re-bootstrap the canonical standardisation, which
            is an average over rounds in the old frame."""
            flow = getattr(self, "flow", None)
            model = getattr(flow, "model", None)
            if model is None:
                return
            frozen = getattr(model, "_frozen", None)
            with torch.no_grad():
                if frozen is not None:
                    frozen.zero_()
            if hasattr(model, "warm_max_share"):
                model.warm_max_share = None
            flow.reset_model(weights=True, permutations=True)
            with torch.no_grad():
                for m in flow.model.modules():
                    if hasattr(m, "_canon_seen"):
                        m._canon_seen.fill_(False)
                        m._domain_mass_seen = False
            self._realign_prime_space_action()
            logger.info("Reference epoch moved: every expert retrained "
                        "from scratch")

        #: Set by the sampler before a training (or by hand) to keep the
        #: reference epoch for it (:meth:`ReferenceEpoch.choose`).  Used to
        #: retry a training whose result was discarded (nessai's training
        #: guard) without the move of the epoch, which trains every expert
        #: afresh.  Cleared by :meth:`check_state`.
        hold_structure = False
        #: Whether the last training moved the reference epoch (read by the
        #: sampler's guard).
        structure_changed = False

        def check_state(self, x):
            """Choose the reference epoch on the training points before the
            reparameterisations update on them."""
            hold, self.hold_structure = self.hold_structure, False
            self.structure_changed = False
            epoch = getattr(self, "reference_epoch", None)
            if epoch is not None and len(x) > 1:
                cd = next(
                    (r for r in self._reparameterisation.values()
                     if hasattr(r, "log_spread")), None)
                if cd is not None and epoch.choose(
                    lambda gmsts: cd.log_spread(x, gmsts), hold=hold
                ):
                    self._apply_reference_epoch()
                    self._reset_for_reference_epoch()
                    self.structure_changed = True
            super().check_state(x)

        def reset_model_weights(self, **kwargs):
            super().reset_model_weights(**kwargs)
            self._realign_prime_space_action()

    # nessai checkpoints the sampler (hence the proposal *instance*) with
    # ``pickle``, which resolves an instance's class by ``module.__qualname__``.
    # Publish this otherwise-local class at module scope under a stable name.
    _GroupFlowProposal.__name__ = class_name
    _GroupFlowProposal.__module__ = __name__
    _GroupFlowProposal.__qualname__ = class_name
    globals()[class_name] = _GroupFlowProposal
    return _GroupFlowProposal


def curvature_shear_kwargs(mass_ratio_shear, prime_names, gm_params):
    """``make_group_mixture_flow`` keywords of ``mass_ratio_shear``.

    The live points of a binary near equal masses lie on a ridge that bends
    with its vertex at ``q = 1``: the phase depends on ``q`` through
    ``eta``, quadratic in ``1 - q``, so the chirp mass, the effective spin,
    the arrival time and the tides trade off against ``(ln q)**2``.  Mirrored
    about ``q = 1`` (the ``log-mass-ratio`` boundary inversion, at
    ``mass_ratio_prime = 0``), the ridge is a U.  nessai's ``curvature_shear``
    subtracts from every other non-circular standardised coordinate the even
    polynomial in ``mass_ratio_prime`` fitted to the live points, which turns
    the U into a straight band, with unit Jacobian.
    """
    if not mass_ratio_shear:
        return {}
    if "curvature_shear" not in gm_params:
        raise RuntimeError(
            "mass_ratio_shear requires a version of nessai whose "
            "make_group_mixture_flow accepts `curvature_shear`."
        )
    if "mass_ratio_prime" not in prime_names:
        raise ValueError(
            "mass_ratio_shear needs 'mass_ratio' in the sampling parameters."
        )
    return {"curvature_shear": "mass_ratio_prime"}


def mode_shift_kwargs(mode_shift, prime_names, gm_params, gm_kwargs):
    """``make_group_mixture_flow`` keywords of ``mode_shift``.

    The sky group of a detector is a symmetry of the likelihood only at one
    instant: over a long signal the Earth turns the detector about its own
    axis, not the detector's normal, so the images of a mode are not exact
    copies and fold onto slightly different places.  nessai's
    ``mode_shift`` standardises each group element's points about its own
    centre, fitted to the live points, which stacks them again.  The
    rotation acts on the response, but the arrival time drags the chirp
    mass, effective spin and tides along the inspiral's degeneracy, so every
    coordinate is shifted but the reflected ones and the curvature shear's
    (both folded about a fixed boundary).
    """
    if not mode_shift:
        return {}
    if "mode_shift" not in gm_params:
        raise RuntimeError(
            "mode_shift requires a version of nessai whose "
            "make_group_mixture_flow accepts `mode_shift`."
        )
    fixed = set(gm_kwargs.get("reflect_parameters") or ()) | {
        gm_kwargs.get("curvature_shear")}
    names = [n for n in prime_names if n not in fixed]
    if not names:
        raise ValueError(
            f"mode_shift: no coordinates to shift in {list(prime_names)}."
        )
    logger.info(f"Per-mode shifts of {names}")
    return {"mode_shift": names}


def make_triangular_group_flow_proposal(
    sampling_parameters,
    reference_time,
    plane_normal,
    vertex,
    phase_reflection=False,
    azimuth_offset=0.0,
    psi_single=True,
    polarisation_quarter=True,
    polarisation_offset=0.0,
    phase_coordinates="polarisation-phase",
    n_clusters_max=1,
    flow_model_factory=None,
    polarisation_ellipse=None,
    polarisation_ellipse_scale=1.0,
    polarisation_ellipse_coordinate="angle",
    polarisation_ellipse_adaptive_width=False,
    chirp_distance=False,
    chirp_distance_tensors=None,
    chirp_distance_k0=None,
    chirp_distance_fiducial=None,
    effective_spin=False,
    log_mass_ratio=True,
    precessing_spin=False,
    effective_tidal_deformability=False,
    doppler_vector=None,
    circular_psi_phase=False,
    circular_standardisation=False,
    mass_ratio_shear=False,
    mode_shift=False,
    time_reference_frequency=None,
    time_to_merger=None,
    waveform_phase=None,
    reference_epoch=None,
    group=None,
    sheet_phase=None,
    exchange=False,
    exchange_side="plateau",
):
    """Build a ``FlowProposal`` subclass wired for a group mixture over the
    folds of a planar site (a triangle, one L-shaped interferometer or
    coplanar ones; :mod:`nessai_gw.folds`).

    ``group`` (optional): the :class:`nessai_gw.folds.FoldGroup` to fold,
    e.g. from :func:`nessai_gw.folds.network_group`.  Its frame's vertex must
    be ``vertex``, where the detector-centre time is taken.  Default: the
    triangle's group (``a``, ``b1``, ``b2``, and ``E`` with ``exchange``)
    built from ``plane_normal``, ``vertex`` and ``azimuth_offset``.

    ``exchange`` / ``exchange_side``: also fold the sky--inclination exchange
    ``E`` (:class:`nessai_gw.folds.Exchange`), keeping its ``"plateau"``
    (``|s| >= |cos theta_jn|``) or ``"clump"`` side.

    ``reference_epoch`` (optional): a dict of :class:`ReferenceEpoch`
    arguments other than ``merger_gmst`` (``max_hours``, and optionally
    ``n_grid``, ``tolerance``, ``hours`` and ``fixed``).
    The sky frame, the group's frame, the chirp distance's response and the
    detector-centre time's delay then refer to the Earth's orientation at an
    epoch chosen before every training, instead of the merger's.  Needs
    ``chirp_distance``.

    ``flow_model_factory`` (needed when ``n_clusters_max > 1``): a callable
    called with the group keyword arguments (``group_action_fn`` /
    ``prime_space_action`` / ``param_names`` / ``group_size`` /
    ``mode_factor_sizes`` / ``canonical_transform`` / ...) that returns a
    ``FlowModel`` subclass, e.g.
    :func:`nessai_gw.clustering.make_diagonal_split_cluster_flow`; pre-bind its
    own configuration with :func:`functools.partial`.

    The returned class combines :class:`nessai_gw.proposals.GWReparamMixin`
    (GW reparameterisations by parameter name),
    :class:`nessai.flowmodel.group_mixture.GroupFlowProposalMixin` (group-mixture
    wiring) and :class:`nessai.proposal.FlowProposal`, with
    :class:`nessai_gw.folds.PrimeSpaceFoldAction` as the group action.  Pass it as
    ``flow_proposal_class`` to ``bilby.run_sampler(sampler="nessai", ...)``
    together with :func:`triangular_group_reparameterisations`.

    Parameters
    ----------
    sampling_parameters : list of str
        Every parameter nessai samples, in order.  Must contain ``ra``,
        ``dec``, ``theta_jn`` and ``psi``; ``phase`` and the time may be
        absent (a likelihood marginalised over them).
    reference_time : float
        Geocentric GPS time of the event.
    plane_normal : array_like
        Earth-fixed unit normal to the detector plane.
    vertex : array_like
        Geocentric detector position (metres).
    phase_reflection : bool, optional
        Ignored: ``phase -> phase + pi`` is the square of the polarisation
        quarter turn ``a``, in every group that acts on the phase.
    azimuth_offset : float, optional
        In-plane rotation (rad) of the detector frame about the plane normal,
        shifting the Z4 fundamental-domain seams by a fixed amount.
        Default ``0.0``.
    psi_single : bool, optional
        Carry ``psi`` as a single ``psi_prime`` coordinate
        (:class:`~nessai_gw.reparameterisations.phase.SingleAngleReparameterisation`)
        instead of the ``angle-pi`` Cartesian pair, whose free ``chi(2)``
        radius turns a well-measured ``psi`` into a leptokurtic origin cusp.
        Default ``True``.
    polarisation_quarter : bool, optional
        Must be ``True`` (the default): the quarter turn ``a`` (``psi ->
        psi + pi/2, phase -> phase - pi/2``) is in every fold group.
    polarisation_offset : float, optional
        Moves the ``psi`` seam of the fundamental domain off the ``psi``
        posterior's peak (:class:`nessai_gw.folds.FoldGroup`).  Default
        ``0.0``.
    phase_coordinates : {"polarisation-phase", "arg-alpha-beta", "sheet-residual"}, optional
        ``"polarisation-phase"`` (default): ``delta_phase = phase + sign(cos
        theta_jn) psi`` and a separate ``psi`` coordinate.
        ``"arg-alpha-beta"``: the two circular-polarisation phases
        ``arg_alpha = (phase - psi)`` and ``arg_beta = (phase + psi)`` as flow
        axes instead of ``psi`` and ``delta_phase``; the polarisation-quarter
        Z4 still acts on them, as a weight-learned group factor.
        ``"sheet-residual"``: ``psi`` and ``phase`` minus the sky's prediction
        (``sheet_phase``), the quarter turn folded on the residual; needs
        ``polarisation_quarter``.  Must match the ``phase_coordinates``
        passed to :func:`triangular_group_reparameterisations`.
    n_clusters_max : int
        If ``> 1``, use a *clustered* base flow built by
        ``flow_model_factory``.  Default ``1`` (off).
    polarisation_ellipse : nessai_gw._ellipse.PolarisationEllipse, optional
        Sample the inclination *relative to the value the sky position forces*
        (the ``polarisation-ellipse`` reparameterisation) instead of with
        ``angle-sine``.  ``G_8`` is only a discrete subgroup of a degeneracy
        that is continuous over the whole sky: fixing the sky fixes the
        polarisation ellipse, so the folded posterior is still a curved sheet
        ``cos theta_jn ~ cos iota*(n)`` and the ``theta_jn`` prime coordinate
        comes out flat-topped or bimodal.  Subtracting the lock makes it a
        single unimodal residual.  Needs a fiducial signal (typically the
        maximum-likelihood point), so it is opt-in; ``None`` (the default)
        keeps ``angle-sine``.
    polarisation_ellipse_coordinate : {"angle", "cos"}, optional
        Whether the residual is taken in ``theta_jn`` or in ``cos theta_jn``;
        see :class:`~nessai_gw.reparameterisations.PolarisationEllipseReparameterisation`.
        ``"angle"`` (the default) keeps ``angle-sine``'s constant Jacobian and
        its smooth prime-space prior, which matters early in a run before the
        likelihood has locked the sheet.
    polarisation_ellipse_scale : float, optional
        Prime-space scale of that coordinate (default 1).
    polarisation_ellipse_adaptive_width : bool, optional
        Pass ``adaptive_width=True`` to the ``polarisation-ellipse``
        reparameterisation: the residual is divided by a fitted sky-dependent
        width so the flow coordinate is homoskedastic (the plain residual fans
        out towards the face-on points).  Default ``False``.
    circular_psi_phase : bool, optional
        Carry ``psi_prime`` and ``delta_phase`` as angles of a circular base
        flow (:class:`CircularCanonicalTransform`): the quarter turn and the
        (2, 2) reflection fold them to a torus, which the base flow models
        without seams.  Needs a circular flow (``flow_config['ftype'] =
        'circular'``), ``psi_single``, ``polarisation_quarter``,
        ``phase_reflection``, the ``polarisation-phase`` coordinates and
        ``polarisation_offset = 0``.  Default ``False``.
    circular_standardisation : bool, optional
        Standardise the circular ``psi_prime`` / ``delta_phase`` as well:
        each is rotated to its mean direction and spread over the circle by a
        Möbius map fitted to the live points (nessai's
        ``circular_standardisation``), so a tightly measured angle reaches the
        uniform latent as an O(1) shape rather than a spike.  Needs
        ``circular_psi_phase``.  Default ``False``.
    mass_ratio_shear : bool, optional
        Shear the other non-circular standardised coordinates by an even
        polynomial in ``mass_ratio_prime`` about the ``q = 1`` edge, fitted
        to the live points (nessai's ``curvature_shear``, see
        :func:`curvature_shear_kwargs`).  Default ``False``.
    mode_shift : bool, optional
        Standardise each group element's points about its own centre (in
        every coordinate but the reflected ones and the curvature shear's),
        fitted to the live points (nessai's
        ``mode_shift``, see :func:`mode_shift_kwargs`): stacks the images of
        a mode that the Earth's rotation displaces.  Default ``False``.
    chirp_distance, chirp_distance_tensors, chirp_distance_k0, chirp_distance_fiducial : optional
        Must match the ``reparameterisations`` built by
        :func:`triangular_group_reparameterisations`: with ``chirp_distance``
        the flow sees ``chirp_distance`` in place of
        ``luminosity_distance_prime``.  Only that prime name depends on them
        here -- the coordinate is group-invariant, so
        :class:`nessai_gw.folds.PrimeSpaceFoldAction` passes it through -- and
        ``k0`` / ``fiducial`` may be omitted.  Default ``False``.
    effective_spin : bool, optional
        Must match :func:`triangular_group_reparameterisations`: the flow sees
        ``chi_eff_prime`` / ``chi_diff_prime`` in place of ``chi_1_prime`` /
        ``chi_2_prime``.  Default ``False``.
    log_mass_ratio : bool, optional
        Must match :func:`triangular_group_reparameterisations` (only the
        probe's prime order depends on it).  Default ``True``.
    precessing_spin : bool or str, optional
        Must match :func:`triangular_group_reparameterisations`: the flow sees
        the ``precessing-spin`` coordinates.  In the ``cogwheel`` chart
        (``True``) the reflection leaves them alone and their two angles are
        periodic dimensions of the flow, which then needs a circular base
        flow (``flow_config['ftype'] = 'circular'``); in the ``cartesian``
        one the plane reflection negates ``(s1_x, s1_y)``.  Without it a
        sampled ``phi_jl`` is still shifted by ``pi`` under the reflection
        (``phi_jl_x``/``_y``).  Default ``False``.
    effective_tidal_deformability, doppler_vector : optional
        Must match :func:`triangular_group_reparameterisations`: the flow sees
        ``lambda_tilde_prime`` / ``lambda_diff_prime`` in place of
        ``lambda_1_prime`` / ``lambda_2_prime`` (the Doppler-corrected chirp
        mass keeps the name ``chirp_mass_prime``).  Both are invariant under
        the group.  Defaults ``False`` / ``None``.
    time_reference_frequency : optional
        As in :func:`triangular_group_reparameterisations` (the prime names do
        not depend on it; the probe checks the order of the inverse pass with
        it).  Default ``None``.
    """
    try:
        from nessai.flowmodel.group_mixture import make_group_mixture_flow
    except ImportError as exc:  # pragma: no cover - depends on nessai version
        raise RuntimeError(
            "make_triangular_group_flow_proposal requires a version of nessai "
            "that ships nessai.flowmodel.group_mixture (GroupFlowProposalMixin, "
            "make_group_mixture_flow)."
        ) from exc

    _make_flow_model = _select_flow_model_factory(
        n_clusters_max,
        flow_model_factory,
    )

    if phase_coordinates not in PHASE_COORDINATES:
        raise ValueError(
            f"phase_coordinates must be one of {PHASE_COORDINATES}; "
            f"got {phase_coordinates!r}"
        )
    if (phase_coordinates == "sheet-residual") != (sheet_phase is not None):
        raise ValueError(
            "phase_coordinates='sheet-residual' goes with sheet_phase, and "
            "sheet_phase only with it"
        )
    names = list(sampling_parameters)
    missing = sorted({"ra", "dec", "theta_jn", "psi"} - set(names))
    if missing:
        raise RuntimeError(
            f"The sampling space is missing {missing}, which the triangular-detector "
            "group action needs; this proposal only applies to a single-site "
            "triangular-detector run with the standard extrinsic parameters."
        )
    # a likelihood marginalised over the phase and the time: neither sampled
    has_phase = "phase" in names
    if not has_phase and phase_coordinates not in ("polarisation-phase", "sheet-residual"):
        raise RuntimeError(f"phase_coordinates={phase_coordinates!r} needs the phase sampled")
    if reference_epoch is not None and not chirp_distance:
        raise RuntimeError(
            "reference_epoch needs chirp_distance (the epoch "
            "is chosen on the chirp distance)."
        )

    from .folds import PrimeSpaceFoldAction, fold_group, triangle_frame

    if not polarisation_quarter:
        raise ValueError(
            "polarisation_quarter=False: the polarisation quarter turn a is "
            "in every fold group (nessai_gw.folds)")
    if group is None:
        group = fold_group(
            "triangle",
            triangle_frame(plane_normal, vertex, reference_time,
                           azimuth_offset=azimuth_offset),
            folds=("a", "b1", "b2") + (("E",) if exchange else ()),
            phase=has_phase, exchange_side=exchange_side,
            polarisation_offset=polarisation_offset,
        )
    else:
        if exchange and "E" not in group.names:
            raise ValueError("exchange=True with a group without E")
        if group.phase != has_phase:
            raise ValueError(
                f"the group {'acts' if group.phase else 'does not act'} on "
                f"the phase, which is {'' if has_phase else 'not '}sampled")

    prime_names = _prime_parameter_names(
        names, reference_time, vertex=vertex,
        psi_single=psi_single, phase_coordinates=phase_coordinates,
        polarisation_ellipse=polarisation_ellipse,
        polarisation_ellipse_scale=polarisation_ellipse_scale,
        polarisation_ellipse_coordinate=polarisation_ellipse_coordinate,
        polarisation_ellipse_adaptive_width=polarisation_ellipse_adaptive_width,
        chirp_distance=chirp_distance,
        chirp_distance_tensors=chirp_distance_tensors,
        chirp_distance_k0=chirp_distance_k0,
        chirp_distance_fiducial=chirp_distance_fiducial,
        effective_spin=effective_spin,
        log_mass_ratio=log_mass_ratio,
        precessing_spin=precessing_spin,
        effective_tidal_deformability=effective_tidal_deformability,
        doppler_vector=doppler_vector,
        time_reference_frequency=time_reference_frequency,
        time_to_merger=time_to_merger,
        waveform_phase=waveform_phase,
        sheet_phase=sheet_phase,
    )
    action = PrimeSpaceFoldAction(
        group, prime_names, ellipse=polarisation_ellipse,
        ellipse_scale=polarisation_ellipse_scale,
        ellipse_coordinate=polarisation_ellipse_coordinate,
        sheet=sheet_phase,
    )
    gm_kwargs = {}
    import inspect as _inspect

    _gm_params = _inspect.signature(make_group_mixture_flow).parameters
    if "mode_factor_sizes" in _gm_params:
        gm_kwargs["mode_factor_sizes"] = group.mode_factor_sizes
    if "canonical_transform" not in _gm_params:
        raise RuntimeError(
            "the group proposal requires a version of nessai whose "
            "make_group_mixture_flow accepts `canonical_transform`."
        )
    # the probit of the sky's cell
    u_scale, v_scale = action.sky_cell()
    gm_kwargs["canonical_transform"] = SkyOctantProbit(
        prime_names, u_scale=u_scale, v_scale=v_scale)
    circles = {}
    if circular_psi_phase:
        bad = []
        if not psi_single:
            bad.append("psi_single=False")
        if not polarisation_quarter:
            bad.append("polarisation_quarter=False")
        if phase_coordinates == "arg-alpha-beta":
            bad.append(f"phase_coordinates={phase_coordinates!r}")
        if polarisation_offset:
            bad.append("polarisation_offset != 0")
        if "c2" in group.names:
            # c2 cuts psi relative to the cross-blind angle, not psi_prime
            bad.append("the fold c2")
        if bad:
            raise RuntimeError(
                f"circular_psi_phase is incompatible with {', '.join(bad)}."
            )
        if "circular_parameters" not in _gm_params:
            raise RuntimeError(
                "circular_psi_phase requires a version of nessai whose "
                "make_group_mixture_flow accepts `circular_parameters`."
            )
        if action._sheet_res is not None:
            circles = {n: POLARISATION_PHASE_CIRCLE for n in action._sheet_res
                       if n is not None}
        elif not has_phase:
            # psi alone: the quarter turn psi -> psi + pi/2 glues the ends
            # of its fundamental interval, as it does psi and delta_phase's
            circles = {"psi_prime": POLARISATION_PHASE_CIRCLE}
        else:
            circles = {
                "psi_prime": POLARISATION_PHASE_CIRCLE,
                action._delta: POLARISATION_PHASE_CIRCLE,
            }
        if circular_standardisation:
            if "circular_standardisation" not in _gm_params:
                raise RuntimeError(
                    "circular_standardisation requires a version of "
                    "nessai whose make_group_mixture_flow accepts it."
                )
            gm_kwargs["circular_standardisation"] = True
    elif circular_standardisation:
        raise RuntimeError(
            "circular_standardisation needs circular_psi_phase."
        )
    circles |= spin_angle_circles(prime_names)
    if circles:
        if "circular_parameters" not in _gm_params:
            raise RuntimeError(
                f"the circular coordinates {list(circles)} require a version "
                "of nessai whose make_group_mixture_flow accepts "
                "`circular_parameters`."
            )
        gm_kwargs["canonical_transform"] = CircularCanonicalTransform(
            circles, prime_names,
            inner=gm_kwargs.get("canonical_transform"),
        )
        gm_kwargs["circular_parameters"] = list(circles)
    gm_kwargs.update(
        curvature_shear_kwargs(mass_ratio_shear, prime_names, _gm_params)
    )
    gm_kwargs.update(
        mode_shift_kwargs(mode_shift, prime_names, _gm_params, gm_kwargs)
    )
    flow_model_cls = _make_flow_model(
        group_action_fn=action,  # ignored on the prime-space path
        group_size=group.group_size,
        param_names=prime_names,
        prime_space_action=action,
        prime_space_in_domain=action.in_fundamental_domain,
        min_canon_std=_MIN_CANON_STD,
        **gm_kwargs,
    )

    return _make_group_proposal_class(
        "TriangularGroupFlowProposal",
        flow_model_cls,
        action,
        sky_rotation=group.sky_frame_rotation,
        psi_single=psi_single,
        phase_coordinates=phase_coordinates,
        reference_epoch=reference_epoch,
    )


# ---------------------------------------------------------------------------
# Einstein Telescope (ET-EMR / Meuse-Rhine site) specifics
#
# Everything above is detector-agnostic.  The ET layer is the Earth-fixed
# geometry (plane normal, vertex position, detector tensors) plus thin
# subclass / factory wrappers that fill it in.
# ---------------------------------------------------------------------------

#: Geocentric position (metres, Earth-fixed frame) of the ``ET-EMR`` site,
#: WGS84 geodetic ``(lat, lon, height) = (50 deg 43' 23", 5 deg 55' 14", 0)``.
#: Recompute with :func:`detector_vertex` (or
#: :func:`detector_vertex_from_geodetic`) for a different geometry.
ET_EMR_VERTEX = np.array(
    [4024345.21150611, 417334.87759012, 4914098.18878217]
)

#: Unit normal to the ET-EMR detector plane in the Earth-fixed (geocentric)
#: frame, ``mean_i normalise(x_arm_i x y_arm_i)`` for the three nested
#: interferometers of the ``ET-EMR`` triangle shipped with ``bilby_xG``
#: (Meuse-Rhine site, lat 50 deg 43' 23", lon 5 deg 55' 14").  Recompute with
#: :func:`detector_plane_normal` for a different geometry.
ET_EMR_PLANE_NORMAL = np.array(
    [0.6290179004039584, 0.06512521686797399, 0.7746581091603363]
)

#: Earth-fixed detector tensors ``(3, 3, 3)`` of the three nested
#: interferometers ``ET-EMR1..3`` shipped with ``bilby_xG`` (x-arm azimuth
#: 250.5674 deg).  Unlike the plane normal these fix the arms' in-plane
#: orientation, which the ``chirp-distance`` reparameterisation's single-detector
#: ``|R_k0|`` depends on.  Recompute with :func:`detector_tensors` for a
#: different geometry.
ET_EMR_DETECTOR_TENSORS = np.array([
    [[0.1550537013173032, -0.2803757297943773, -0.10247763064532582],
     [-0.2803757297943773, -0.21762641016388046, 0.24643185887154406],
     [-0.10247763064532582, 0.24643185887154406, 0.0625727088465773]],
    [[0.1055114366196189, 0.2999736879519376, -0.11062494779939845],
     [0.2999736879519376, -0.2140899336935718, -0.2256095764019069],
     [-0.11062494779939845, -0.2256095764019069, 0.10857849707395303]],
    [[-0.26029681605292326, -0.02000525512278097, 0.21278157183973018],
     [-0.02000525512278097, 0.43114530844097015, -0.0202196453548952],
     [0.21278157183973018, -0.0202196453548952, -0.1708484923880469]],
])


def make_et_group_flow_proposal(
    sampling_parameters,
    reference_time,
    plane_normal=None,
    vertex=None,
    phase_reflection=False,
    azimuth_offset=0.0,
    psi_single=True,
    polarisation_quarter=True,
    polarisation_offset=0.0,
    phase_coordinates="polarisation-phase",
    n_clusters_max=1,
    flow_model_factory=None,
    polarisation_ellipse=None,
    polarisation_ellipse_scale=1.0,
    polarisation_ellipse_coordinate="angle",
    polarisation_ellipse_adaptive_width=False,
    chirp_distance=False,
    chirp_distance_tensors=None,
    chirp_distance_k0=None,
    chirp_distance_fiducial=None,
    effective_spin=False,
    log_mass_ratio=True,
    precessing_spin=False,
    effective_tidal_deformability=False,
    doppler_vector=None,
    circular_psi_phase=False,
    circular_standardisation=False,
    mass_ratio_shear=False,
    mode_shift=False,
    time_reference_frequency=None,
    time_to_merger=None,
    waveform_phase=None,
    reference_epoch=None,
    sheet_phase=None,
    exchange=False,
    exchange_side="plateau",
    group=None,
):
    """:func:`make_triangular_group_flow_proposal` with the ET-EMR geometry
    by default."""
    return make_triangular_group_flow_proposal(
        sampling_parameters,
        reference_time,
        plane_normal=(
            ET_EMR_PLANE_NORMAL if plane_normal is None else plane_normal
        ),
        vertex=ET_EMR_VERTEX if vertex is None else vertex,
        phase_reflection=phase_reflection,
        azimuth_offset=azimuth_offset,
        psi_single=psi_single,
        polarisation_quarter=polarisation_quarter,
        polarisation_offset=polarisation_offset,
        phase_coordinates=phase_coordinates,
        n_clusters_max=n_clusters_max,
        flow_model_factory=flow_model_factory,
        polarisation_ellipse=polarisation_ellipse,
        polarisation_ellipse_scale=polarisation_ellipse_scale,
        polarisation_ellipse_coordinate=polarisation_ellipse_coordinate,
        polarisation_ellipse_adaptive_width=polarisation_ellipse_adaptive_width,
        chirp_distance=chirp_distance,
        chirp_distance_tensors=chirp_distance_tensors,
        chirp_distance_k0=chirp_distance_k0,
        chirp_distance_fiducial=chirp_distance_fiducial,
        effective_spin=effective_spin,
        log_mass_ratio=log_mass_ratio,
        precessing_spin=precessing_spin,
        effective_tidal_deformability=effective_tidal_deformability,
        doppler_vector=doppler_vector,
        circular_psi_phase=circular_psi_phase,
        circular_standardisation=circular_standardisation,
        mass_ratio_shear=mass_ratio_shear,
        mode_shift=mode_shift,
        time_reference_frequency=time_reference_frequency,
        time_to_merger=time_to_merger,
        waveform_phase=waveform_phase,
        reference_epoch=reference_epoch,
        sheet_phase=sheet_phase,
        exchange=exchange,
        exchange_side=exchange_side,
        group=group,
    )
