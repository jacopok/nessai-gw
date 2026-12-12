"""Chirp/effective-distance reparameterisation.

Roulet et al. 2022 (arXiv:2207.03508, Eqs. 9 and 18) replace ``luminosity_distance``
by ::

    chirp_distance = luminosity_distance / (chirp_mass ** (5/6) * |R_k0(iota, n, psi)|)

with ``R_k0`` the dominant-(2,2)-mode response (Eq. 9) at a fixed reference
("loudest") detector ``k0``.  This strips out the amplitude scaling that
inclination, sky position and polarisation angle impose through the antenna
pattern -- exactly the ``luminosity_distance`` <-> ``theta_jn`` correlation
that dominates a single-site triangular-detector posterior (``corr = 0.998``
on the ET-Delta live points, reduced to ``0.085`` by this coordinate; see
``xg_inference.replay_diagnostics.effective_distance_experiment``).

The geometry (``R_k``, choosing ``k0``) lives in :mod:`nessai_gw._effective_distance`
and is reused here unchanged; this module only wraps it as a
:class:`~nessai.reparameterisations.Reparameterisation`.  See that module's
docstring for why ``R_k0`` must be built on the *real* detector tensors (not
the idealised triangle), why ``k0 = argmax_k |R_k(fiducial)|`` is the right way
to pick the reference detector for the co-located ET-EMR sub-interferometers,
and why the coordinate is invariant under the group actions.

With ``response="network"`` the amplitude is the network's,
``sqrt(mean_k |R_k|**2)``, rather than the reference detector's ``|R_k0|``
(equal weights: for detectors sharing a PSD it is the network SNR's antenna
factor).  ``|R_k0|`` has zeros, and live points that come near them (along
the sky ring of two separated detectors) give the chirp distance a long tail
(skew ~6, kurtosis ~70 on 2L live points); the network's vanishes only
where every detector's does.  Each ``|R_k|`` is group-invariant, so the
network's is too.
"""

from __future__ import annotations

import inspect

import numpy as np
from nessai.reparameterisations import Reparameterisation

from .. import nessai_logger
from .._effective_distance import dominant_detector, response_R
from .._geometry import greenwich_mean_sidereal_time

logger = nessai_logger.getChild(__name__)


class ChirpDistanceReparameterisation(Reparameterisation):
    """``luminosity_distance -> chirp_distance`` (Roulet et al. 2022, Eq. 18).

    Parameters
    ----------
    parameters : str or list
        Must be ``luminosity_distance`` (or a single-element list containing
        it).
    prior_bounds : optional
        Accepted for registry compatibility; unused (this is a residual-style
        map like :class:`~nessai_gw.reparameterisations.PolarisationEllipseReparameterisation`,
        not a rescaling to a bounded prime range -- the group-mixture wrapper
        standardises the prime coordinate regardless).
    tensors : array_like
        ``(n_det, 3, 3)`` (or a single ``(3, 3)``) Earth-fixed detector
        tensors, e.g. :func:`nessai_gw.group_mixture.detector_tensors` or
        :data:`nessai_gw.group_mixture.ET_EMR_DETECTOR_TENSORS`.  These must be
        the real tensors: :func:`nessai_gw._ellipse.ideal_triangle_tensors`
        does not know the arms' in-plane orientation, which ``|R_k0|`` of a
        single sub-detector depends on.
    gmst, reference_time : float, optional
        Greenwich mean sidereal time (rad), or the geocentric GPS time it is
        computed from.  Exactly one is needed.
    fiducial : mapping, optional
        ``ra``, ``dec``, ``psi``, ``theta_jn`` of a reference signal (typically
        the injection or the maximum-likelihood point), used once at
        construction to pick the reference detector ``k0 = argmax_k |R_k|``.
        Required unless ``k0`` is given directly.
    k0 : int, optional
        The reference detector index directly, bypassing ``fiducial``.
    chirp_mass, theta_jn, ra, dec, psi : str, optional
        Names of the parameters ``R_k0`` depends on (defaults match the
        standard ``xg_inference`` parameter names).
    response : {"loudest", "network"}, optional
        The amplitude the distance is divided by: the reference detector's
        ``|R_k0|`` (``"loudest"``, the default) or the network's
        ``sqrt(mean_k |R_k|**2)`` (``"network"``).
    """

    one_to_one = False
    #: The amplitudes of ``response``.
    RESPONSES = ("loudest", "network")

    def __init__(
        self,
        parameters=None,
        prior_bounds=None,
        tensors=None,
        gmst=None,
        reference_time=None,
        fiducial=None,
        k0=None,
        chirp_mass="chirp_mass",
        theta_jn="theta_jn",
        ra="ra",
        dec="dec",
        psi="psi",
        prior=None,
        rng=None,
        response="loudest",
        log=False,
        **kwargs,
    ):
        parent_params = inspect.signature(
            Reparameterisation.__init__
        ).parameters
        call = dict(parameters=parameters, prior_bounds=prior_bounds)
        if "rng" in parent_params:
            call["rng"] = rng
        for key, value in kwargs.items():
            if key in parent_params:
                call[key] = value
        super().__init__(**call)

        if self.parameters != ["luminosity_distance"]:
            raise RuntimeError(
                "ChirpDistanceReparameterisation must act on "
                f"'luminosity_distance'; got {self.parameters}"
            )

        if tensors is None:
            raise ValueError(
                "ChirpDistanceReparameterisation requires the detector "
                "`tensors`."
            )
        tensors = np.asarray(tensors, dtype=float)
        if tensors.ndim == 2:
            tensors = tensors[None]
        if tensors.ndim != 3 or tensors.shape[1:] != (3, 3):
            raise ValueError(
                "`tensors` must have shape (n_det, 3, 3) or (3, 3); got "
                f"{tensors.shape}"
            )
        if (gmst is None) == (reference_time is None):
            raise ValueError(
                "ChirpDistanceReparameterisation requires exactly one of "
                "`gmst` and `reference_time`."
            )
        if gmst is None:
            gmst = greenwich_mean_sidereal_time(reference_time)
        self.tensors = tensors
        self.gmst = float(gmst)

        if k0 is None:
            if fiducial is None:
                raise ValueError(
                    "ChirpDistanceReparameterisation requires either `k0` "
                    "or `fiducial` (ra, dec, psi, theta_jn of a reference "
                    "signal) to pick the reference detector."
                )
            missing = {"ra", "dec", "psi", "theta_jn"} - set(fiducial)
            if missing:
                raise ValueError(f"`fiducial` is missing {sorted(missing)}.")
            k0, _ = dominant_detector(
                self.tensors,
                fiducial["ra"],
                fiducial["dec"],
                fiducial["psi"],
                fiducial["theta_jn"],
                self.gmst,
            )
        self.k0 = int(k0)
        if not 0 <= self.k0 < len(self.tensors):
            raise ValueError(
                f"k0={self.k0} is out of range for {len(self.tensors)} "
                "detector tensors."
            )
        if response not in self.RESPONSES:
            raise ValueError(
                f"response must be one of {self.RESPONSES}; got {response!r}"
            )
        self.response = response
        self.log = bool(log)
        logger.info(
            "ChirpDistanceReparameterisation: %s",
            f"reference detector k0={self.k0}" if response == "loudest"
            else f"network response of {len(self.tensors)} detectors",
        )
        if self.log:
            logger.info("ChirpDistanceReparameterisation: log chirp distance")

        self._chirp_mass = chirp_mass
        self._theta_jn = theta_jn
        self._ra = ra
        self._dec = dec
        self._psi = psi
        self.requires = [chirp_mass, theta_jn, ra, dec, psi]

        self.prime_parameters = ["chirp_distance"]
        if hasattr(self, "output_parameters"):
            self.output_parameters = ["chirp_distance"]
        if hasattr(self, "inverse_input_parameters"):
            self.inverse_input_parameters = list(
                dict.fromkeys(
                    list(self.inverse_input_parameters or []) + self.requires
                )
            )

    # ------------------------------------------------------------------
    def set_gmst(self, gmst):
        """Evaluate the response at the Earth's orientation ``gmst`` (a
        moved reference epoch) instead of at the merger's."""
        self.gmst = float(gmst)

    def _abs_r(self, x, gmst=None):
        r = response_R(
            self.tensors,
            x[self._ra],
            x[self._dec],
            x[self._psi],
            x[self._theta_jn],
            self.gmst if gmst is None else gmst,
        )
        if self.response == "network":
            return np.sqrt(np.mean(np.abs(r) ** 2, axis=-1))
        return np.abs(r[..., self.k0])

    def log_spread(self, x, gmsts):
        """Standard deviation over ``x`` of the log chirp distance with the
        response at each of ``gmsts``: how well that epoch's coordinate
        strips the antenna pattern from the measured amplitude."""
        log_m = (5.0 / 6.0) * np.log(np.asarray(x[self._chirp_mass], float))
        log_d = np.log(np.asarray(x["luminosity_distance"], float))
        out = np.empty(len(gmsts))
        for i, g in enumerate(gmsts):
            with np.errstate(divide="ignore", invalid="ignore"):
                v = log_d - log_m - np.log(self._abs_r(x, gmst=g))
            v = v[np.isfinite(v)]
            out[i] = np.std(v) if len(v) > 1 else np.inf
        return out

    def reparameterise(self, x, x_prime, log_j, **kwargs):
        c = x[self._chirp_mass] ** (5.0 / 6.0) * self._abs_r(x)
        y = x["luminosity_distance"] / c
        if getattr(self, "log", False):
            # ln y: d ln y / d d_L = 1 / d_L
            with np.errstate(divide="ignore", invalid="ignore"):
                x_prime[self.prime_parameters[0]] = np.log(y)
                return x, x_prime, log_j - np.log(x["luminosity_distance"])
        x_prime[self.prime_parameters[0]] = y
        log_j = log_j - np.log(c)
        return x, x_prime, log_j

    def inverse_reparameterise(self, x, x_prime, log_j, **kwargs):
        # NaN for flow draws with chirp mass < 0, which the prior-bounds
        # check rejects
        with np.errstate(invalid="ignore"):
            c = x[self._chirp_mass] ** (5.0 / 6.0) * self._abs_r(x)
        if getattr(self, "log", False):
            with np.errstate(invalid="ignore", over="ignore"):
                distance = np.exp(x_prime[self.prime_parameters[0]]) * c
                x["luminosity_distance"] = distance
                return x, x_prime, log_j + np.log(distance)
        distance = x_prime[self.prime_parameters[0]] * c
        x["luminosity_distance"] = distance
        return x, x_prime, log_j + np.log(c)

    def __setstate__(self, state):
        # checkpoints pickled before the network response
        state.setdefault("response", "loudest")
        state.setdefault("log", False)
        self.__dict__.update(state)
