"""Tests for :class:`DetectorCenterTimeReparameterisation`."""

import warnings

import numpy as np
import pytest
from nessai.livepoint import dict_to_live_points, empty_structured_array

from nessai_gw._geometry import geocenter_time_delay, greenwich_mean_sidereal_time
from nessai_gw.group_mixture import ET_EMR_VERTEX
from nessai_gw.reparameterisations import DetectorCenterTimeReparameterisation

REFERENCE_TIME = 1187008882.4
SCALE = 5e-3


class TestDetectorCenterTime:
    prior_bounds = {"geocent_time": [REFERENCE_TIME - 0.1, REFERENCE_TIME + 0.1]}

    def _reparam(self, scale=SCALE):
        return DetectorCenterTimeReparameterisation(
            parameters="geocent_time",
            prior_bounds=self.prior_bounds,
            vertex=ET_EMR_VERTEX,
            reference_time=REFERENCE_TIME,
            scale=scale,
        )

    def test_init(self):
        reparam = self._reparam()
        assert reparam.prime_parameters == ["t_det"]
        assert reparam.requires == ["ra", "dec"]
        assert reparam.scale == SCALE

    def test_requires_vertex_and_reference_time(self):
        with pytest.raises(ValueError, match="requires `vertex`"):
            DetectorCenterTimeReparameterisation(
                parameters="geocent_time", prior_bounds=self.prior_bounds
            )

    def test_must_act_on_geocent_time(self):
        with pytest.raises(RuntimeError, match="must act on"):
            DetectorCenterTimeReparameterisation(
                parameters="ra",
                prior_bounds={"ra": [0.0, 2 * np.pi]},
                vertex=ET_EMR_VERTEX,
                reference_time=REFERENCE_TIME,
            )

    def _points(self, n, rng):
        ra = rng.uniform(0, 2 * np.pi, n)
        dec = np.arcsin(rng.uniform(-1, 1, n))
        gt = REFERENCE_TIME + rng.uniform(-0.05, 0.05, n)
        return ra, dec, gt

    def test_reparameterise_values(self):
        reparam = self._reparam()
        rng = np.random.default_rng(1)
        n = 25
        ra, dec, gt = self._points(n, rng)
        x = dict_to_live_points(
            {"geocent_time": gt, "ra": ra, "dec": dec}
        )
        x_prime = empty_structured_array(n, names=["t_det", "ra", "dec"])
        x_prime["ra"] = ra
        x_prime["dec"] = dec
        log_j = np.zeros(n)
        _, x_prime, log_j = reparam.reparameterise(x, x_prime, log_j)

        gmst = greenwich_mean_sidereal_time(REFERENCE_TIME)
        delay = geocenter_time_delay(ET_EMR_VERTEX, gmst, ra, dec)
        # epoch subtracted first: gt + delay would round onto the ~0.24 us
        # float64 grid of GPS times
        want = ((gt - REFERENCE_TIME) + delay) / SCALE
        np.testing.assert_allclose(x_prime["t_det"], want, atol=1e-9)
        np.testing.assert_allclose(log_j, -np.log(SCALE), atol=1e-12)

    @pytest.mark.integration_test
    def test_invertible(self):
        reparam = self._reparam()
        rng = np.random.default_rng(2)
        n = 50
        ra, dec, gt = self._points(n, rng)
        x = dict_to_live_points({"geocent_time": gt, "ra": ra, "dec": dec})
        names = ["t_det", "ra", "dec"]
        x_prime = empty_structured_array(n, names=names)
        x_prime["ra"] = ra
        x_prime["dec"] = dec
        log_j = np.zeros(n)

        x_f, x_prime_f, log_j_f = reparam.reparameterise(
            x.copy(), x_prime.copy(), log_j.copy()
        )
        np.testing.assert_array_equal(x_f["geocent_time"], gt)

        x_in = x_f.copy()
        x_in["geocent_time"] = np.nan
        x_i, _, log_j_i = reparam.inverse_reparameterise(
            x_in, x_prime_f.copy(), log_j_f.copy()
        )
        np.testing.assert_allclose(x_i["geocent_time"], gt, rtol=1e-12)
        np.testing.assert_allclose(log_j_i, 0.0, atol=1e-10)

    def test_reflection_shifts_geocent_time_by_delay_change(self):
        """When a group reflection moves (ra, dec), holding t_det fixed
        reconstructs geocent_time shifted by delay(n) - delay(n')."""
        reparam = self._reparam()
        rng = np.random.default_rng(3)
        n = 30
        ra, dec, gt = self._points(n, rng)
        gmst = greenwich_mean_sidereal_time(REFERENCE_TIME)

        # forward to t_det
        x = dict_to_live_points({"geocent_time": gt, "ra": ra, "dec": dec})
        x_prime = empty_structured_array(n, names=["t_det", "ra", "dec"])
        x_prime["ra"] = ra
        x_prime["dec"] = dec
        _, x_prime, _ = reparam.reparameterise(x, x_prime, np.zeros(n))

        # a "reflection" of the sky direction (arbitrary here): dec -> -dec
        ra2, dec2 = ra, -dec
        x_in = empty_structured_array(
            n, names=["geocent_time", "ra", "dec"]
        )
        x_in["ra"] = ra2
        x_in["dec"] = dec2
        x_in["geocent_time"] = np.nan
        x_i, _, _ = reparam.inverse_reparameterise(
            x_in, x_prime.copy(), np.zeros(n)
        )

        d0 = geocenter_time_delay(ET_EMR_VERTEX, gmst, ra, dec)
        d1 = geocenter_time_delay(ET_EMR_VERTEX, gmst, ra2, dec2)
        np.testing.assert_allclose(
            x_i["geocent_time"], gt + d0 - d1, rtol=1e-12
        )



class TestDetectorCenterTimeOffset:
    """The time as ``geocent_time_offset`` from a fixed origin, which the
    inverse pass does not round onto the ~0.24 us grid of GPS times."""

    def _reparam(self, time_origin=None):
        return DetectorCenterTimeReparameterisation(
            parameters="geocent_time_offset",
            prior_bounds={"geocent_time_offset": [-0.1, 0.1]},
            vertex=ET_EMR_VERTEX,
            reference_time=REFERENCE_TIME,
            time_origin=time_origin,
            scale=SCALE,
        )

    def _round_trip(self, reparam, name, values, ra, dec):
        n = len(values)
        x = dict_to_live_points({name: values, "ra": ra, "dec": dec})
        x_prime = empty_structured_array(n, names=["t_det", "ra", "dec"])
        x_prime["ra"], x_prime["dec"] = ra, dec
        _, x_prime, _ = reparam.reparameterise(x, x_prime, np.zeros(n))
        x_in = x.copy()
        x_in[name] = np.nan
        x_i, _, log_j = reparam.inverse_reparameterise(
            x_in, x_prime.copy(), np.zeros(n)
        )
        return x_prime["t_det"], x_i[name], log_j

    def test_matches_geocent_time(self):
        rng = np.random.default_rng(4)
        n = 25
        ra = rng.uniform(0, 2 * np.pi, n)
        dec = np.arcsin(rng.uniform(-1, 1, n))
        offset = rng.uniform(-0.05, 0.05, n)
        t_det, _, _ = self._round_trip(
            self._reparam(), "geocent_time_offset", offset, ra, dec
        )
        t_det_gps, _, _ = self._round_trip(
            TestDetectorCenterTime()._reparam(), "geocent_time",
            REFERENCE_TIME + offset, ra, dec,
        )
        # up to the rounding of REFERENCE_TIME + offset
        np.testing.assert_allclose(t_det, t_det_gps, atol=2.5e-7 / SCALE)
        # an origin other than the reference time only shifts the coordinate
        t_det_shifted, _, _ = self._round_trip(
            self._reparam(time_origin=REFERENCE_TIME + 0.25),
            "geocent_time_offset", offset - 0.25, ra, dec,
        )
        np.testing.assert_allclose(t_det_shifted, t_det, atol=1e-12)

    def test_resolves_offsets_below_the_spacing_of_gps_times(self):
        n = 4
        ra, dec = np.full(n, 1.0), np.full(n, 0.3)
        offsets = 1e-3 + 5e-8 * np.arange(n)
        t_det, back, _ = self._round_trip(
            self._reparam(), "geocent_time_offset", offsets, ra, dec
        )
        np.testing.assert_allclose(np.diff(t_det) * SCALE, 5e-8, rtol=1e-6)
        np.testing.assert_allclose(back, offsets, rtol=0, atol=1e-15)
        # as GPS times, the inverse pass rounds them together
        _, back_gps, _ = self._round_trip(
            TestDetectorCenterTime()._reparam(), "geocent_time",
            REFERENCE_TIME + offsets, ra, dec,
        )
        assert len(np.unique(back_gps)) < n

    def test_group_reparameterisations_use_the_offset(self):
        from nessai_gw.group_mixture import triangular_group_reparameterisations

        names = ["chirp_mass", "mass_ratio", "luminosity_distance", "theta_jn",
                 "ra", "dec", "psi", "phase", "geocent_time_offset"]
        reps = triangular_group_reparameterisations(names, REFERENCE_TIME)
        assert "geocent_time" not in reps
        assert (reps["geocent_time_offset"]["reparameterisation"]
                == "detector-center-time")


# --- time at a reference frequency -------------------------------------------

from nessai_gw.reparameterisations.mass import doppler_factor  # noqa: E402
from nessai_gw.reparameterisations.time import (  # noqa: E402
    _SOLAR_MASS_TIME,
    pn_time_to_merger,
)

#: roughly the Earth's orbital velocity over c
DOPPLER = np.array([5.6e-5, 7.4e-5, 3.2e-5])
INTRINSIC = ("chirp_mass", "mass_ratio", "chi_1", "chi_2")


def _full_points(n, seed, t_spread=0.02):
    rng = np.random.default_rng(seed)
    x = dict_to_live_points({
        "chirp_mass": rng.uniform(1.1835, 1.1840, n),
        "mass_ratio": rng.uniform(0.6, 1.0, n),
        "chi_1": rng.uniform(-0.05, 0.05, n),
        "chi_2": rng.uniform(-0.05, 0.05, n),
        "ra": rng.uniform(0, 2 * np.pi, n),
        "dec": np.arcsin(rng.uniform(-1, 1, n)),
        "geocent_time": REFERENCE_TIME + rng.uniform(-t_spread, t_spread, n),
    })
    return x


def _ref_reparam(reference_frequency=20.0, doppler_vector=None, **kwargs):
    return DetectorCenterTimeReparameterisation(
        parameters="geocent_time",
        prior_bounds={"geocent_time": [REFERENCE_TIME - 0.1, REFERENCE_TIME + 0.1]},
        vertex=ET_EMR_VERTEX,
        reference_time=REFERENCE_TIME,
        reference_frequency=reference_frequency,
        doppler_vector=doppler_vector,
        **kwargs,
    )


def _forward(reparam, x):
    x_prime = empty_structured_array(len(x), names=["t_det"])
    return reparam.reparameterise(x.copy(), x_prime, np.zeros(len(x)))


def test_pn_time_to_merger_newtonian_limit():
    """At low frequency the 2PN time tends to the Newtonian chirp time."""
    mc, f = 1.1838, 4.0
    newtonian = 5 / 256 * (np.pi * f) ** (-8 / 3) * (mc * _SOLAR_MASS_TIME) ** (-5 / 3)
    tau = pn_time_to_merger(mc, 0.9, 0.0, 0.0, f)
    assert tau == pytest.approx(newtonian, rel=0.01)
    assert tau > newtonian  # the 1PN correction lengthens the inspiral
    # roughly 2.8 min from 20 Hz for a GW170817-like binary
    assert pn_time_to_merger(mc, 0.9, 0.0, 0.0, 20.0) == pytest.approx(169, rel=0.02)


def test_reference_frequency_init():
    reparam = _ref_reparam(doppler_vector=DOPPLER)
    assert reparam.prime_parameters == ["t_det"]
    assert reparam.requires == ["ra", "dec", *INTRINSIC]
    if hasattr(reparam, "inverse_input_parameters"):  # nessai >= 0.16
        assert set(INTRINSIC) <= set(reparam.inverse_input_parameters)
    assert reparam.reference_frequency == 20.0
    assert not reparam.adaptive
    no_spin = _ref_reparam(spins=None)
    assert no_spin.requires == ["ra", "dec", "chirp_mass", "mass_ratio"]
    adaptive = _ref_reparam("adaptive", frequency_range=(10.0, 40.0))
    assert adaptive.adaptive
    assert adaptive.reference_frequency == pytest.approx(20.0)


@pytest.mark.parametrize("kwargs", [
    dict(reference_frequency=-1.0),
    dict(frequency_range=(30.0, 10.0)),
    dict(doppler_vector=[1e-4, 0.0]),
    dict(spins=("chi_1",)),
])
def test_reference_frequency_init_errors(kwargs):
    kwargs = {"reference_frequency": 20.0, **kwargs}
    with pytest.raises(ValueError):
        _ref_reparam(**kwargs)


@pytest.mark.parametrize("doppler_vector", [None, DOPPLER])
def test_reference_frequency_round_trip(doppler_vector):
    reparam = _ref_reparam(doppler_vector=doppler_vector)
    x = _full_points(200, 4)
    _, x_prime, log_j = _forward(reparam, x)
    np.testing.assert_allclose(log_j, -np.log(SCALE))

    x_in = x.copy()
    x_in["geocent_time"] = np.nan
    x_out, _, log_j_out = reparam.inverse_reparameterise(
        x_in, x_prime.copy(), log_j.copy()
    )
    np.testing.assert_allclose(
        x_out["geocent_time"] - REFERENCE_TIME,
        x["geocent_time"] - REFERENCE_TIME, atol=1e-12,
    )
    np.testing.assert_allclose(log_j_out, 0.0, atol=1e-10)


def test_inverse_is_quiet_outside_the_prior():
    """Flow draws with chirp mass < 0 or q <= 0 give NaN without warnings
    (the prior-bounds check on the masses rejects them)."""
    reparam = _ref_reparam(doppler_vector=DOPPLER)
    x = _full_points(4, 6)
    _, x_prime, log_j = _forward(reparam, x)
    x["chirp_mass"][0] = -1.0
    x["mass_ratio"][1] = 0.0
    x["mass_ratio"][2] = -1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x_out, _, _ = reparam.inverse_reparameterise(x, x_prime, log_j)
    assert np.isnan(x_out["geocent_time"][:3]).all()
    assert np.isfinite(x_out["geocent_time"][3])


def test_reference_frequency_is_merger_time_minus_tau():
    plain = _ref_reparam(reference_frequency=None)
    shifted = _ref_reparam(doppler_vector=DOPPLER)
    x = _full_points(50, 5)
    _, merger, _ = _forward(plain, x)
    _, at_f, _ = _forward(shifted, x)
    mc_earth = x["chirp_mass"] * doppler_factor(x["ra"], x["dec"], DOPPLER)
    tau = pn_time_to_merger(mc_earth, x["mass_ratio"], x["chi_1"], x["chi_2"], 20.0)
    np.testing.assert_allclose(
        (merger["t_det"] - at_f["t_det"]) * SCALE,
        tau - shifted._tau_ref, atol=1e-9,
    )
    # tau_ref is set once, from the first batch, and keeps the coordinate
    # near zero
    assert shifted._tau_ref == pytest.approx(np.median(tau))
    assert abs(np.median(at_f["t_det"])) < 20


def test_coordinate_depends_on_the_earth_frame_chirp_mass_only():
    """With the Doppler vector, two points with the same Earth-frame chirp
    mass (and t_det, q, spins) have the same coordinate whatever the sky:
    the coordinate stays invariant under the group, like t_det."""
    reparam = _ref_reparam(doppler_vector=DOPPLER)
    plain = _ref_reparam(reference_frequency=None)
    x = _full_points(40, 6)
    y = x.copy()
    y["ra"] = np.mod(x["ra"] + 2.0, 2 * np.pi)
    y["dec"] = -x["dec"]
    y["chirp_mass"] = x["chirp_mass"] * (
        doppler_factor(x["ra"], x["dec"], DOPPLER)
        / doppler_factor(y["ra"], y["dec"], DOPPLER)
    )
    # same t_det: move geocent_time by the change in delay
    _, tx, _ = _forward(plain, x)
    _, ty, _ = _forward(plain, y)
    y["geocent_time"] = y["geocent_time"] + (tx["t_det"] - ty["t_det"]) * SCALE
    _, fx, _ = _forward(reparam, x)
    _, fy, _ = _forward(reparam, y)
    # GPS times near 1e9 s resolve ~0.24 us = 5e-5 in prime units
    np.testing.assert_allclose(fx["t_det"], fy["t_det"], atol=1e-4)


def test_adaptive_update_finds_the_frequency_of_least_spread():
    """Points whose arrival time at 25 Hz is the same up to 0.1 ms: the
    adaptive update must land near 25 Hz and recentre tau_ref."""
    f_true = 25.0
    reparam = _ref_reparam("adaptive", doppler_vector=DOPPLER,
                           frequency_range=(8.0, 300.0))
    plain = _ref_reparam(reference_frequency=None)
    x = _full_points(2000, 7)
    mc_earth = x["chirp_mass"] * doppler_factor(x["ra"], x["dec"], DOPPLER)
    tau = pn_time_to_merger(mc_earth, x["mass_ratio"], x["chi_1"], x["chi_2"], f_true)
    rng = np.random.default_rng(8)
    target = tau - np.median(tau) + rng.normal(0, 1e-4, len(x))
    _, t_det, _ = _forward(plain, x)
    x["geocent_time"] = x["geocent_time"] + (target - t_det["t_det"] * SCALE)

    reparam.update(x)
    assert reparam.reference_frequency == pytest.approx(f_true, rel=0.05)
    _, at_f, _ = _forward(reparam, x)
    assert np.std(at_f["t_det"]) * SCALE < 2e-4
    assert np.std(t_det["t_det"]) * SCALE > 1e-3  # the merger time is spread


def test_old_pickles_load_as_merger_time():
    import pickle

    reparam = _reparam_for_pickle()
    state = reparam.__dict__.copy()
    for key in ("reference_frequency", "adaptive", "frequency_range",
                "doppler_vector", "_chirp_mass", "_mass_ratio", "_spins",
                "_tau_ref"):
        state.pop(key)
    old = DetectorCenterTimeReparameterisation.__new__(
        DetectorCenterTimeReparameterisation
    )
    old.__dict__.update(state)
    loaded = pickle.loads(pickle.dumps(old))
    assert loaded.reference_frequency is None
    x = _full_points(10, 9)
    _, a, _ = _forward(loaded, x)
    _, b, _ = _forward(reparam, x)
    np.testing.assert_array_equal(a["t_det"], b["t_det"])


def _reparam_for_pickle():
    return _ref_reparam(reference_frequency=None)


@pytest.mark.integration_test
def test_reference_frequency_through_gw_flow_proposal():
    """The real ``CombinedReparameterisation`` built from the triangular
    wiring accepts the order (its inverse reads the masses and spins) and
    round-trips."""
    from nessai.model import Model

    from nessai_gw.group_mixture import triangular_group_reparameterisations
    from nessai_gw.proposals import GWFlowProposal

    names = ["chirp_mass", "mass_ratio", "chi_1", "chi_2", "ra", "dec",
             "theta_jn", "psi", "phase", "geocent_time"]
    bounds = {
        "chirp_mass": (1.18, 1.19), "mass_ratio": (0.5, 1.0),
        "chi_1": (-0.05, 0.05), "chi_2": (-0.05, 0.05),
        "ra": (0.0, 2 * np.pi), "dec": (-np.pi / 2, np.pi / 2),
        "theta_jn": (0.0, np.pi), "psi": (0.0, np.pi), "phase": (0.0, 2 * np.pi),
        "geocent_time": (REFERENCE_TIME - 0.1, REFERENCE_TIME + 0.1),
    }

    class _Model(Model):
        def __init__(self):
            self.names = list(names)
            self.bounds = {k: np.asarray(v, dtype=float) for k, v in bounds.items()}

        def log_prior(self, x):
            return np.zeros(len(np.atleast_1d(x)))

        def log_likelihood(self, x):
            return np.zeros(len(np.atleast_1d(x)))

    reps = triangular_group_reparameterisations(
        names, REFERENCE_TIME, vertex=ET_EMR_VERTEX, effective_spin=True,
        doppler_vector=DOPPLER, time_reference_frequency="adaptive",
    )
    assert list(reps)[0] == "geocent_time"
    proposal = GWFlowProposal(_Model(), poolsize=100, reparameterisations=reps,
                              fallback_reparameterisation="zscore")
    proposal.set_rescaling()
    assert "t_det" in proposal.prime_parameters

    rng = np.random.default_rng(10)
    n = 300
    x = _full_points(n, 11)
    x_full = empty_structured_array(n, names=names)
    for name in names:
        x_full[name] = (x[name] if name in x.dtype.names
                        else rng.uniform(*bounds[name], n))
    proposal.check_state(x_full)        # the adaptive update, as before training
    (time_reparam,) = [
        r for r in proposal._reparameterisation.values()
        if isinstance(r, DetectorCenterTimeReparameterisation)
    ]
    assert time_reparam.reference_frequency != pytest.approx(np.sqrt(8 * 300))
    x_prime, log_j = proposal.rescale(x_full.copy())
    x_back, log_j_back = proposal.inverse_rescale(x_prime)
    # boundary inversion of the mass ratio may append mirror copies in
    # blocks of n rows, each of which maps back to the same point
    for k in range(len(x_prime) // n):
        rows = slice(k * n, (k + 1) * n)
        np.testing.assert_allclose(
            x_back["geocent_time"][rows] - REFERENCE_TIME,
            x_full["geocent_time"] - REFERENCE_TIME, atol=1e-10,
        )
    np.testing.assert_allclose(log_j + log_j_back, 0.0, atol=1e-8)


def test_triangular_wiring_time_reference_frequency():
    from nessai_gw.group_mixture import triangular_group_reparameterisations

    names = ["chirp_mass", "mass_ratio", "chi_1", "chi_2", "ra", "dec",
             "theta_jn", "psi", "phase", "geocent_time"]
    reps = triangular_group_reparameterisations(
        names, REFERENCE_TIME, effective_spin=True, doppler_vector=DOPPLER,
        time_reference_frequency=20,
    )
    entry = reps["geocent_time"]
    assert list(reps)[0] == "geocent_time"
    assert entry["reference_frequency"] == 20.0
    assert entry["spins"] == ["chi_1", "chi_2"]
    np.testing.assert_array_equal(entry["doppler_vector"], DOPPLER)
    default = triangular_group_reparameterisations(names, REFERENCE_TIME)
    assert "reference_frequency" not in default["geocent_time"]
    with pytest.raises(ValueError, match="time_reference_frequency needs"):
        triangular_group_reparameterisations(
            [n for n in names if n != "mass_ratio"], REFERENCE_TIME,
            time_reference_frequency="adaptive",
        )


# --- the waveform's own time to merger -----------------------------------------

def _fake_waveform_time(params, frequencies):
    """A stand-in for the waveform: 2PN plus a tidal merger shift (larger
    deformabilities merge earlier) and a small spin term, smooth in the
    parameters."""
    f = np.atleast_1d(frequencies)
    tau = np.stack([
        pn_time_to_merger(params["chirp_mass"], params["mass_ratio"],
                          params["chi_1"], params["chi_2"], fi)
        for fi in f
    ], axis=1)
    shift = (-4e-6 * (params["lambda_1"] + params["lambda_2"])
             + 0.02 * params["chi_1"] ** 2)
    return tau + shift[:, None]


def _tidal_points(n, seed):
    x = _full_points(n, seed)
    rng = np.random.default_rng(seed + 100)
    values = {name: x[name] for name in
              ("chirp_mass", "mass_ratio", "chi_1", "chi_2", "ra", "dec",
               "geocent_time")}
    values["lambda_1"] = rng.uniform(0, 2000, n)
    values["lambda_2"] = rng.uniform(0, 2000, n)
    return dict_to_live_points(values)


def test_waveform_correction_is_fitted_at_update():
    reparam = _ref_reparam(25.0, doppler_vector=DOPPLER,
                           time_to_merger=_fake_waveform_time)
    assert {"lambda_1", "lambda_2"} <= set(reparam.requires)
    x = _tidal_points(1500, 12)
    reparam.update(x)
    assert reparam._correction is not None
    params = reparam._params(x)
    want = _fake_waveform_time(params, 25.0)[:, 0]
    np.testing.assert_allclose(reparam._tau(x), want, atol=1e-7)


def test_waveform_time_needs_a_reference_frequency():
    with pytest.raises(ValueError, match="needs a `reference_frequency`"):
        _ref_reparam(None, time_to_merger=_fake_waveform_time)


def test_waveform_adaptive_frequency_and_round_trip():
    """Arrival times equal at 30 Hz by the waveform's clock (which has the
    tidal merger shift): the adaptive update finds 30 Hz, removes the spread
    and the map stays exactly invertible."""
    f_true = 30.0
    reparam = _ref_reparam("adaptive", doppler_vector=DOPPLER,
                           time_to_merger=_fake_waveform_time)
    plain = _ref_reparam(reference_frequency=None)
    x = _tidal_points(2000, 13)
    tau = _fake_waveform_time(reparam._params(x), f_true)[:, 0]
    rng = np.random.default_rng(14)
    target = tau - np.median(tau) + rng.normal(0, 1e-4, len(x))
    _, t_det, _ = _forward(plain, x)
    x["geocent_time"] = x["geocent_time"] + (target - t_det["t_det"] * SCALE)

    reparam.update(x)
    assert reparam.reference_frequency == pytest.approx(f_true, rel=0.05)
    _, at_f, log_j = _forward(reparam, x)
    assert np.std(at_f["t_det"]) * SCALE < 2e-4

    x_in = x.copy()
    x_in["geocent_time"] = np.nan
    x_out, _, _ = reparam.inverse_reparameterise(x_in, at_f.copy(), log_j.copy())
    np.testing.assert_allclose(x_out["geocent_time"] - REFERENCE_TIME,
                               x["geocent_time"] - REFERENCE_TIME, atol=1e-12)


def test_waveform_function_pickles_by_name_and_is_optional():
    import pickle

    reparam = _ref_reparam(25.0, time_to_merger=pn_time_to_merger)
    state = reparam.__getstate__()
    assert state["_time_to_merger"] == (
        "nessai_gw.reparameterisations.time:pn_time_to_merger"
    )
    assert state["_time_to_merger_fn"] is None

    x = _tidal_points(500, 15)
    fitted = _ref_reparam(25.0, time_to_merger=_fake_waveform_time)
    fitted.update(x)
    fitted._time_to_merger = "no_such_module:time"   # e.g. a monitor's venv
    loaded = pickle.loads(pickle.dumps(fitted.__getstate__()))
    restored = DetectorCenterTimeReparameterisation.__new__(
        DetectorCenterTimeReparameterisation)
    restored.__setstate__(loaded)
    # the fitted correction travels with the checkpoint
    np.testing.assert_allclose(restored._tau(x), fitted._tau(x))
    assert restored._waveform() is None   # warns, keeps the last correction
    np.testing.assert_allclose(restored._tau(x), fitted._tau(x))


def test_triangular_wiring_time_to_merger():
    from nessai_gw.group_mixture import triangular_group_reparameterisations

    names = ["chirp_mass", "mass_ratio", "chi_1", "chi_2", "lambda_1",
             "lambda_2", "ra", "dec", "theta_jn", "psi", "phase", "geocent_time"]
    reps = triangular_group_reparameterisations(
        names, REFERENCE_TIME, effective_spin=True,
        effective_tidal_deformability=True, doppler_vector=DOPPLER,
        time_reference_frequency="adaptive", time_to_merger="pkg.mod:fn",
    )
    entry = reps["geocent_time"]
    assert entry["time_to_merger"] == "pkg.mod:fn"
    assert entry["tides"] == ["lambda_1", "lambda_2"]
    assert list(reps)[0] == "geocent_time"
    with pytest.raises(ValueError, match="time_to_merger needs"):
        triangular_group_reparameterisations(
            names, REFERENCE_TIME, time_to_merger="pkg.mod:fn")


class TestFixedSky:
    """A sky that is not sampled: the delay at ``fixed_sky``, as at a
    sampled sky of the same (ra, dec)."""

    prior_bounds = {"geocent_time": [REFERENCE_TIME - 0.1, REFERENCE_TIME + 0.1]}
    sky = (3.44616, -0.408084)

    def _reparam(self, fixed_sky=None):
        return DetectorCenterTimeReparameterisation(
            parameters="geocent_time", prior_bounds=self.prior_bounds,
            vertex=ET_EMR_VERTEX, reference_time=REFERENCE_TIME, scale=SCALE,
            fixed_sky=fixed_sky)

    def test_requires_nothing(self):
        assert self._reparam(self.sky).requires == []

    def test_matches_sampled_sky(self):
        rng = np.random.default_rng(2)
        n = 20
        gt = REFERENCE_TIME + rng.uniform(-0.05, 0.05, n)
        ra, dec = np.full(n, self.sky[0]), np.full(n, self.sky[1])
        out = {}
        for fixed in (False, True):
            reparam = self._reparam(self.sky if fixed else None)
            names = ["geocent_time"] + ([] if fixed else ["ra", "dec"])
            x = dict_to_live_points(
                {"geocent_time": gt} | ({} if fixed else {"ra": ra, "dec": dec}))
            x_prime = empty_structured_array(
                n, names=["t_det"] + ([] if fixed else ["ra", "dec"]))
            if not fixed:
                x_prime["ra"], x_prime["dec"] = ra, dec
            _, x_prime, log_j = reparam.reparameterise(x, x_prime, np.zeros(n))
            back = empty_structured_array(n, names=names)
            if not fixed:
                back["ra"], back["dec"] = ra, dec
            back, _, log_j_inv = reparam.inverse_reparameterise(
                back, x_prime, np.zeros(n))
            np.testing.assert_allclose(back["geocent_time"] - REFERENCE_TIME,
                                       gt - REFERENCE_TIME, atol=1e-9)
            out[fixed] = (x_prime["t_det"].copy(), log_j, log_j_inv)
        for a, b in zip(out[False], out[True]):
            np.testing.assert_allclose(a, b, atol=1e-12)

    def test_network_profile_without_sky(self):
        from nessai_gw.group_mixture import triangular_group_reparameterisations
        names = ["chirp_mass", "mass_ratio", "geocent_time", "psi", "phase", "theta_jn"]
        reps = triangular_group_reparameterisations(
            names, REFERENCE_TIME, vertex=ET_EMR_VERTEX, fixed_sky=self.sky)
        assert reps["geocent_time"]["fixed_sky"] == list(self.sky)
        with pytest.raises(ValueError, match="fixed_sky with"):
            triangular_group_reparameterisations(
                names + ["ra", "dec"], REFERENCE_TIME, vertex=ET_EMR_VERTEX,
                fixed_sky=self.sky)


def test_pickled_before_fixed_sky():
    """A reparameterisation pickled before ``fixed_sky`` existed (no
    ``_fixed_sky`` attribute) still evaluates: a resumed run's."""
    reparam = DetectorCenterTimeReparameterisation(
        parameters="geocent_time",
        prior_bounds={"geocent_time": [REFERENCE_TIME - 0.1, REFERENCE_TIME + 0.1]},
        vertex=ET_EMR_VERTEX, reference_time=REFERENCE_TIME, scale=SCALE)
    del reparam.__dict__["_fixed_sky"]
    x = dict_to_live_points({"geocent_time": np.array([REFERENCE_TIME + 0.01]),
                             "ra": np.array([1.0]), "dec": np.array([0.2])})
    want = geocenter_time_delay(ET_EMR_VERTEX, greenwich_mean_sidereal_time(REFERENCE_TIME),
                                1.0, 0.2)
    np.testing.assert_allclose(reparam._delay(x), want)


# --- an exact time at a fixed frequency (pn_reference_frequency) ----------------

def test_pn_reference_frequency_counts_2pn_from_f0():
    """At f0 the shift is zero (the sampled time is exact there); at f it is
    tau_2PN(f) - tau_2PN(f0), up to the recentring tau_ref."""
    f0 = 140.0
    x = _full_points(500, 21)
    exact = _ref_reparam(reference_frequency=f0, pn_reference_frequency=f0)
    plain = _ref_reparam(reference_frequency=None)
    exact.update(x)
    _, a, _ = _forward(exact, x)
    _, b, _ = _forward(plain, x)
    np.testing.assert_allclose(a["t_det"] - np.median(a["t_det"]),
                               b["t_det"] - np.median(b["t_det"]), atol=1e-12)
    low = _ref_reparam(reference_frequency=40.0, pn_reference_frequency=f0)
    low.update(x)
    params = low._params(x)
    tau = (pn_time_to_merger(params["chirp_mass"], params["mass_ratio"],
                             params["chi_1"], params["chi_2"], 40.0)
           - pn_time_to_merger(params["chirp_mass"], params["mass_ratio"],
                               params["chi_1"], params["chi_2"], f0))
    _, c, _ = _forward(low, x)
    np.testing.assert_allclose((b["t_det"] - c["t_det"]) * SCALE,
                               tau - low._tau_ref, rtol=0, atol=1e-12)


def test_pn_reference_frequency_round_trip_and_adaptive():
    """Points exact at f0 (the waveform's time) with a spread in the masses:
    the adaptive search keeps f0 or goes below it, and the map inverts."""
    f0 = 140.0
    reparam = _ref_reparam("adaptive", doppler_vector=DOPPLER,
                           frequency_range=(8.0, 300.0), pn_reference_frequency=f0)
    plain = _ref_reparam(reference_frequency=None)
    x = _full_points(2000, 22)
    mc_earth = x["chirp_mass"] * doppler_factor(x["ra"], x["dec"], DOPPLER)
    # the arrival time at 60 Hz is the same: in the exact-at-f0 coordinate
    # that is t_det = tau(60) - tau(f0) + const
    tau = (pn_time_to_merger(mc_earth, x["mass_ratio"], x["chi_1"], x["chi_2"], 60.0)
           - pn_time_to_merger(mc_earth, x["mass_ratio"], x["chi_1"], x["chi_2"], f0))
    rng = np.random.default_rng(23)
    target = tau - np.median(tau) + rng.normal(0, 1e-5, len(x))
    _, t_det, _ = _forward(plain, x)
    x["geocent_time"] = x["geocent_time"] + (target - t_det["t_det"] * SCALE)
    reparam.update(x)
    assert reparam.reference_frequency == pytest.approx(60.0, rel=0.05)
    x_out, x_prime, log_j = _forward(reparam, x)
    y = x.copy()
    y["geocent_time"] = 0.0
    back, _, log_j_back = reparam.inverse_reparameterise(y, x_prime, np.zeros(len(x)))
    np.testing.assert_allclose(back["geocent_time"], x["geocent_time"], rtol=0, atol=1e-6)


def test_pn_reference_frequency_is_a_candidate_and_old_pickles_lack_it():
    import pickle

    f0 = 140.0
    reparam = _ref_reparam("adaptive", frequency_range=(8.0, 300.0),
                           pn_reference_frequency=f0)
    x = _full_points(400, 24, t_spread=1e-6)  # t_det already exact at f0
    plain = _ref_reparam(reference_frequency=None)
    _, t_det, _ = _forward(plain, x)
    x["geocent_time"] = x["geocent_time"] - t_det["t_det"] * SCALE  # t_det = 0
    reparam.update(x)
    assert reparam.reference_frequency == pytest.approx(f0)
    state = reparam.__dict__.copy()
    state.pop("_pn_reference_frequency")
    old = DetectorCenterTimeReparameterisation.__new__(
        DetectorCenterTimeReparameterisation)
    old.__dict__.update(state)
    assert pickle.loads(pickle.dumps(old))._pn_reference_frequency is None
    with pytest.raises(ValueError, match="positive"):
        _ref_reparam(140.0, pn_reference_frequency=-1.0)


def test_triangular_wiring_pn_reference_frequency():
    from nessai_gw.group_mixture import triangular_group_reparameterisations

    names = ["chirp_mass", "mass_ratio", "chi_1", "chi_2", "ra", "dec",
             "theta_jn", "psi", "phase", "geocent_time"]
    reps = triangular_group_reparameterisations(
        names, REFERENCE_TIME, time_reference_frequency="adaptive",
        time_pn_reference_frequency=140,
    )
    assert reps["geocent_time"]["pn_reference_frequency"] == 140.0
    assert "pn_reference_frequency" not in triangular_group_reparameterisations(
        names, REFERENCE_TIME, time_reference_frequency="adaptive")["geocent_time"]
    with pytest.raises(ValueError, match="needs time_reference_frequency"):
        triangular_group_reparameterisations(
            names, REFERENCE_TIME, time_pn_reference_frequency=140)
