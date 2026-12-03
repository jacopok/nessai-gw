"""nessai_gw.time_reference: the arrival time at a frequency for any
frequency-domain waveform, from the tangent to its 22 mode's phase."""
import inspect

import numpy as np
import pytest

from nessai_gw import time_reference as T

#: s: a TaylorF2-like 22 mode, merging at T0 after its t = 0
T0 = 0.3
#: its Newtonian phase coefficient (chirp mass 1.2 solar)
K = 3 / 128 * (np.pi * 1.2 * 4.925491e-6) ** (-5 / 3)


def h22(f, t0=T0, k=K, phase=0.7):
    f = np.asarray(f, dtype=float)
    return 2.0 * f ** (-7 / 6) * np.exp(1j * (-2 * np.pi * f * t0 - k * f ** (-5 / 3) + phase))


def t22(f, t0=T0, k=K):
    """the exact time at which h22 passes f: -phi'(f) / 2 pi"""
    return t0 - 5 / 3 * k * f ** (-8 / 3) / (2 * np.pi)


@pytest.mark.parametrize("f0", [20.0, 140.0, 400.0])
def test_tangent_is_exact(f0):
    """From 20 Hz (162 s before t = 0) to 400 Hz: the stencil does not wrap."""
    tangent = T.tangent_22(h22, f0, -t22(f0))
    np.testing.assert_allclose(T.time_at(tangent), t22(f0), rtol=0, atol=1e-8)
    assert abs(np.angle(np.exp(1j * (tangent.phase - np.angle(h22(f0)))))) < 1e-10


def test_tangent_tolerates_a_rough_time_scale():
    """The 2PN time may be off by a few: the step still does not wrap."""
    exact = T.time_at(T.tangent_22(h22, 140.0, -t22(140.0)))
    for factor in (0.2, 5.0):
        rough = T.time_at(T.tangent_22(h22, 140.0, -t22(140.0) * factor))
        assert rough == pytest.approx(exact, abs=1e-8)


def test_tangent_batched():
    f0 = np.array([60.0, 140.0, 300.0])
    t0 = np.array([0.1, 0.3, -0.2])[:, None]
    tangent = T.tangent_22(lambda f: h22(f, t0=t0), f0, np.ones(3))
    assert tangent.slope.shape == (3,)
    np.testing.assert_allclose(T.time_at(tangent), t22(f0, t0=t0[:, 0]), atol=1e-8)


def test_tangent_rejects_bad_modes():
    with pytest.raises(ValueError, match="shape"):
        T.tangent_22(lambda f: h22(f)[:-1], 140.0, 1.0)
    with pytest.raises(ValueError, match="vanishes"):
        T.tangent_22(lambda f: 0 * h22(f), 140.0, 1.0)


@pytest.mark.parametrize("offset", [0.0, 0.25])
def test_apply_moves_the_22_to_minus_offset(offset):
    f0 = 140.0
    tangent = T.tangent_22(h22, f0, 1.0)
    moved = lambda f: T.apply_tangent(h22(f), f, tangent, offset)
    assert T.time_at(T.tangent_22(moved, f0, 1.0)) == pytest.approx(-offset, abs=1e-9)
    # a time translation: the amplitude unchanged
    f = np.linspace(30, 500, 50)
    np.testing.assert_allclose(np.abs(moved(f)), np.abs(h22(f)), rtol=1e-14)


def test_apply_with_m_rotates_as_mlgw_bns():
    """m: the 22's phase zero at f0 (offset 0), every mode m/2 times the 22's
    rotation on top of the common time translation."""
    f0 = 140.0
    tangent = T.tangent_22(h22, f0, 1.0)
    f = np.array([f0])
    assert abs(np.angle(T.apply_tangent(h22(f), f, tangent, 0.0, f0, m=2))[0]) < 1e-10
    f = np.linspace(30, 500, 50)
    plain = T.apply_tangent(np.ones_like(f), f, tangent)
    for m in (1, 3, 4):
        rotated = T.apply_tangent(np.ones_like(f), f, tangent, 0.0, f0, m=m)
        rotation = np.angle(rotated / plain)
        assert np.ptp(np.angle(np.exp(1j * (rotation - rotation[0])))) < 1e-9
        c = tangent.phase - tangent.slope * f0
        assert np.angle(np.exp(1j * (rotation[0] + m / 2 * c))) == pytest.approx(0, abs=1e-8)
    with pytest.raises(ValueError, match="reference_frequency"):
        T.apply_tangent(h22(f), f, tangent, m=3)


def test_pn_time_scale():
    tau = T.pn_time_scale(1.45, 1.25, reference_frequency=140.0)
    assert 0.8 < tau < 1.1
    # the masses and their spins in any order
    assert T.pn_time_scale(1.25, 1.45, 0.1, 0.0, 140.0) == pytest.approx(
        T.pn_time_scale(1.45, 1.25, 0.0, 0.1, 140.0))


def toy_t0_k(mass_1, mass_2):
    """the toy's merger time and Newtonian phase coefficient"""
    return 0.01 * (mass_1 + mass_2 - 2.7), 3 / 128 * (
        np.pi * 4.925491e-6 * (mass_1 * mass_2) ** 0.6 / (mass_1 + mass_2) ** 0.2) ** (-5 / 3)


def toy_source(frequency_array, mass_1, mass_2, theta_jn, phase, **kwargs):
    """a 22-only toy, its merger later for heavier masses, and a 44 mode"""
    assert not set(kwargs) & set(T.TIME_REFERENCE_ARGUMENTS)
    t0, k = toy_t0_k(mass_1, mass_2)
    f = np.maximum(np.asarray(frequency_array, dtype=float), 1.0)
    h = h22(f, t0=t0, k=k, phase=2 * phase)
    plus = (1 + np.cos(theta_jn) ** 2) / 2 * h
    if kwargs.get("mode_array") == [[2, 2]]:
        return {"plus": plus, "cross": 1j * np.cos(theta_jn) * h}
    h44 = 0.1 * h22(f / 2, t0=t0, k=k, phase=4 * phase)  # at half the 22's frequency
    return {"plus": plus + h44, "cross": 1j * np.cos(theta_jn) * h + h44}


def toy_h22(frequencies, **parameters):
    return toy_source(frequencies, **{**parameters, "mode_array": [[2, 2]]})["plus"]


INJ = {"mass_1": 1.45, "mass_2": 1.25, "theta_jn": 0.6, "phase": 1.1}


def test_wrapper_keeps_the_signature_and_passes_through():
    model = T.time_referenced_source_model(toy_source, h22_model=toy_h22)
    assert inspect.getfullargspec(model).args == inspect.getfullargspec(toy_source).args
    f = np.linspace(20, 500, 300)
    for a, b in zip(model(f, **INJ).values(), toy_source(f, **INJ).values()):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="needs time_reference_frequency"):
        model(f, **INJ, time_reference_offset=0.1)


def test_wrapper_references_the_time():
    f0 = 140.0
    model = T.time_referenced_source_model(toy_source, h22_model=toy_h22)
    offset = T.time_reference_offset_at(toy_h22, f0, INJ)
    f = np.linspace(20, 500, 3000)
    # the injection: unchanged with its own offset
    referenced = model(f, **INJ, time_reference_frequency=f0, time_reference_offset=offset)
    for key, value in toy_source(f, **INJ).items():
        np.testing.assert_allclose(referenced[key], value, rtol=1e-12, atol=0)
    # another binary: its 22 passes f0 at -offset, every polarisation moved alike
    other = dict(INJ, mass_1=1.6, mass_2=1.3)
    out = model(f, **other, time_reference_frequency=f0, time_reference_offset=offset)
    only22 = lambda x: T.apply_tangent(
        toy_h22(x, **other), x, T.tangent_22(lambda y: toy_h22(y, **other), f0, 1.0), offset)
    assert T.time_at(T.tangent_22(only22, f0, 1.0)) == pytest.approx(-offset, abs=1e-9)
    raw = toy_source(f, **other)
    np.testing.assert_allclose(out["plus"] / raw["plus"], out["cross"] / raw["cross"],
                               rtol=1e-12)


def test_wrapper_moves_every_mode_of_a_per_mode_source():
    def per_mode(frequency_array, mass_1, mass_2, theta_jn, phase, **kwargs):
        h = toy_source(frequency_array, mass_1, mass_2, theta_jn, phase, **kwargs)
        return {"2,2": h, "4,4": {k: 0.1 * v for k, v in h.items()}}

    model = T.time_referenced_source_model(per_mode, h22_model=toy_h22)
    f = np.linspace(20, 500, 200)
    out = model(f, **INJ, time_reference_frequency=140.0)
    raw = per_mode(f, **INJ)
    np.testing.assert_allclose(out["4,4"]["plus"] / raw["4,4"]["plus"],
                               out["2,2"]["plus"] / raw["2,2"]["plus"], rtol=1e-12)


def test_masses_from_other_parameterisations():
    q = 1.25 / 1.45
    chirp_mass = (1.45 * 1.25) ** 0.6 / 2.7 ** 0.2
    for p in ({"chirp_mass": chirp_mass, "mass_ratio": q}, {"M": 2.7, "q": 1 / q}):
        np.testing.assert_allclose(T._component_masses(p), (1.45, 1.25))
    with pytest.raises(KeyError):
        T._component_masses({})


@pytest.mark.parametrize("approximant, spins", [
    ("IMRPhenomXHM", {}), ("IMRPhenomXPHM", {"tilt_1": 0.8, "tilt_2": 0.5}),
    ("IMRPhenomPv2_NRTidal", {"lambda_1": 400.0, "lambda_2": 600.0})])
def test_lal_approximants(approximant, spins):
    """bilby's LAL sources: the 22 mode passes f0 at -offset; with higher
    modes and precession the plus and cross move by the same factor."""
    pytest.importorskip("lalsimulation")
    source = pytest.importorskip("bilby.gw.source")
    f0 = 140.0
    lal_source = (source.lal_binary_neutron_star if "lambda_1" in spins
                  else source.lal_binary_black_hole)
    p = {"mass_1": 1.8, "mass_2": 1.2, "luminosity_distance": 100.0, "a_1": 0.3, "tilt_1": 0.0,
             "phi_12": 0.4, "a_2": 0.1, "tilt_2": 0.0, "phi_jl": 0.3, "theta_jn": 0.6, "phase": 1.1} | spins
    wa = {"waveform_approximant": approximant, "reference_frequency": f0,
              "minimum_frequency": 20.0, "maximum_frequency": 1024.0}
    model = T.time_referenced_source_model(lal_source)
    f = np.arange(0, 1024, 1 / 16)  # bilby's grids start at 0
    offset = 1.0
    out = model(f, **p, **wa, time_reference_frequency=f0, time_reference_offset=offset)
    out22 = model(f, **p, **wa, mode_array=[[2, 2]], time_reference_frequency=f0,
                  time_reference_offset=offset)
    raw = lal_source(f, **p, **wa)
    near = (f > f0 - 0.5) & (f < f0 + 0.5)
    c = np.polyfit(f[near] - f0, np.unwrap(np.angle(out22["plus"][near])), 3)
    assert -c[-2] / (2 * np.pi) == pytest.approx(-offset, abs=1e-6)
    band = (f > 25) & (f < 900)
    np.testing.assert_allclose(out["plus"][band] / raw["plus"][band],
                               out["cross"][band] / raw["cross"][band], rtol=1e-10)


def test_wrapper_moves_time_to_merger_and_follows_the_output_frequencies():
    """bilby_xG's per-mode outputs: time_to_merger is then offset at f0 (as
    mlgw_bns'); a relative-binning source on its full grid (fiducial = 1)
    although frequency_bin_edges is given."""
    def per_mode(frequency_array, mass_1, mass_2, theta_jn, phase, fiducial, **kwargs):
        f = frequency_array if fiducial == 1 else kwargs["frequency_bin_edges"]
        h = toy_source(f, mass_1, mass_2, theta_jn, phase, **kwargs)
        t0, k = toy_t0_k(mass_1, mass_2)
        return {"2,2": h | {"time_to_merger": -t22(np.asarray(f), t0=t0, k=k)}}

    model = T.time_referenced_source_model(per_mode, h22_model=toy_h22)
    full, edges = np.linspace(20, 500, 400), np.geomspace(20, 500, 37)
    offset = 0.9
    other = dict(INJ, mass_1=1.6, mass_2=1.3)
    for fiducial, f in ((0, edges), (1, full)):
        out = model(full, **other, fiducial=fiducial, frequency_bin_edges=edges,
                    time_reference_frequency=140.0, time_reference_offset=offset)["2,2"]
        assert out["plus"].shape == out["time_to_merger"].shape == f.shape
    tangent = T.tangent_22(lambda y: toy_h22(y, **other), 140.0, 1.0)
    ttm = model(np.array([140.0]), **other, fiducial=1, time_reference_frequency=140.0,
                time_reference_offset=offset)["2,2"]["time_to_merger"]
    assert ttm[0] == pytest.approx(offset, abs=1e-8)
    t0, k = toy_t0_k(other["mass_1"], other["mass_2"])
    assert T.time_at(tangent) == pytest.approx(t22(140.0, t0=t0, k=k), abs=1e-8)
    with pytest.raises(ValueError, match="neither"):
        T._output_frequencies({"plus": np.ones(3)}, full, edges)


#: a module-level wrapped source, as a pickled likelihood needs it
pickled_source = T.time_referenced_source_model(
    toy_source, h22_model=toy_h22, module=__name__, name="pickled_source")


def test_wrapper_pickles_by_reference():
    import pickle
    assert pickle.loads(pickle.dumps(pickled_source)) is pickled_source
