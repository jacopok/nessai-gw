"""The fold groups (nessai_gw.folds): group axioms, the fundamental domain,
and the strain's invariance in the geometries where the folds are exact."""

import itertools

import numpy as np
import pytest
import torch

from nessai_gw.folds import (FoldGroup, fold_group,
                             network_group, network_kind)
from nessai_gw.folds.ideal import (arm, arm_angles, common_normal,
                                   coplanar_sites, ideal_triangle)

T0 = 1188474137.0

#: bilby_xG's sites (degrees): CE (Hanford), the ET 1L pair, ET-EMR
CE = dict(latitude=45 + 59 / 60 + 60 / 3600, longitude=-(124 + 59 / 60 + 60 / 3600),
          elevation=142.554, xarm_azimuth=260.0, yarm_azimuth=350.0,
          xarm_tilt=-6.195e-4, yarm_tilt=1.25e-5)
ET_IT = dict(latitude=40 + 31 / 60, longitude=9 + 25 / 60, elevation=0.0,
             xarm_azimuth=0.0, yarm_azimuth=90.0)
ET_DE = dict(latitude=51.275, longitude=14.100, elevation=0.0,
             xarm_azimuth=45.0, yarm_azimuth=135.0)
EMR = dict(latitude=50 + 43 / 60 + 23 / 3600, longitude=5 + 55 / 60 + 14 / 3600,
           xarm_azimuth=250.5674)

#: name -> (interferometer parameter dicts, expected kind)
NETWORKS = {
    "triangle": (ideal_triangle(**EMR), "triangle"),
    "single": ([CE], "single"),
    "coplanar": (coplanar_sites([ET_IT, ET_DE]), "coplanar"),
    "network": ([ET_IT, ET_DE], "network"),
}


class _Geometry:
    """What the presets read of a bilby interferometer, without bilby."""

    def __init__(self, p):
        lat, lon = np.radians(p["latitude"]), np.radians(p["longitude"])
        from nessai_gw.folds.ideal import vertex
        self.x = arm(p.get("xarm_tilt", 0.0), np.radians(p["xarm_azimuth"]), lat, lon)
        self.y = arm(p.get("yarm_tilt", 0.0), np.radians(p["yarm_azimuth"]), lat, lon)
        self.vertex = vertex(lat, lon, p.get("elevation", 0.0))
        self.detector_tensor = 0.5 * (np.outer(self.x, self.x)
                                      - np.outer(self.y, self.y))


class _Ifo:
    def __init__(self, p):
        self.geometry = _Geometry(p)


def _ifos(name):
    return [_Ifo(p) for p in NETWORKS[name][0]]


def _group(name, phase=True, folds="all", **kwargs):
    return network_group(_ifos(name), T0, phase=phase, folds=folds, **kwargs)


def _points(n, phase=True, seed=0):
    rng = np.random.default_rng(seed)
    p = dict(ra=rng.uniform(0, 2 * np.pi, n), sin_dec=rng.uniform(-1, 1, n),
             cos_theta_jn=rng.uniform(-1, 1, n), psi=rng.uniform(0, np.pi, n),
             geocent_time=rng.uniform(-0.01, 0.01, n))
    if phase:
        p["phase"] = rng.uniform(0, 2 * np.pi, n)
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}


def _wrap(d, period):
    return torch.remainder(d + 0.5 * period, period) - 0.5 * period


_PERIOD = {"ra": 2 * np.pi, "psi": np.pi, "phase": 2 * np.pi}


def _distance(p, q):
    return max(float(torch.max(torch.abs(
        _wrap(p[k] - q[k], _PERIOD[k]) if k in _PERIOD else p[k] - q[k])))
        for k in p)


#: (network, fold subset) pairs: every preset's "all", and the single L
#: with the exchange in place of c1 and c2
#: (network, folds, order with the phase sampled)
ORDERS = {"triangle": 32, "single": 128, "coplanar": 8, "network": 4}
GROUPS = ([(name, "all", ORDERS[NETWORKS[name][1]]) for name in NETWORKS]
          + [("triangle", ("b1", "b2", "E"), 64), ("single", ("b1", "b2", "E"), 64)])
ORDER_CASES = [(name, folds, phase, order) for name, folds, order in GROUPS
               for phase in (True, False)]
CASES = [case[:3] for case in ORDER_CASES]


@pytest.mark.parametrize("name", list(NETWORKS))
def test_network_kind(name):
    ifos, kind = NETWORKS[name]
    assert network_kind([_Ifo(p) for p in ifos]) == kind


@pytest.mark.parametrize("name, folds, phase, order", ORDER_CASES)
def test_group_order(name, folds, phase, order):
    g = _group(name, phase, folds)
    assert g.group_size == (order if phase else order // 2)
    assert int(np.prod(g.mode_factor_sizes)) == g.group_size
    modes = torch.arange(g.group_size)
    assert torch.equal(g.index(g.exponents(modes)), modes)


@pytest.mark.parametrize("name, folds, phase", CASES)
def test_inverse_round_trip(name, folds, phase):
    g = _group(name, phase, folds)
    x = _points(50, phase)
    for m in range(g.group_size):
        modes = torch.full((50,), m)
        y = g(x, modes)
        assert _distance(g(y, modes, inverse=True), x) < 1e-9, m


@pytest.mark.parametrize("name, folds, phase", CASES)
def test_images_distinct_and_one_in_domain(name, folds, phase):
    """Each orbit has ``group_size`` distinct images, and exactly one is in
    the fundamental domain."""
    g = _group(name, phase, folds)
    n = 400
    x = _points(n, phase, seed=1)
    k = g.group_size
    images = [g(x, torch.full((n,), m), inverse=True) for m in range(k)]
    in_domain = torch.stack([g.in_fundamental_domain(im) for im in images])
    assert torch.all(in_domain.sum(0) == 1)
    for i, j in itertools.combinations(range(k), 2):
        d = torch.stack([torch.abs(_wrap(images[i][key] - images[j][key],
                                         _PERIOD.get(key, np.inf)))
                         if key in _PERIOD else
                         torch.abs(images[i][key] - images[j][key])
                         for key in ("ra", "sin_dec", "cos_theta_jn", "psi",
                                     *(["phase"] if phase else []))]).max(0).values
        assert torch.all(d > 1e-8), (i, j)


def test_subset_of_folds():
    g = network_group(_ifos("single"), T0, folds=["b2", "c2"])
    assert g.names == ["a", "c2", "b2"]
    assert g.group_size == 16
    assert _group("single").names == ["a", "c2", "b1", "c1", "b2"]
    with pytest.raises(ValueError):
        network_group(_ifos("coplanar"), T0, folds=["b1"])
    for bad in (["E", "c1"], ["E", "c2"]):
        with pytest.raises(ValueError):
            network_group(_ifos("single"), T0, folds=bad)


def _orbit_size(name, generators, cap, seed=11):
    """The number of distinct points reached from one point by the folds
    ``generators`` and their inverses (breadth first, up to ``cap``)."""
    from nessai_gw.folds.presets import _make_fold
    g = FoldGroup(_group(name).frame, [_make_fold(n, True) for n in generators])
    el = {n: int(g.index({**{k: 0 for k in g.digits}, n: 1}))
          for n in generators}
    keys = ("ra", "sin_dec", "cos_theta_jn", "psi", "phase")

    def rounded(p):
        v = torch.stack([_wrap(p[k], _PERIOD[k]) if k in _PERIOD else p[k]
                         for k in keys], 1)
        return [tuple(r) for r in np.round(v.numpy(), 6)]

    frontier = _points(1, True, seed=seed)
    seen = set(rounded(frontier))
    while len(seen) <= cap:
        outs = [g(frontier, torch.full_like(frontier["psi"], m,
                                            dtype=torch.long), inverse=inv)
                for m in el.values() for inv in (False, True)]
        allp = {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
        keep = []
        for i, r in enumerate(rounded(allp)):
            if r not in seen:
                seen.add(r)
                keep.append(i)
        if not keep:
            break
        frontier = {k: v[torch.tensor(keep)] for k, v in allp.items()}
    return len(seen)


@pytest.mark.parametrize("generators, size", [
    (("a", "b1", "c1", "b2", "c2"), 128),
    (("a", "b1", "b2", "E"), 64),
    (("a", "b1", "c1", "b2", "E"), 256),
    (("a", "b1", "b2", "c2", "E"), 256),
    (("a", "b1", "c1", "b2", "c2", "E"), None),
])
def test_single_l_orbits(generators, size):
    """The orbit sizes behind the single L's presets: the exchange with c1
    or c2 gives 256, with both an infinite group."""
    n = _orbit_size("single", generators, cap=2000)
    if size is None:
        assert n > 2000
    else:
        assert n == size


def test_exchange_with_c1_has_no_fixed_cuts():
    """In the group of E and c1, ``b2 E c1 E c1`` fixes ``(s, c)`` but moves
    ``lambda`` by an amount that depends on the point."""
    from nessai_gw.folds.presets import _make_fold
    frame = _group("single").frame
    names = ("a", "b1", "c1", "b2", "E")
    g = FoldGroup(frame, [_make_fold(n, True) for n in names])
    x = _points(20, True, seed=3)
    y = x
    for name in reversed(("b2", "E", "c1", "E", "c1")):
        e = {k: 0 for k in g.digits}
        e[name] = 1
        y = g(y, torch.full((20,), int(g.index(e))))
    s0, s1 = frame.to_state(x), frame.to_state(y)
    assert torch.allclose(s1.s, s0.s) and torch.allclose(
        y["cos_theta_jn"], x["cos_theta_jn"])
    dlam = torch.remainder(s1.lam - s0.lam, 0.5 * np.pi)
    assert float(dlam.max() - dlam.min()) > 0.5


def test_c2_needs_the_tensor():
    from nessai_gw.folds import SiteFrame
    frame = SiteFrame([1.0, 0, 0], [6e6, 0, 0], T0)
    with pytest.raises(ValueError):
        fold_group("single", frame)


def test_ideal_geometry():
    lat, lon = 0.7, 0.2
    for tilt, az in [(0.0, 1.0), (0.01, -2.5)]:
        t2, a2 = arm_angles(arm(tilt, az, lat, lon), lat, lon)
        assert np.isclose(t2, tilt) and np.isclose(np.cos(a2 - az), 1.0)
    sites = coplanar_sites([ET_IT, ET_DE])
    n = common_normal([ET_IT, ET_DE])
    for p in sites:
        g = _Geometry(p)
        assert abs(g.x @ n) < 1e-12 and abs(g.y @ n) < 1e-12
        assert abs(g.x @ g.y) < 1e-12
    b = _Geometry(sites[1]).vertex - _Geometry(sites[0]).vertex
    assert abs(b @ n) < 1e-6 * np.linalg.norm(b)


# -- the strain ------------------------------------------------------------

def _strain(params, point, f):
    """Each detector's (2, 2)-mode strain (LAL IMRPhenomD, long-wavelength
    response, the Earth at ``T0``), ``[n, n_det, n_f]``."""
    bilby = pytest.importorskip("bilby")
    pytest.importorskip("lalsimulation")
    from bilby_cython.geometry import (get_polarization_tensor,
                                       time_delay_geocentric)
    geo = [_Geometry(p) for p in params]
    p = {k: v.numpy() for k, v in point.items()}
    out = []
    for i in range(len(p["ra"])):
        h = bilby.gw.source.lal_binary_black_hole(
            f, mass_1=1.5, mass_2=1.3, luminosity_distance=100.0, a_1=0.02,
            tilt_1=0.0, phi_12=0.0, a_2=0.01, tilt_2=0.0, phi_jl=0.0,
            theta_jn=np.arccos(p["cos_theta_jn"][i]),
            phase=p.get("phase", np.zeros(len(p["ra"])))[i],
            waveform_approximant="IMRPhenomD", reference_frequency=20.0,
            minimum_frequency=10.0)
        ra, dec, psi = p["ra"][i], np.arcsin(p["sin_dec"][i]), p["psi"][i]
        row = []
        for g in geo:
            fp, fc = (np.einsum("ij,ij", g.detector_tensor,
                                get_polarization_tensor(ra, dec, T0, psi, m))
                      for m in ("plus", "cross"))
            dt = time_delay_geocentric(g.vertex, np.zeros(3), ra, dec, T0)
            row.append((fp * h["plus"] + fc * h["cross"])
                       * np.exp(-2j * np.pi * f * (p["geocent_time"][i] + dt)))
        out.append(row)
    return np.array(out)


@pytest.mark.parametrize("name, folds, phase", CASES)
def test_strain_invariant(name, folds, phase):
    """Every element leaves every detector's strain unchanged (with the
    phase marginalised: up to one constant phase per point)."""
    g = _group(name, phase, folds)
    params = NETWORKS[name][0]
    f = np.linspace(20.0, 200.0, 30)
    n = 3
    x = _points(n, phase, seed=2)
    s0 = _strain(params, x, f)
    for m in range(g.group_size):
        s1 = _strain(params, g(x, torch.full((n,), m)), f)
        if not phase:
            # one complex phase per point, the same in every detector
            ratio = (s1 * s0.conj()).sum((1, 2))
            s1 = s1 * np.exp(-1j * np.angle(ratio))[:, None, None]
        err = np.abs(s1 - s0).max() / np.abs(s0).max()
        assert err < 1e-9, (m, {k: int(v) for k, v in g.exponents(m).items()})


def test_real_2l_breaks_the_mirror():
    """For the real (non-coplanar) 2L sites, b2 of the coplanar frame
    changes the strain at O(1): the reason for the coplanar version."""
    from nessai_gw.folds import SiteFrame, fold_group as fg
    frame = SiteFrame(common_normal([ET_IT, ET_DE]),
                      _Geometry(ET_IT).vertex, T0)
    g = fg("coplanar", frame)
    f = np.linspace(20.0, 200.0, 30)
    x = _points(3, True, seed=3)
    s0 = _strain([ET_IT, ET_DE], x, f)
    b2 = g.index({"a": 0, "b2": 1})
    s1 = _strain([ET_IT, ET_DE], g(x, torch.full((3,), int(b2))), f)
    assert np.abs(s1 - s0).max() / np.abs(s0).max() > 0.05
