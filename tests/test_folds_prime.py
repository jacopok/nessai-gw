"""The fold groups on the flow's prime coordinates
(nessai_gw.folds.PrimeSpaceFoldAction): every chart with every group."""

import importlib.util
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nessai_gw.folds import PhysicalFoldAction, PrimeSpaceFoldAction  # noqa: E402


def _load(name):
    path = pathlib.Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location("_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_tf = _load("test_folds.py")


@pytest.fixture(autouse=True)
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


def _ellipse(coordinate):
    from nessai_gw._ellipse import PolarisationEllipse
    from nessai_gw.group_mixture import ET_EMR_PLANE_NORMAL
    e = PolarisationEllipse(ET_EMR_PLANE_NORMAL, _tf.T0,
                            {"ra": 3.4462, "dec": -0.4081, "psi": 1.57,
                             "theta_jn": 1.3})
    e.set_width([0.0, 0.5, 1.0], [0.3, 0.5, 1.2])
    e.set_lock_slope(0.9)
    return e, coordinate


def _sheet():
    from nessai_gw._ellipse import ResponseFit
    from nessai_gw._geometry import greenwich_mean_sidereal_time
    from nessai_gw.group_mixture import ET_EMR_DETECTOR_TENSORS
    rf = ResponseFit(ET_EMR_DETECTOR_TENSORS,
                     greenwich_mean_sidereal_time(_tf.T0),
                     psi_mode="sky", phase_mode="sky")
    rf.set_fiducial({"ra": 3.4462, "dec": -0.4081, "psi": 1.57,
                     "theta_jn": 1.3, "phase": 0.8})
    rf.branch_psi, rf.branch, rf.offset_psi, rf.offset_sum = 0.3, -0.5, 0.2, -0.9
    return rf


#: name -> (prime names, phase?, ellipse?, sheet?)
SKY = ["sky_u", "sky_v"]
CHARTS = {
    "pair-delta": (SKY + ["theta_jn_prime", "psi_x", "psi_y", "delta_phase",
                          "t_det", "chirp_distance"], True, None, False),
    "single-delta-phijl": (SKY + ["theta_jn_prime", "psi_prime", "delta_phase",
                                  "phi_jl_prime"], True, None, False),
    "arg-ab-spins": (SKY + ["theta_jn_prime", "arg_alpha", "arg_beta",
                            "s1_x", "s1_y"], True, None, False),
    "sheet-ellipse": (SKY + ["theta_jn_prime", "psi_res", "delta_phase_res",
                             "t_det"], True, "angle", True),
    "sheet-psi-ellipse-cos": (SKY + ["theta_jn_prime", "psi_res"], False,
                              "cos", True),
    "single-nophase": (SKY + ["theta_jn_prime", "psi_prime"], False, None,
                       False),
}
GROUPS = [("triangle", "all"), ("single", "all"),
          ("single", ("b1", "b2", "E")), ("coplanar", "all"),
          ("network", "all")]
CASES = [(c, n, f) for c in CHARTS for n, f in GROUPS]


def _ids(case):
    c, n, f = case
    return f"{c}-{n}" + ("" if f == "all" else "-" + "".join(f))


def _action(chart, name, folds):
    names, phase, ellipse, sheet = CHARTS[chart]
    group = _tf._group(name, phase, folds)
    rotation = None
    if group.sky_frame_rotation is None:
        # a group without a frame: the sky chart's own (any rotation)
        rotation = _tf._group("triangle").sky_frame_rotation
    kwargs = {}
    if ellipse is not None:
        e, coordinate = _ellipse(ellipse)
        kwargs.update(ellipse=e, ellipse_coordinate=coordinate,
                      ellipse_scale=0.7)
    if sheet:
        kwargs["sheet"] = _sheet()
    return PrimeSpaceFoldAction(group, names, sky_rotation=rotation, **kwargs)


def _prime_points(action, n, seed=5):
    """Prime points of random physical points (inside the prior), with
    random radii for the pairs and random values for the passed-through
    coordinates."""
    rng = np.random.default_rng(seed)
    phys = {k: torch.tensor(v) for k, v in dict(
        ra=rng.uniform(0, 2 * np.pi, n), sin_dec=rng.uniform(-1, 1, n),
        cos_theta_jn=rng.uniform(-0.98, 0.98, n), psi=rng.uniform(0, np.pi, n),
        phase=rng.uniform(0, 2 * np.pi, n),
        phi_jl=rng.uniform(0, 2 * np.pi, n)).items()}
    info = {"r_psi": torch.tensor(rng.uniform(0.2, 2.0, n)),
            "r_phi_jl": torch.tensor(rng.uniform(0.2, 2.0, n))}
    x = {k: torch.tensor(rng.normal(size=n)) for k in action._prime_names}
    out, _, _ = action._encode(x, phys, info)
    keep = torch.ones(n, dtype=torch.bool)
    if action._ellipse is not None:
        # inside the prior after the round trip through the lock
        _, valid, _ = action._decode_theta(out["theta_jn_prime"],
                                           phys["ra"], phys["sin_dec"])
        keep = valid
    return {k: out[k][keep] for k in action._prime_names}


_PERIODS = {"sky_u": 1.0, "psi_prime": 2.0, "psi_res": 2.0, "delta_phase": 2.0,
            "delta_phase_res": 2.0, "arg_alpha": 2.0, "arg_beta": 2.0,
            "phi_jl_prime": 2.0}


def _dist(a, b):
    worst = 0.0
    for k in a:
        d = a[k] - b[k]
        if k in _PERIODS:
            p = _PERIODS[k]
            d = torch.remainder(d + 0.5 * p, p) - 0.5 * p
        worst = max(worst, float(torch.abs(d).max()))
    return worst


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_decode_encode_round_trip(case):
    a = _action(*case)
    x = _prime_points(a, 200)
    phys, info = a._decode(x)
    y, _, _ = a._encode(x, phys, info)
    assert _dist({k: y[k] for k in x}, x) < 1e-9


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_prime_map_is_the_group(case):
    """Decoding the prime images gives the physical images."""
    a = _action(*case)
    x = _prime_points(a, 100)
    phys, _ = a._decode(x)
    for m in range(a.group_size):
        modes = torch.full((len(x["sky_u"]),), m)
        y, _ = a(x, modes)
        want = a.group(phys, modes)
        got, _ = a._decode(y)
        for k in ("ra", "sin_dec", "cos_theta_jn", "psi", "phase", "phi_jl"):
            if k in got and k in want:
                p = {"ra": 2 * np.pi, "psi": np.pi, "phase": 2 * np.pi,
                     "phi_jl": 2 * np.pi}.get(k)
                d = got[k] - want[k]
                if p:
                    d = torch.remainder(d + 0.5 * p, p) - 0.5 * p
                assert float(torch.abs(d).max()) < 1e-8, (m, k)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_inverse_round_trip_and_logdet(case):
    a = _action(*case)
    x = _prime_points(a, 100)
    n = len(x["sky_u"])
    for m in range(a.group_size):
        modes = torch.full((n,), m)
        y, ld = a(x, modes)
        back, ld_back = a(y, modes, inverse=True)
        assert _dist(back, x) < 1e-8, m
        assert float(torch.abs(ld + ld_back).max()) < 1e-8, m
        if a.unit_jacobian:
            assert float(torch.abs(ld).max()) < 1e-10


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_logdet_matches_autograd(case):
    a = _action(*case)
    x = _prime_points(a, 6, seed=9)
    names = a._prime_names
    k = a.group_size
    rng = np.random.default_rng(0)
    for i in range(len(x["sky_u"])):
        m = int(rng.integers(k))
        x0 = torch.stack([x[nm][i] for nm in names])

        def f(v):
            out, _ = a({nm: v[j:j + 1] for j, nm in enumerate(names)},
                       torch.tensor([m]))
            return torch.cat([out[nm] for nm in names])

        jac = torch.autograd.functional.jacobian(f, x0)
        _, ld = a({nm: x0[j:j + 1] for j, nm in enumerate(names)},
                  torch.tensor([m]))
        assert abs(float(torch.slogdet(jac).logabsdet) - float(ld)) < 1e-6, m


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_one_preimage_in_domain(case):
    a = _action(*case)
    x = _prime_points(a, 300, seed=11)
    k, b = a.group_size, len(x["sky_u"])
    pre, ld = a.preimages(x, k)
    mask = a.in_fundamental_domain(pre).view(k, b)
    assert torch.all(mask.sum(0) == 1)
    # the pre-images are those of __call__
    for m in (0, k - 1):
        y, ldm = a(x, torch.full((b,), m), inverse=True)
        assert _dist(y, {n: v.view(k, b)[m] for n, v in pre.items()}) < 1e-12
        assert torch.allclose(ldm, ld.view(k, b)[m])
    if a.unit_jacobian:
        pre2, mask2 = a.preimages_with_domain(x, k)
        assert torch.equal(mask2, mask.view(-1))
        assert _dist(pre2, pre) == 0.0
    else:
        assert a.preimages_with_domain is None


def test_points_outside_the_prior_stay():
    a = _action("sheet-ellipse", "triangle", "all")
    x = _prime_points(a, 20)
    x["theta_jn_prime"] = x["theta_jn_prime"] + 50.0
    y, ld = a(x, torch.full((20,), 5))
    assert _dist(y, x) == 0.0 and torch.all(ld == 0)
    assert not a.in_fundamental_domain(x).any()


def test_missing_charts_are_reported():
    g = _tf._group("triangle", True)
    with pytest.raises(RuntimeError, match="PhysicalFoldAction"):
        PrimeSpaceFoldAction(g, ["ra", "dec", "theta_jn_prime", "psi_prime",
                                 "delta_phase"])
    with pytest.raises(RuntimeError, match="phase"):
        PrimeSpaceFoldAction(g, SKY + ["theta_jn_prime", "psi_prime"])


@pytest.mark.parametrize("name, folds", GROUPS)
def test_physical_action(name, folds):
    """The physical-space action (for nessai's reparameterisation bridge)
    in ``dec`` and ``theta_jn``: round trip, log-det and the domain."""
    g = _tf._group(name, True, folds)
    a = PhysicalFoldAction(g)
    rng = np.random.default_rng(4)
    n = 300
    x = {"ra": rng.uniform(0, 2 * np.pi, n), "dec": np.arcsin(rng.uniform(-1, 1, n)),
         "theta_jn": np.arccos(rng.uniform(-1, 1, n)), "psi": rng.uniform(0, np.pi, n),
         "phase": rng.uniform(0, 2 * np.pi, n), "geocent_time": rng.uniform(-.01, .01, n),
         "chirp_mass": rng.uniform(1, 2, n)}
    x = {k: torch.tensor(v) for k, v in x.items()}
    k = g.group_size
    images = []
    for m in range(k):
        y, ld = a(x, torch.full((n,), m), inverse=True)
        back, ld2 = a(y, torch.full((n,), m))
        assert set(y) == set(x)
        assert float(torch.abs(ld + ld2).max()) < 1e-8
        assert float(torch.abs(back["chirp_mass"] - x["chirp_mass"]).max()) == 0
        images.append(a.in_fundamental_domain(y))
    assert torch.all(torch.stack(images).sum(0) == 1)
    # log-det against autograd for one element on (dec, theta_jn)
    m = k - 1
    for i in range(3):
        p = {kk: vv[i:i + 1] for kk, vv in x.items()}
        _, ld = a(p, torch.tensor([m]))
        names = ["ra", "dec", "theta_jn", "psi", "phase"]
        w0 = torch.stack([x[nm][i] for nm in names])

        def g_full(w):
            q = {kk: vv[i:i + 1] for kk, vv in x.items()}
            for j, nm in enumerate(names):
                q[nm] = w[j:j + 1]
            out, _ = a(q, torch.tensor([m]))
            return torch.cat([out[nm] for nm in names])

        full = torch.autograd.functional.jacobian(g_full, w0)
        assert abs(float(torch.slogdet(full).logabsdet) - float(ld)) < 1e-6
