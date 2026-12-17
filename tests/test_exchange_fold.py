"""The sky--inclination exchange folded into the triangle's group
(``exchange=True``): exactness on the ideal triangle, round trips, the
tiling of the fundamental domain, the prime-space log-Jacobian and a
proposal that trains and samples."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nessai_gw._ellipse import (  # noqa: E402
    PolarisationEllipse,
    _complex_response,
    ideal_triangle_tensors,
)
from nessai_gw.group_mixture import (  # noqa: E402
    ET_EMR_PLANE_NORMAL,
    ETTriangleGroupAction,
    PrimeSpaceTriangularGroupAction,
    make_et_group_flow_proposal,
    triangular_group_reparameterisations,
)


def _load(name):
    # --import-mode=importlib: a sibling test module is loaded by path
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location("_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_tc = _load("test_circular.py")
_ts = _load("test_sheet_residual.py")
REFERENCE_TIME = _ts.REFERENCE_TIME
FIDUCIAL = _ts.FIDUCIAL
MARGINAL_PARAMETERS = _ts.MARGINAL_PARAMETERS
PRIME_NAMES = ["sky_u", "sky_v", "psi_res", "theta_jn_prime"]


@pytest.fixture(autouse=True)
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


def _t(a):
    return torch.as_tensor(np.asarray(a, dtype=float))


def _base(side="plateau"):
    return ETTriangleGroupAction(REFERENCE_TIME, polarisation_quarter=True,
                                 phase=False, exchange=True, exchange_side=side)


def _ellipse():
    ellipse = PolarisationEllipse(ET_EMR_PLANE_NORMAL, REFERENCE_TIME, FIDUCIAL)
    ellipse.set_width([0.0, 0.5, 1.0], [0.3, 0.5, 1.2])
    ellipse.set_lock_slope(0.9)
    return ellipse


def _prime_action(side="plateau", ellipse=True):
    return PrimeSpaceTriangularGroupAction(
        _base(side), PRIME_NAMES, ellipse=_ellipse() if ellipse else None,
        sheet=_ts._response(), time=False)


def _physical_points(n, seed=1):
    rng = np.random.default_rng(seed)
    return {"ra": _t(rng.uniform(0, 2 * np.pi, n)),
            "sin_dec": _t(rng.uniform(-1, 1, n)),
            "cos_theta_jn": _t(rng.uniform(-1, 1, n)),
            "psi": _t(rng.uniform(0, np.pi, n)),
            "geocent_time": _t(np.full(n, REFERENCE_TIME))}


def _prime_points(n, seed=2, u=1.0):
    rng = np.random.default_rng(seed)
    return {"sky_u": _t(rng.uniform(0, 1, n)), "sky_v": _t(rng.uniform(0, 1, n)),
            "psi_res": _t(rng.uniform(-1, 1, n)),
            "theta_jn_prime": _t(rng.uniform(-u, u, n))}


def _wrap(d, period):
    return torch.remainder(d + 0.5 * period, period) - 0.5 * period


def _prime_diff(a, b, name):
    period = {"sky_u": 1.0, "psi_res": 2.0}.get(name)
    return a - b if period is None else _wrap(a - b, period)


def test_group_size_and_factors():
    base = _base()
    assert base.group_size == 32
    assert base.mode_factor_sizes == [16, 2]
    with pytest.raises(NotImplementedError):
        ETTriangleGroupAction(REFERENCE_TIME, polarisation_quarter=True,
                              exchange=True)


def test_ideal_triangle_response_is_preserved():
    """Every element keeps the (2, 2)-mode responses of a perfect planar
    triangle up to an overall phase (the marginalised phase)."""
    base = _base()
    tensors = ideal_triangle_tensors(ET_EMR_PLANE_NORMAL)
    p = _physical_points(2000)

    def response(q):
        z = np.exp(-2j * q["psi"].numpy()[:, None]) * _complex_response(
            tensors, q["ra"].numpy(), np.arcsin(q["sin_dec"].numpy()), base.gmst)
        c = q["cos_theta_jn"].numpy()[:, None]
        return z.real * 0.5 * (1 + c ** 2) - 1j * z.imag * c

    d0 = response(p)
    n0 = np.linalg.norm(d0, axis=1)
    for m in range(base.group_size):
        d1 = response(base(p, torch.full((2000,), m)))
        n1 = np.linalg.norm(d1, axis=1)
        np.testing.assert_allclose(n1, n0, rtol=1e-10)
        overlap = np.abs(np.sum(np.conj(d0) * d1, axis=1)) / (n0 * n1)
        np.testing.assert_allclose(overlap, 1.0, atol=1e-10)


@pytest.mark.parametrize("side", ["plateau", "clump"])
def test_physical_round_trip_and_tiling(side):
    base = _base(side)
    p = _physical_points(3000)
    count = torch.zeros(3000)
    for m in range(base.group_size):
        modes = torch.full((3000,), m)
        img = base(p, modes)
        back = base(img, modes, inverse=True)
        assert _wrap(back["ra"] - p["ra"], 2 * np.pi).abs().max() < 1e-9
        assert _wrap(back["psi"] - p["psi"], np.pi).abs().max() < 1e-9
        for k in ("sin_dec", "cos_theta_jn"):
            assert (back[k] - p[k]).abs().max() < 1e-9
        assert (back["geocent_time"] - p["geocent_time"]).abs().max() < 1e-9
        count += base.in_fundamental_domain(img).float()
    assert torch.all(count == 1)
    inside = base.in_fundamental_domain(p)
    dec = torch.asin(p["sin_dec"])
    _, beta, _ = base._to_frame(p["ra"], dec, p["psi"])
    s, c = torch.sin(beta)[inside], p["cos_theta_jn"][inside].abs()
    assert bool((s >= c).all() if side == "plateau" else (s <= c).all())


def test_physical_map_has_unit_jacobian():
    """``E`` keeps the prior in ``(ra, sin_dec, cos theta_jn, psi)``."""
    base = _base()
    names = ["ra", "sin_dec", "cos_theta_jn", "psi"]
    p = {k: v[:200] for k, v in _physical_points(200).items() if k in names}
    h = 1e-6
    for m in (8, 13, 27):
        modes = torch.full((200,), m)
        jac = torch.zeros(200, 4, 4)
        for j, name in enumerate(names):
            up, dn = dict(p), dict(p)
            up[name] = p[name] + h
            dn[name] = p[name] - h
            a, b = base(up, modes), base(dn, modes)
            for i, out in enumerate(names):
                d = a[out] - b[out]
                if out == "ra":
                    d = _wrap(d, 2 * np.pi)
                elif out == "psi":
                    d = _wrap(d, np.pi)
                jac[:, i, j] = d / (2 * h)
        log_det = torch.linalg.slogdet(jac)[1]
        assert log_det.abs().median() < 1e-7


@pytest.mark.parametrize("side", ["plateau", "clump"])
@pytest.mark.parametrize("ellipse", [True, False])
def test_prime_round_trip_log_det_and_tiling(side, ellipse):
    act = _prime_action(side, ellipse)
    x = _prime_points(3000, u=3.0 if ellipse else 1.3)
    _, aux = act._decode(x)
    valid = aux["theta_ok"]
    assert 0 < int(valid.sum()) < 3000
    count = torch.zeros(3000)
    for m in range(act._action.group_size):
        modes = torch.full((3000,), m)
        img, log_det = act(x, modes)
        back, log_det_back = act(img, modes, inverse=True)
        for name in PRIME_NAMES:
            assert _prime_diff(back[name], x[name], name).abs().max() < 1e-9
        # log sin(theta_jn) near the poles amplifies the round-off
        assert (log_det + log_det_back).abs().max() < 1e-6
        if m // 8 % 2 == 0:
            assert log_det.abs().max() == 0
        # an inclination outside the prior never maps into it
        _, aux_img = act._decode(img)
        assert torch.equal(aux_img["theta_ok"], valid)
        count += act.in_fundamental_domain(img).float()
    assert torch.all(count[valid] == 1)


def test_prime_log_det_matches_finite_differences():
    act = _prime_action()
    x = _prime_points(300)
    h = 1e-6
    for m in (8, 14, 25):
        modes = torch.full((300,), m)
        _, log_det = act(x, modes)
        jac = torch.zeros(300, 4, 4)
        for j, name in enumerate(PRIME_NAMES):
            up, dn = dict(x), dict(x)
            up[name] = x[name] + h
            dn[name] = x[name] - h
            (a, _), (b, _) = act(up, modes), act(dn, modes)
            for i, out in enumerate(PRIME_NAMES):
                jac[:, i, j] = _prime_diff(a[out], b[out], out) / (2 * h)
        numerical = torch.linalg.slogdet(jac)[1]
        assert (numerical - log_det).abs().median() < 1e-7
        assert log_det.abs().max() > 0.1


def test_preimages_are_the_inverse_elements():
    act = _prime_action()
    assert act.preimages_with_domain is None
    x = _prime_points(500)
    k = act._action.group_size
    pre, log_det = act.preimages(x, k)
    for m in range(k):
        inv, log_det_inv = act(x, torch.full((500,), m), inverse=True)
        rows = slice(m * 500, (m + 1) * 500)
        for name in PRIME_NAMES:
            assert _prime_diff(pre[name][rows], inv[name], name).abs().max() < 1e-12
        assert (log_det[rows] - log_det_inv).abs().max() < 1e-12


def test_exchange_refuses_phase_coordinates():
    with pytest.raises(NotImplementedError):
        ETTriangleGroupAction(REFERENCE_TIME, polarisation_quarter=True,
                              phase=True, exchange=True)


@_tc.requires_circular
def test_exchange_proposal_end_to_end(tmp_path):
    """The best Delta configuration's coordinates (psi relative to the sky,
    the polarisation ellipse, the phase marginalised) with the exchange: a
    32-element proposal trains and samples, and the log density of a sample
    is the one the mixture evaluates."""
    sheet = _ts._response()
    ellipse = PolarisationEllipse(ET_EMR_PLANE_NORMAL, REFERENCE_TIME, FIDUCIAL)
    cls = make_et_group_flow_proposal(
        MARGINAL_PARAMETERS, REFERENCE_TIME, phase_reflection=True,
        polarisation_quarter=True, psi_single=True,
        phase_coordinates="sheet-residual", sheet_phase=sheet,
        circular_psi_phase=True, log_mass_ratio=False,
        polarisation_ellipse=ellipse, polarisation_ellipse_adaptive_width=True,
        exchange=True,
    )
    fm = cls._FlowModelClass
    assert fm.group_size == 32
    model = _tc._stub_model(MARGINAL_PARAMETERS)
    proposal = cls(
        model, output=str(tmp_path), poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            MARGINAL_PARAMETERS, REFERENCE_TIME, log_mass_ratio=False,
            phase_coordinates="sheet-residual", sheet_phase=sheet,
            polarisation_ellipse=ellipse,
            polarisation_ellipse_adaptive_width=True),
        flow_config={"ftype": "circular", "n_blocks": 2, "n_neurons": 8,
                     "n_layers": 1, "real_transform": "affine"},
        training_config={"max_epochs": 3, "patience": 3},
        latent_temperature=1.4,
    )
    proposal.initialise()
    proposal.train(_tc._prior_live_points(model, 1000))
    flow = proposal.flow.model
    # the side clause cuts the base frame: the domain's mass is below one
    assert float(flow._log_domain_mass) < 0
    with torch.no_grad():
        x, log_q = flow.sample_and_log_prob(2000)
        log_p = flow.log_prob(x)
    _, aux = flow.prime_space_action._decode(
        {n: x[:, i] for i, n in enumerate(flow.param_names)})
    # theta_jn outside [0, pi] (outside the prior, whatever the density):
    # there E is the identity, so h and h E give the same point and the
    # mixture counts both branches where the draw has one
    valid = aux["theta_ok"].numpy()
    assert valid.mean() > 0.9
    np.testing.assert_allclose(log_q[valid], log_p[valid], rtol=1e-5, atol=1e-5)
    worst = _tc._prior_live_points(model, 1)
    worst["logL"] = -np.inf
    proposal.populate(worst, n_samples=200)
    assert len(proposal.samples) > 0
    assert np.all(np.isfinite(model.log_prior(proposal.samples)))
