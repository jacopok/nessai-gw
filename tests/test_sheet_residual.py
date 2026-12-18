"""Tests for the ``sheet-residual`` polarisation/phase coordinates:
:class:`nessai_gw._ellipse.SheetPhase`,
:class:`nessai_gw.reparameterisations.phase.SheetResidualReparameterisation`
and their wiring into the triangle's 32-element group proposal."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nessai_gw._ellipse import PolarisationEllipse, SheetPhase  # noqa: E402
from nessai_gw.group_mixture import (  # noqa: E402
    ET_EMR_PLANE_NORMAL,
    CircularCanonicalTransform,
    _prime_parameter_names,
    make_et_group_flow_proposal,
    triangular_group_reparameterisations,
)


def _load_fold_compat():
    import importlib.util
    import pathlib

    path = next(p / "_fold_compat.py" for p in pathlib.Path(__file__).resolve().parents
                if (p / "_fold_compat.py").exists())
    spec = importlib.util.spec_from_file_location("_fold_compat", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_fc = _load_fold_compat()
from nessai_gw.reparameterisations.phase import (  # noqa: E402
    SheetResidualReparameterisation,
)


def _load_circular_tests():
    # --import-mode=importlib: a sibling test module is loaded by path
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).with_name("test_circular.py")
    spec = importlib.util.spec_from_file_location("_test_circular", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_tc = _load_circular_tests()
BNS_PARAMETERS = _tc.BNS_PARAMETERS
_check_trained_proposal = _tc._check_trained_proposal
_prior_live_points = _tc._prior_live_points
_stub_model = _tc._stub_model
requires_circular = _tc.requires_circular


@pytest.fixture(autouse=True)
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)

REFERENCE_TIME = 1187008882.4
#: an edge-on fiducial, so the sheet's vortices are generic
FIDUCIAL = {"ra": 3.4462, "dec": -0.4081, "psi": 1.57, "theta_jn": 1.3}
PRIME_NAMES = ["sky_u", "sky_v", "psi_res", "delta_phase_res", "theta_jn_prime",
               "t_det"]


def _sheet(offsets=(0.3, -1.1)):
    sheet = SheetPhase(PolarisationEllipse(
        ET_EMR_PLANE_NORMAL, REFERENCE_TIME, FIDUCIAL))
    sheet.offset_psi, sheet.offset_sum = offsets
    return sheet


def _physical(n, seed=3):
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=[(k, "f8") for k in
                           ("ra", "dec", "psi", "phase", "theta_jn", "logL")])
    x["ra"] = rng.uniform(0, 2 * np.pi, n)
    x["dec"] = np.arcsin(rng.uniform(-1, 1, n))
    x["psi"] = rng.uniform(0, np.pi, n)
    x["phase"] = rng.uniform(0, 2 * np.pi, n)
    x["theta_jn"] = np.arccos(rng.uniform(-1, 1, n))
    x["logL"] = rng.normal(size=n)
    return x


def _circ(a, period):
    d = np.mod(a, period)
    return np.minimum(d, period - d)


# -- SheetPhase ---------------------------------------------------------------

def test_sheet_phase_torch_matches_numpy():
    sheet = _sheet()
    x = _physical(500)
    psi, phase = sheet.predict(x["ra"], x["dec"])
    tpsi, tphase = sheet.predict_torch(
        torch.as_tensor(x["ra"]), torch.as_tensor(np.sin(x["dec"])))
    # principal values may sit on opposite sides of a branch line only at
    # round-off; compare modulo the quarter-turn lattice
    assert _circ(4 * (tpsi.numpy() - psi), 2 * np.pi).max() < 1e-8
    assert _circ(2 * (tpsi.numpy() + tphase.numpy() - psi - phase),
                 2 * np.pi).max() < 1e-8


def test_sheet_phase_reproduces_fiducial():
    """On the sheet the fiducial predicts its own polarisation."""
    sheet = _sheet(offsets=(0.0, 0.0))
    psi, _ = sheet.predict(np.array([FIDUCIAL["ra"]]),
                           np.array([FIDUCIAL["dec"]]))
    assert _circ(psi[0] - FIDUCIAL["psi"], np.pi / 2) < 1e-8


def test_sheet_phase_refit_centres_and_moves_fiducial():
    sheet = _sheet(offsets=(0.0, 0.0))
    x = _physical(2000)
    # live points on the sheet of a different fiducial, with small scatter
    other = SheetPhase(PolarisationEllipse(
        ET_EMR_PLANE_NORMAL, REFERENCE_TIME,
        {"ra": 1.0, "dec": 0.4, "psi": 0.2, "theta_jn": 1.7}))
    psi_s, phase_s = other.predict(x["ra"], x["dec"])
    rng = np.random.default_rng(0)
    x["psi"] = np.mod(psi_s + 0.03 * rng.normal(size=len(x)), np.pi)
    x["phase"] = np.mod(phase_s + 0.7 + 0.03 * rng.normal(size=len(x)),
                        2 * np.pi)
    best = int(np.argmax(x["logL"]))
    sheet.refit(x)
    assert sheet.ellipse.fiducial["ra"] == pytest.approx(x["ra"][best])
    psi, phase = sheet.predict(x["ra"], x["dec"])
    r_psi = np.mod(x["psi"] - psi, np.pi / 2)
    r_sum = np.mod(x["psi"] + x["phase"] - psi - phase, np.pi)
    assert np.median(_circ(r_psi - np.pi / 4, np.pi / 2)) < 0.1
    assert np.median(_circ(r_sum - np.pi / 2, np.pi)) < 0.1


# -- the reparameterisation ---------------------------------------------------

def _reparam(sheet=None):
    return SheetResidualReparameterisation(
        parameters=["psi", "phase"],
        prior_bounds={"psi": [0, np.pi], "phase": [0, 2 * np.pi]},
        sheet=_sheet() if sheet is None else sheet)


def _apply(rep, x):
    xp = np.zeros(len(x), dtype=[(n, "f8") for n in rep.prime_parameters])
    _, xp, lj = rep.reparameterise(x.copy(), xp, np.zeros(len(x)))
    return xp, lj


def test_reparam_round_trip_and_range():
    rep = _reparam()
    x = _physical(3000)
    xp, lj = _apply(rep, x)
    for n in rep.prime_parameters:
        assert xp[n].min() >= -1 and xp[n].max() < 1
    y = x.copy()
    y["psi"] = y["phase"] = np.nan
    y, _, lj_inv = rep.inverse_reparameterise(y, xp, np.zeros(len(x)))
    assert _circ(y["psi"] - x["psi"], np.pi).max() < 1e-9
    assert _circ(y["phase"] - x["phase"], 2 * np.pi).max() < 1e-9
    np.testing.assert_allclose(lj, -lj_inv)


def test_reparam_log_jacobian_numerical():
    rep = _reparam()
    x = _physical(200)
    xp, lj = _apply(rep, x)
    eps = 1e-6
    cols = []
    for k in ("psi", "phase"):
        y = x.copy()
        y[k] = y[k] + eps
        yp, _ = _apply(rep, y)
        cols.append(np.stack([
            (yp[n] - xp[n] + 1) % 2 - 1 for n in rep.prime_parameters
        ], -1) / eps)
    jac = np.stack(cols, -1)
    np.testing.assert_allclose(
        np.log(np.abs(np.linalg.det(jac))), lj, atol=1e-5)


def test_reparam_quarter_turn_glues_straight():
    """The polarisation/phase quarter turn moves psi_res by one (half its
    range) and leaves delta_phase_res, so the folded cell is a product torus."""
    rep = _reparam()
    x = _physical(3000)
    xp, _ = _apply(rep, x)
    y = x.copy()
    y["psi"] = np.mod(y["psi"] + np.pi / 2, np.pi)
    y["phase"] = np.mod(y["phase"] - np.pi / 2, 2 * np.pi)
    yp, _ = _apply(rep, y)
    assert _circ(yp["psi_res"] - xp["psi_res"] - 1.0, 2.0).max() < 1e-9
    # delta_phase_res is unchanged, or shifted by the half turn (one) when psi_res
    # wraps
    d = _circ(yp["delta_phase_res"] - xp["delta_phase_res"], 1.0)
    assert d.max() < 1e-9


def test_reparam_update_refits_sheet():
    rep = _reparam()
    x = _physical(500)
    before = dict(rep.sheet.ellipse.fiducial)
    rep.update(x)
    assert rep.sheet.ellipse.fiducial != before


# -- the prime-space group action ---------------------------------------------

@pytest.fixture(scope="module")
def action():
    base = _fc.et_group(
        reference_time=REFERENCE_TIME, polarisation_quarter=True,
        phase_reflection=True)
    return _fc.prime_action(base, PRIME_NAMES, sheet=_sheet())


@pytest.fixture(scope="module")
def prime_points():
    rng = np.random.default_rng(11)
    n = 4000
    return {
        "sky_u": torch.as_tensor(rng.uniform(0, 1, n)),
        "sky_v": torch.as_tensor(rng.uniform(0, 1, n)),
        "psi_res": torch.as_tensor(rng.uniform(-1, 1, n)),
        "delta_phase_res": torch.as_tensor(rng.uniform(-1, 1, n)),
        "theta_jn_prime": torch.as_tensor(rng.uniform(-1, 1, n)),
        "t_det": torch.as_tensor(rng.uniform(-20, 20, n)),
    }


def test_action_round_trip(action, prime_points):
    n = len(prime_points["t_det"])
    for g in range(action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        back = action(action(prime_points, modes), modes, inverse=True)
        for name in ("psi_res", "delta_phase_res"):
            d = torch.remainder(back[name] - prime_points[name], 2.0)
            d = torch.minimum(d, 2.0 - d)
            assert d.max() < 1e-8, (g, name)


def test_action_matches_physical(action, prime_points):
    """The prime action equals the physical action mapped through the
    reparameterisation."""
    rep = _reparam(sheet=action._sheet)
    n = len(prime_points["t_det"])
    acted, _ = action._decode(prime_points)
    phys0 = {"ra": acted["ra"], "sin_dec": acted["sin_dec"],
             "cos_theta_jn": torch.full_like(acted["ra"], 0.3),
             "psi": acted["psi"], "phase": acted["phase"]}
    base = action._action
    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        phys = base(phys0, modes)
        x = np.zeros(n, dtype=[(k, "f8") for k in ("ra", "dec", "psi",
                                                    "phase")])
        x["ra"] = phys["ra"].numpy()
        x["dec"] = np.arcsin(phys["sin_dec"].numpy())
        x["psi"] = phys["psi"].numpy()
        x["phase"] = phys["phase"].numpy()
        want, _ = _apply(rep, x)
        fwd = action(prime_points, modes)
        for name in ("psi_res", "delta_phase_res"):
            d = torch.remainder(fwd[name] - torch.as_tensor(want[name]), 2.0)
            d = torch.minimum(d, 2.0 - d)
            assert d.max() < 1e-6, (g, name)


def test_fundamental_domain_partitions_orbit(action, prime_points):
    n = len(prime_points["t_det"])
    count = torch.zeros(n)
    for g in range(action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        count += action.in_fundamental_domain(
            action(prime_points, modes)).float()
    assert torch.all(count == 1), count.unique(return_counts=True)


def test_fundamental_domain_is_the_residual_cell(action, prime_points):
    inside = action.in_fundamental_domain(prime_points)
    pts = {k: v[inside] for k, v in prime_points.items()}
    assert (pts["psi_res"] < 0).all() and (pts["delta_phase_res"] < 0).all()


# -- factory wiring -----------------------------------------------------------

def test_reparameterisations_and_prime_names():
    sheet = _sheet()
    reps = triangular_group_reparameterisations(
        BNS_PARAMETERS, REFERENCE_TIME, phase_coordinates="sheet-residual",
        sheet_phase=sheet)
    assert reps["sheet-residual"]["sheet"] is sheet
    assert "phase" not in reps and "psi" not in reps
    prime = _prime_parameter_names(
        BNS_PARAMETERS, REFERENCE_TIME, psi_single=True,
        phase_coordinates="sheet-residual", sheet_phase=sheet)
    assert "psi_res" in prime and "delta_phase_res" in prime
    assert not {"psi_prime", "delta_phase", "psi_x"} & set(prime)


def test_sheet_phase_required_both_ways():
    with pytest.raises(ValueError, match="sheet"):
        triangular_group_reparameterisations(
            BNS_PARAMETERS, REFERENCE_TIME, phase_coordinates="sheet-residual")
    with pytest.raises(ValueError, match="sheet"):
        triangular_group_reparameterisations(
            BNS_PARAMETERS, REFERENCE_TIME, sheet_phase=_sheet())


def test_needs_polarisation_quarter():
    with pytest.raises(ValueError, match="polarisation_quarter"):
        make_et_group_flow_proposal(
            BNS_PARAMETERS, REFERENCE_TIME, phase_reflection=True,
            polarisation_quarter=False, phase_coordinates="sheet-residual",
            sheet_phase=_sheet())


@requires_circular
@pytest.mark.parametrize("standardise", [False, True])
def test_et_proposal_circular_end_to_end(tmp_path, standardise):
    """sheet-residual on the circular torus: psi_res and delta_phase_res are the
    circles, and a proposal trains and samples."""
    sheet = _sheet()
    cls = make_et_group_flow_proposal(
        BNS_PARAMETERS, REFERENCE_TIME, phase_reflection=True,
        polarisation_quarter=True, psi_single=True,
        phase_coordinates="sheet-residual", sheet_phase=sheet,
        circular_psi_phase=True, log_mass_ratio=False,
        circular_standardisation=standardise,
    )
    fm = cls._FlowModelClass
    assert fm.circular_parameters == ["psi_res", "delta_phase_res"]
    assert isinstance(fm.canonical_transform, CircularCanonicalTransform)
    model = _stub_model()
    proposal = cls(
        model, output=str(tmp_path), poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            BNS_PARAMETERS, REFERENCE_TIME, log_mass_ratio=False,
            phase_coordinates="sheet-residual", sheet_phase=sheet),
        flow_config={"ftype": "circular", "n_blocks": 2, "n_neurons": 8,
                     "n_layers": 1, "real_transform": "affine"},
        training_config={"max_epochs": 3, "patience": 3},
        latent_temperature=1.4,
    )
    proposal.initialise()
    circ = _check_trained_proposal(
        proposal, model, _prior_live_points(model, 1000))
    assert set(circ) == {"psi_res", "delta_phase_res"}


def test_et_proposal_plain_end_to_end(tmp_path):
    import pickle

    sheet = _sheet()
    cls = make_et_group_flow_proposal(
        BNS_PARAMETERS, REFERENCE_TIME, phase_reflection=True,
        polarisation_quarter=True, psi_single=True,
        phase_coordinates="sheet-residual", sheet_phase=sheet,
        log_mass_ratio=False,
    )
    model = _stub_model()
    proposal = cls(
        model, output=str(tmp_path), poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            BNS_PARAMETERS, REFERENCE_TIME, log_mass_ratio=False,
            phase_coordinates="sheet-residual", sheet_phase=sheet),
        flow_config={"n_blocks": 2, "n_neurons": 8, "n_layers": 1},
        training_config={"max_epochs": 3, "patience": 3},
    )
    proposal.initialise()
    assert {"psi_res", "delta_phase_res"} <= set(proposal.prime_parameters)
    live = _prior_live_points(model, 1000)
    proposal.train(live)
    flow = proposal.flow.model
    with torch.no_grad():
        x, log_q = flow.sample_and_log_prob(500)
        np.testing.assert_allclose(
            log_q, flow.log_prob(x), rtol=1e-5, atol=1e-5)
    worst = live[:1].copy()
    worst["logL"] = -np.inf
    proposal.populate(worst, n_samples=200)
    assert len(proposal.samples) > 0
    assert np.all(np.isfinite(model.log_prior(proposal.samples)))
    # one SheetPhase, shared by the reparameterisation and the group action,
    # also after a checkpoint
    weights_file = proposal.flow.weights_file
    resumed = pickle.loads(pickle.dumps(proposal))
    resumed.resume(model, dict(proposal.flow_config), weights_file)
    reps = [r for r in resumed._reparameterisation.values()
            if isinstance(r, SheetResidualReparameterisation)]
    assert len(reps) == 1
    assert reps[0].sheet is not sheet  # unpickled
    assert reps[0].sheet is resumed.flow.model.prime_space_action._sheet
    assert reps[0].sheet.ellipse.fiducial == sheet.ellipse.fiducial


# -- the phase at a reference frequency ---------------------------------------

def _wf_phase(params, frequencies):
    """Stand-in 22-mode phase (as in test_phase): a time term the tangent
    intercept removes, a chirp term, a constant."""
    f = np.atleast_1d(frequencies)[None, :]
    chirp = (30.0 * (params["chirp_mass"] - 1.2) / 0.01)[:, None]
    return (-2 * np.pi * f * 0.02 * params["chi_1"][:, None]
            + chirp * (f / 30.0) ** (-5.0 / 3.0)
            + 5.0 * params["chi_2"][:, None])


_F_TRUE = float(np.geomspace(8.0, 300.0, 33)[19])


def _intercept(params, f):
    chirp = 30.0 * (params["chirp_mass"] - 1.2) / 0.01
    return 5.0 * params["chi_2"] + chirp * (8.0 / 3.0) * (f / 30.0) ** (-5.0 / 3.0)


def _helix_on_sheet(sheet, n, seed):
    """Points on the sheet whose phase at the merger winds with the chirp
    mass: phase = phase*(n) - a(f_true) / 2 + noise."""
    rng = np.random.default_rng(seed)
    names = ("ra", "dec", "psi", "phase", "theta_jn", "chirp_mass",
             "mass_ratio", "chi_1", "chi_2", "logL")
    x = np.zeros(n, dtype=[(k, "f8") for k in names])
    x["ra"] = rng.uniform(0, 2 * np.pi, n)
    x["dec"] = np.arcsin(rng.uniform(-1, 1, n))
    x["theta_jn"] = np.arccos(rng.uniform(-1, 1, n))
    x["chirp_mass"] = rng.uniform(1.19, 1.21, n)
    x["mass_ratio"] = rng.uniform(0.7, 1.0, n)
    x["chi_1"] = rng.uniform(-0.05, 0.05, n)
    x["chi_2"] = rng.uniform(-0.05, 0.05, n)
    x["logL"] = rng.normal(size=n)
    params = {k: x[k] for k in ("chirp_mass", "mass_ratio", "chi_1", "chi_2")}
    params |= {"lambda_1": 0 * x["ra"], "lambda_2": 0 * x["ra"]}
    # on the sheet: the inclination too, so that any point is a fiducial
    # with the same response pattern
    x["theta_jn"] = np.arccos(sheet.ellipse.cos_iota(x["ra"], x["dec"]))
    psi_s, phase_s = sheet.predict(x["ra"], x["dec"])
    x["psi"] = np.mod(psi_s + rng.normal(0, 0.03, n), np.pi)
    x["phase"] = np.mod(phase_s - _intercept(params, _F_TRUE) / 2
                        + rng.normal(0, 0.03, n), 2 * np.pi)
    return x


def test_waveform_phase_on_the_sheet():
    sheet = _sheet(offsets=(0.0, 0.0))
    rep = SheetResidualReparameterisation(
        parameters=["psi", "phase"],
        prior_bounds={"psi": [0, np.pi], "phase": [0, 2 * np.pi]},
        sheet=sheet, waveform_phase=_wf_phase, tides=None)
    assert {"ra", "dec", "chirp_mass", "mass_ratio", "chi_1",
            "chi_2"} <= set(rep.requires)
    x = _helix_on_sheet(sheet, 3000, 5)
    plain = _reparam(sheet=_sheet(offsets=(0.0, 0.0)))
    xp0, lj0 = _apply(plain, x)
    conc = lambda v: abs(np.mean(np.exp(2j * np.pi * (v + 1))))  # noqa: E731
    assert conc(xp0["delta_phase_res"]) < 0.3        # winds with the chirp mass
    rep.update(x)
    assert rep._phase_ref.reference_frequency == pytest.approx(_F_TRUE)
    xp, lj = _apply(rep, x)
    assert conc(xp["delta_phase_res"]) > 0.9
    np.testing.assert_allclose(lj, lj0)
    y = x.copy()
    y["psi"] = y["phase"] = np.nan
    y, _, _ = rep.inverse_reparameterise(y, xp, np.zeros(len(x)))
    assert _circ(y["phase"] - x["phase"], 2 * np.pi).max() < 1e-9
    assert _circ(y["psi"] - x["psi"], np.pi).max() < 1e-9


@pytest.mark.parametrize("chirp_distance", [False, True])
def test_waveform_phase_entry_order(chirp_distance):
    """Ahead of the intrinsic parameters it reads, behind the chirp
    distance, which reads psi."""
    reps = triangular_group_reparameterisations(
        BNS_PARAMETERS, REFERENCE_TIME, phase_coordinates="sheet-residual",
        sheet_phase=_sheet(), waveform_phase="x:y", effective_spin=True,
        chirp_distance=chirp_distance, chirp_distance_k0=0)
    keys = list(reps)
    assert keys[int(chirp_distance)] == "sheet-residual"
    if chirp_distance:
        assert reps[keys[0]]["reparameterisation"] == "chirp-distance"
    assert reps["sheet-residual"]["waveform_phase"] == "x:y"


@pytest.mark.parametrize("chirp_distance", [False, True])
def test_et_proposal_waveform_phase_end_to_end(tmp_path, chirp_distance):
    """The inverse reads the intrinsic parameters, and the chirp distance's
    reads psi: nessai's ordering must give each its inputs (a round trip
    through the whole chain is the check)."""
    sheet = _sheet()
    wf = "test_chart_coordinates:waveform_phase"
    kw = dict(log_mass_ratio=True, effective_spin=True,
              phase_coordinates="sheet-residual", sheet_phase=sheet,
              waveform_phase=wf, chirp_distance=chirp_distance,
              chirp_distance_k0=0)
    cls = make_et_group_flow_proposal(
        BNS_PARAMETERS, REFERENCE_TIME, phase_reflection=True,
        polarisation_quarter=True, psi_single=True, **kw)
    model = _stub_model()
    proposal = cls(
        model, output=str(tmp_path), poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            BNS_PARAMETERS, REFERENCE_TIME, **kw),
        flow_config={"n_blocks": 2, "n_neurons": 8, "n_layers": 1},
        training_config={"max_epochs": 3, "patience": 3},
    )
    proposal.initialise()
    live = _prior_live_points(model, 1000)
    proposal.train(live)
    worst = live[:1].copy()
    worst["logL"] = -np.inf
    proposal.populate(worst, n_samples=200)
    assert len(proposal.samples) > 0
    assert np.all(np.isfinite(model.log_prior(proposal.samples)))
    # forward then inverse through nessai's full reparameterisation chain
    x = live[:300].copy()
    x_prime, lj = proposal.rescale(x)
    back, lj_back = proposal.inverse_rescale(x_prime)
    back = back[:len(x)]  # the leading rows; any augmented copies follow
    for k in ("psi", "phase", "chirp_mass", "mass_ratio", "chi_1",
              "luminosity_distance"):
        period = {"psi": np.pi, "phase": 2 * np.pi}.get(k)
        d = back[k] - x[k]
        if period:
            d = _circ(d, period)
        assert np.abs(d).max() < 1e-7, k


# -- ObservedPhase: the phase the detectors observe ---------------------------

def _observed(offsets=(0.4, -0.7), sign=-1.0, branch=0.9, hemisphere=False):
    from nessai_gw._ellipse import ObservedPhase
    from nessai_gw._geometry import greenwich_mean_sidereal_time
    from nessai_gw.group_mixture import ET_EMR_DETECTOR_TENSORS

    obs = ObservedPhase(ET_EMR_DETECTOR_TENSORS,
                        greenwich_mean_sidereal_time(REFERENCE_TIME))
    obs.offset_psi, obs.offset_sum = offsets
    obs.sign, obs.branch, obs.hemisphere = sign, branch, hemisphere
    return obs


@pytest.mark.parametrize("hemisphere", [False, True])
def test_observed_phase_torch_matches_numpy(hemisphere):
    obs = _observed(hemisphere=hemisphere)
    x = _physical(2000)
    c = np.cos(x["theta_jn"])
    want = obs.phase(x["ra"], x["dec"], c, x["psi"])
    got = obs.phase_torch(torch.as_tensor(x["ra"]), torch.as_tensor(np.sin(x["dec"])),
                          torch.as_tensor(c), torch.as_tensor(x["psi"])).numpy()
    assert _circ(got - want, 2 * np.pi).max() < 1e-9


def test_observed_phase_quarter_turn_invariant():
    """h is unchanged by the polarisation/phase quarter turn (mod pi)."""
    obs = _observed()
    x = _physical(2000)
    c = np.cos(x["theta_jn"])
    h0 = obs.observed(x["ra"], x["dec"], c, x["psi"])
    h1 = obs.observed(x["ra"], x["dec"], c, x["psi"] + np.pi / 2)
    assert _circ(h1 - h0, np.pi).max() < 1e-9


def test_observed_reparam_round_trip_and_quarter_turn():
    rep = _reparam(sheet=_observed())
    assert "theta_jn" in rep.requires
    x = _physical(3000)
    xp, lj = _apply(rep, x)
    y = x.copy()
    y["psi"] = y["phase"] = np.nan
    y, _, lj_inv = rep.inverse_reparameterise(y, xp, np.zeros(len(x)))
    assert _circ(y["psi"] - x["psi"], np.pi).max() < 1e-9
    assert _circ(y["phase"] - x["phase"], 2 * np.pi).max() < 1e-9
    np.testing.assert_allclose(lj, -lj_inv)
    y = x.copy()
    y["psi"] = np.mod(y["psi"] + np.pi / 2, np.pi)
    y["phase"] = np.mod(y["phase"] - np.pi / 2, 2 * np.pi)
    yp, _ = _apply(rep, y)
    assert _circ(yp["psi_res"] - xp["psi_res"] - 1.0, 2.0).max() < 1e-9
    assert _circ(yp["delta_phase_res"] - xp["delta_phase_res"], 1.0).max() < 1e-9


def test_observed_reparam_log_jacobian_numerical():
    rep = _reparam(sheet=_observed())
    x = _physical(200)
    xp, lj = _apply(rep, x)
    eps = 1e-6
    cols = []
    for k in ("psi", "phase"):
        y = x.copy()
        y[k] = y[k] + eps
        yp, _ = _apply(rep, y)
        cols.append(np.stack([(yp[n] - xp[n] + 1) % 2 - 1
                              for n in rep.prime_parameters], -1) / eps)
    np.testing.assert_allclose(
        np.log(np.abs(np.linalg.det(np.stack(cols, -1)))), lj, atol=1e-5)


def test_observed_refit_concentrates_a_wound_phase():
    """Points whose phase follows the observed phase of their sky and
    orientation: delta_phase winds, the residual is pinned."""
    truth = _observed(offsets=(0.0, 0.0), sign=1.0, branch=0.0)
    x = _physical(4000, seed=5)
    c = np.cos(x["theta_jn"])
    s = np.where(c >= 0, 1.0, -1.0)
    rng = np.random.default_rng(1)
    target = 1.0 + 0.05 * rng.normal(size=len(x))
    x["phase"] = np.mod(target - s * x["psi"]
                        - truth.observed(x["ra"], x["dec"], c, x["psi"]), 2 * np.pi)
    conc = lambda a: np.abs(np.mean(np.exp(2j * a)))
    assert conc(x["phase"] + s * x["psi"]) < 0.3
    rep = _reparam(sheet=_observed())
    rep.update(x)
    assert rep.sheet.sign == 1.0
    xp, _ = _apply(rep, x)
    assert conc(xp["delta_phase_res"] * np.pi) > 0.95


@pytest.fixture(scope="module", params=[False, True], ids=["fixed", "hemisphere"])
def observed_action(request):
    base = _fc.et_group(
        reference_time=REFERENCE_TIME, polarisation_quarter=True,
        phase_reflection=True)
    return _fc.prime_action(
        base, PRIME_NAMES, sheet=_observed(hemisphere=request.param))


def test_observed_action_round_trip(observed_action, prime_points):
    n = len(prime_points["t_det"])
    for g in range(observed_action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        back = observed_action(observed_action(prime_points, modes), modes, inverse=True)
        for name in ("psi_res", "delta_phase_res"):
            d = torch.remainder(back[name] - prime_points[name], 2.0)
            assert torch.minimum(d, 2.0 - d).max() < 1e-8, (g, name)


def test_observed_action_matches_physical(observed_action, prime_points):
    """With theta_jn's angle-sine coordinate u = 2 theta_jn / pi - 1: the
    prime action equals the physical action through the reparameterisation."""
    action = observed_action
    rep = _reparam(sheet=action._sheet)
    n = len(prime_points["t_det"])
    acted, _ = action._decode(prime_points)
    cos0 = -torch.sin(prime_points["theta_jn_prime"] * (0.5 * np.pi))
    phys0 = {"ra": acted["ra"], "sin_dec": acted["sin_dec"], "cos_theta_jn": cos0,
             "psi": acted["psi"], "phase": acted["phase"]}
    base = action._action
    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        phys = base(phys0, modes)
        x = np.zeros(n, dtype=[(k, "f8") for k in ("ra", "dec", "psi", "phase",
                                                    "theta_jn")])
        x["ra"] = phys["ra"].numpy()
        x["dec"] = np.arcsin(phys["sin_dec"].numpy())
        x["psi"] = phys["psi"].numpy()
        x["phase"] = phys["phase"].numpy()
        x["theta_jn"] = np.arccos(np.clip(phys["cos_theta_jn"].numpy(), -1, 1))
        want, _ = _apply(rep, x)
        fwd = action(prime_points, modes)
        for name in ("psi_res", "delta_phase_res"):
            d = torch.remainder(fwd[name] - torch.as_tensor(want[name]), 2.0)
            assert torch.minimum(d, 2.0 - d).max() < 1e-6, (g, name)


def test_observed_fundamental_domain_partitions_orbit(observed_action, prime_points):
    n = len(prime_points["t_det"])
    count = torch.zeros(n)
    for g in range(observed_action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        count += observed_action.in_fundamental_domain(
            observed_action(prime_points, modes)).float()
    assert torch.all(count == 1), count.unique(return_counts=True)


@requires_circular
def test_et_proposal_observed_phase_end_to_end(tmp_path):
    """An ObservedPhase in place of the sheet: a proposal trains and samples,
    and its training refits the prediction."""
    obs = _observed(offsets=(0.0, 0.0), sign=1.0, branch=0.0)
    cls = make_et_group_flow_proposal(
        BNS_PARAMETERS, REFERENCE_TIME, phase_reflection=True,
        polarisation_quarter=True, psi_single=True,
        phase_coordinates="sheet-residual", sheet_phase=obs,
        circular_psi_phase=True, log_mass_ratio=False,
        circular_standardisation=True,
    )
    model = _stub_model()
    proposal = cls(
        model, output=str(tmp_path), poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            BNS_PARAMETERS, REFERENCE_TIME, log_mass_ratio=False,
            phase_coordinates="sheet-residual", sheet_phase=obs),
        flow_config={"ftype": "circular", "n_blocks": 2, "n_neurons": 8,
                     "n_layers": 1, "real_transform": "affine"},
        training_config={"max_epochs": 3, "patience": 3},
        latent_temperature=1.4,
    )
    proposal.initialise()
    circ = _check_trained_proposal(
        proposal, model, _prior_live_points(model, 1000))
    assert set(circ) == {"psi_res", "delta_phase_res"}


# -- ResponseFit: residuals from the network's helicity fit -------------------

RESPONSE_MODES = [("sky", "sky"), ("sky", "conditional"), ("none", "conditional")]


def _response(psi_mode="sky", phase_mode="sky", fiducial=None):
    from nessai_gw._ellipse import ResponseFit
    from nessai_gw._geometry import greenwich_mean_sidereal_time
    from nessai_gw.group_mixture import ET_EMR_DETECTOR_TENSORS

    rf = ResponseFit(ET_EMR_DETECTOR_TENSORS,
                     greenwich_mean_sidereal_time(REFERENCE_TIME),
                     psi_mode=psi_mode, phase_mode=phase_mode)
    rf.set_fiducial(fiducial or dict(FIDUCIAL, phase=0.8))
    rf.branch_psi, rf.branch, rf.offset_psi, rf.offset_sum = 0.3, -0.5, 0.2, -0.9
    return rf


def _on_profile(rf, n, seed):
    """Points that reproduce the reference data exactly: at random skies,
    the orientation of the profile fit v*(n) (the triangle spans the data
    for every sky)."""
    x = _physical(n, seed=seed)
    ar, al = rf._helicities(rf._w(x["ra"], x["dec"]))
    # |alpha_R| / |alpha_L| = c_+ / c_- = ((1 + c) / (1 - c))^2
    r = np.sqrt(np.abs(ar) / np.abs(al))
    x["theta_jn"] = np.arccos((r - 1) / (r + 1))
    x["psi"] = np.mod(0.25 * (np.angle(ar) - np.angle(al)), np.pi)
    x["phase"] = np.mod(0.5 * np.angle(ar) - x["psi"], 2 * np.pi)
    return x


@pytest.mark.parametrize("modes", RESPONSE_MODES)
def test_response_fit_torch_matches_numpy(modes):
    rf = _response(*modes)
    x = _physical(1500)
    c = np.cos(x["theta_jn"])
    t = lambda a: torch.as_tensor(a)  # noqa: E731
    want_psi, _ = rf.predict(x["ra"], x["dec"])
    got_psi, _ = rf.predict_torch(t(x["ra"]), t(np.sin(x["dec"])))
    assert _circ(got_psi.numpy() - want_psi, np.pi).max() < 1e-9
    want = rf.phase(x["ra"], x["dec"], c, x["psi"])
    got = rf.phase_torch(t(x["ra"]), t(np.sin(x["dec"])), t(c), t(x["psi"])).numpy()
    assert _circ(got - want, 2 * np.pi).max() < 1e-9


@pytest.mark.parametrize("modes", RESPONSE_MODES)
def test_response_fit_quarter_turn_invariant(modes):
    rf = _response(*modes)
    x = _physical(1500)
    c = np.cos(x["theta_jn"])
    m0 = rf.m(x["ra"], x["dec"], c, x["psi"])
    m1 = rf.m(x["ra"], x["dec"], c, x["psi"] + np.pi / 2)
    assert _circ(m1 - m0, 2 * np.pi).max() < 1e-9


@pytest.mark.parametrize("modes", RESPONSE_MODES)
def test_response_fit_reparam_round_trip_and_jacobian(modes):
    rep = _reparam(sheet=_response(*modes))
    x = _physical(2000)
    xp, lj = _apply(rep, x)
    y = x.copy()
    y["psi"] = y["phase"] = np.nan
    y, _, lj_inv = rep.inverse_reparameterise(y, xp, np.zeros(len(x)))
    assert _circ(y["psi"] - x["psi"], np.pi).max() < 1e-9
    assert _circ(y["phase"] - x["phase"], 2 * np.pi).max() < 1e-9
    np.testing.assert_allclose(lj, -lj_inv)
    eps = 1e-6
    cols = []
    for k in ("psi", "phase"):
        z = x[:200].copy()
        z[k] = z[k] + eps
        zp, _ = _apply(rep, z)
        cols.append(np.stack([(zp[n] - xp[:200][n] + 1) % 2 - 1
                              for n in rep.prime_parameters], -1) / eps)
    np.testing.assert_allclose(
        np.log(np.abs(np.linalg.det(np.stack(cols, -1)))), lj[:200], atol=1e-5)


@pytest.mark.parametrize("modes", RESPONSE_MODES)
def test_response_fit_pins_points_on_the_profile(modes):
    """Points whose orientation reproduces the reference data at their sky:
    the residuals the mode predicts are pinned after a refit."""
    truth = _response("sky", "sky")
    x = _on_profile(truth, 3000, seed=8)
    x["logL"] = 0.0
    x["logL"][0] = 1.0  # the fiducial: one of the points, so D is theirs
    rf = _response(*modes)
    rep = _reparam(sheet=rf)
    rep.update(x)
    xp, _ = _apply(rep, x)
    # modulo the group's steps: (2, 2) reflection (one in delta_phase_res)
    # and quarter turn (one in psi_res)
    conc = lambda a: np.abs(np.mean(np.exp(2j * np.pi * a)))  # noqa: E731
    before = conc((np.mod(x["phase"] + np.sign(np.cos(x["theta_jn"])) * x["psi"],
                          2 * np.pi)) / np.pi)
    assert before < 0.5
    assert conc(xp["delta_phase_res"]) > 0.99
    if modes[0] == "sky":
        assert conc(xp["psi_res"]) > 0.99


@pytest.fixture(scope="module", params=RESPONSE_MODES, ids=lambda m: "-".join(m))
def response_action(request):
    base = _fc.et_group(
        reference_time=REFERENCE_TIME, polarisation_quarter=True,
        phase_reflection=True)
    return _fc.prime_action(base, PRIME_NAMES,
                                           sheet=_response(*request.param))


def test_response_action_matches_physical(response_action, prime_points):
    action = response_action
    rep = _reparam(sheet=action._sheet)
    n = len(prime_points["t_det"])
    acted, _ = action._decode(prime_points)
    cos0 = -torch.sin(prime_points["theta_jn_prime"] * (0.5 * np.pi))
    phys0 = {"ra": acted["ra"], "sin_dec": acted["sin_dec"], "cos_theta_jn": cos0,
             "psi": acted["psi"], "phase": acted["phase"]}
    base = action._action
    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        phys = base(phys0, modes)
        x = np.zeros(n, dtype=[(k, "f8") for k in ("ra", "dec", "psi", "phase",
                                                    "theta_jn")])
        x["ra"] = phys["ra"].numpy()
        x["dec"] = np.arcsin(phys["sin_dec"].numpy())
        x["psi"] = phys["psi"].numpy()
        x["phase"] = phys["phase"].numpy()
        x["theta_jn"] = np.arccos(np.clip(phys["cos_theta_jn"].numpy(), -1, 1))
        want, _ = _apply(rep, x)
        fwd = action(prime_points, modes)
        for name in ("psi_res", "delta_phase_res"):
            d = torch.remainder(fwd[name] - torch.as_tensor(want[name]), 2.0)
            assert torch.minimum(d, 2.0 - d).max() < 1e-6, (g, name)


def test_response_action_round_trip_and_domain(response_action, prime_points):
    n = len(prime_points["t_det"])
    count = torch.zeros(n)
    for g in range(response_action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        fwd = response_action(prime_points, modes)
        back = response_action(fwd, modes, inverse=True)
        for name in ("psi_res", "delta_phase_res"):
            d = torch.remainder(back[name] - prime_points[name], 2.0)
            assert torch.minimum(d, 2.0 - d).max() < 1e-8, (g, name)
        count += response_action.in_fundamental_domain(fwd).float()
    assert torch.all(count == 1), count.unique(return_counts=True)


def test_response_fit_finite_on_the_detector_plane():
    """The fit is floored where the helicities' responses are parallel."""
    from nessai_gw._geometry import greenwich_mean_sidereal_time

    rf = _response("sky", "conditional")
    # a sky in the detector plane: Z real there
    normal = np.asarray(ET_EMR_PLANE_NORMAL, dtype=float)
    v = np.cross(normal, [0.0, 0.0, 1.0])
    v /= np.linalg.norm(v)
    gmst = greenwich_mean_sidereal_time(REFERENCE_TIME)
    ra = np.array([np.arctan2(v[1], v[0]) + gmst])
    dec = np.array([np.arcsin(v[2])])
    assert np.all(np.isfinite(rf.psi_star(ra, dec)))
    for dtype in (torch.float64, torch.float32):
        got = rf.phase_torch(torch.as_tensor(ra, dtype=dtype),
                             torch.as_tensor(np.sin(dec), dtype=dtype),
                             torch.as_tensor([0.3], dtype=dtype),
                             torch.as_tensor([0.7], dtype=dtype))
        assert torch.all(torch.isfinite(got)) and got.dtype == dtype
        psi, _ = rf.predict_torch(torch.as_tensor(ra, dtype=dtype),
                                  torch.as_tensor(np.sin(dec), dtype=dtype))
        assert torch.all(torch.isfinite(psi))


def test_shared_state_restores_a_refitted_sheet():
    """A deep copy of the holder shares the sheet: its fit is kept apart."""
    from copy import deepcopy
    from types import SimpleNamespace

    from nessai_gw._ellipse import restore_shared_state, shared_state

    ellipse = PolarisationEllipse(
        ET_EMR_PLANE_NORMAL, 1e9,
        dict(ra=1.0, dec=0.3, theta_jn=0.5, psi=0.4),
    )
    holder = SimpleNamespace(sheet=SheetPhase(ellipse), other=3)
    assert deepcopy(holder).sheet is holder.sheet
    state = shared_state([holder])
    assert {id(o) for o, _ in state} == {id(holder.sheet), id(ellipse)}
    holder.sheet.offset_psi = 0.2
    ellipse.width_knots_s = np.array([2.0, 2.0])
    restore_shared_state(state)
    assert holder.sheet.offset_psi == 0.0
    assert holder.sheet.ellipse is ellipse
    assert not np.array_equal(ellipse.width_knots_s, [2.0, 2.0])


# -- the polarisation ellipse with the ResponseFit sheet ----------------------

ELLIPSE_COORDINATES = ["angle", "cos"]


def _ellipse_action(phase_mode, coordinate, moved, lock_slope=1.0):
    base = _fc.et_group(
        reference_time=REFERENCE_TIME, polarisation_quarter=True,
        phase_reflection=True)
    ellipse = PolarisationEllipse(ET_EMR_PLANE_NORMAL, REFERENCE_TIME, FIDUCIAL)
    ellipse.set_lock_slope(lock_slope)
    action = _fc.prime_action(
        base, PRIME_NAMES, sheet=_response("sky", phase_mode), ellipse=ellipse,
        ellipse_coordinate=coordinate)
    if moved:
        # a reference epoch 20 min before the merger: the ellipse stays at
        # the merger's Earth orientation
        action.set_gmst(base.merger_gmst - 2 * np.pi * 1200 / 86164.1)
    return action


@pytest.mark.parametrize("lock_slope", [1.0, 0.4], ids=["lock", "partial-lock"])
@pytest.mark.parametrize("moved", [False, True], ids=["merger", "moved"])
@pytest.mark.parametrize("coordinate", ELLIPSE_COORDINATES)
@pytest.mark.parametrize("phase_mode", ["sky", "conditional"])
def test_ellipse_response_action_round_trip_and_domain(phase_mode, coordinate, moved,
                                                       lock_slope, prime_points):
    """With the ellipse's theta_jn residual (and the frame moved away from
    the ellipse's): the prime action is a bijection and the fundamental
    domain holds one image of every orbit."""
    action = _ellipse_action(phase_mode, coordinate, moved, lock_slope)
    n = len(prime_points["t_det"])
    count = torch.zeros(n)
    for g in range(action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        fwd = action(prime_points, modes)
        back = action(fwd, modes, inverse=True)
        for name in ("psi_res", "delta_phase_res", "theta_jn_prime", "sky_u", "sky_v"):
            period = 1.0 if name.startswith("sky") else 2.0
            d = torch.remainder(back[name] - prime_points[name], period)
            assert torch.minimum(d, period - d).max() < 1e-8, (g, name)
        count += action.in_fundamental_domain(fwd).float()
    # a theta_jn residual outside the prior is in no domain (and left alone)
    valid = action._decode(prime_points)[1]["valid"]
    assert 0.3 < float(valid.float().mean()) < 1
    assert torch.all(count[valid] == 1), count[valid].unique(return_counts=True)
    assert torch.all(count[~valid] == 0)


@pytest.mark.parametrize("lock_slope", [1.0, 0.4], ids=["lock", "partial-lock"])
@pytest.mark.parametrize("coordinate", ELLIPSE_COORDINATES)
@pytest.mark.parametrize("phase_mode", ["sky", "conditional"])
def test_ellipse_response_action_matches_physical(phase_mode, coordinate, lock_slope,
                                                  prime_points):
    """In the merger's frame the prime action equals the physical action
    through the reparameterisations: the ellipse's residual and the
    ResponseFit's (psi, phase) residuals, whose conditional phase reads
    theta_jn."""
    from nessai_gw.reparameterisations import PolarisationEllipseReparameterisation

    action = _ellipse_action(phase_mode, coordinate, moved=False, lock_slope=lock_slope)
    rep = _reparam(sheet=action._sheet)
    inc = PolarisationEllipseReparameterisation(
        parameters="theta_jn", ellipse=action._ellipse, coordinate=coordinate)
    acted, _ = action._decode(prime_points)
    cos0 = action._cos_theta_jn(prime_points["theta_jn_prime"], acted["ra"],
                                acted["sin_dec"])
    # the points whose residual decodes inside [0, pi]: the others are out of
    # the prior and not bijective in theta_jn
    if coordinate == "cos":
        ok = torch.abs(cos0) <= 1
    else:
        star = torch.arccos(torch.clamp(action._ellipse.lock_centre(
            action._ellipse.cos_iota_torch(acted["ra"], acted["sin_dec"])), -1, 1))
        theta = prime_points["theta_jn_prime"] * 0.5 * np.pi + star
        ok = (theta > 0) & (theta < np.pi)
    pts = {k: v[ok] for k, v in prime_points.items()}
    acted = {k: v[ok] for k, v in acted.items() if torch.is_tensor(v) and v.shape == ok.shape}
    cos0 = cos0[ok]
    n = len(pts["t_det"])
    phys0 = {"ra": acted["ra"], "sin_dec": acted["sin_dec"], "cos_theta_jn": cos0,
             "psi": acted["psi"], "phase": acted["phase"]}
    base = action._action
    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        phys = base(phys0, modes)
        x = np.zeros(n, dtype=[(k, "f8") for k in ("ra", "dec", "psi", "phase",
                                                    "theta_jn")])
        x["ra"] = phys["ra"].numpy()
        x["dec"] = np.arcsin(phys["sin_dec"].numpy())
        x["psi"] = phys["psi"].numpy()
        x["phase"] = phys["phase"].numpy()
        x["theta_jn"] = np.arccos(np.clip(phys["cos_theta_jn"].numpy(), -1, 1))
        want, _ = _apply(rep, x)
        xp = np.zeros(n, dtype=[("theta_jn_prime", "f8")])
        _, xp, _ = inc.reparameterise(x.copy(), xp, np.zeros(n))
        fwd = action(pts, modes)
        for name in ("psi_res", "delta_phase_res"):
            d = torch.remainder(fwd[name] - torch.as_tensor(want[name]), 2.0)
            assert torch.minimum(d, 2.0 - d).max() < 1e-6, (g, name)
        np.testing.assert_allclose(fwd["theta_jn_prime"].numpy(), xp["theta_jn_prime"],
                                   atol=1e-6, err_msg=f"element {g}")


def test_ellipse_fit_lock_slope():
    """update() fits the lock slope: ~1 on points on the sheet, ~0 where
    cos theta_jn is independent of cos iota*, and odd under the reflection."""
    from nessai_gw.reparameterisations import PolarisationEllipseReparameterisation

    rng = np.random.default_rng(3)
    ellipse = PolarisationEllipse(ET_EMR_PLANE_NORMAL, REFERENCE_TIME, FIDUCIAL)
    ellipse.fit_lock = True
    inc = PolarisationEllipseReparameterisation(parameters="theta_jn", ellipse=ellipse)
    n = 4000
    x = np.zeros(n, dtype=[(k, "f8") for k in ("ra", "dec", "theta_jn")])
    x["ra"] = rng.uniform(0, 2 * np.pi, n)
    x["dec"] = np.arcsin(rng.uniform(-1, 1, n))
    star = ellipse.cos_iota(x["ra"], x["dec"])
    # both reflection images: the reflected sky carries -cos iota*
    x["theta_jn"] = np.arccos(np.clip(star + rng.normal(0, 0.01, n), -1, 1))
    inc.update(x)
    on_sheet = ellipse.lock_slope
    x["theta_jn"] = np.arccos(rng.uniform(-1, 1, n))
    inc.update(x)
    assert ellipse.lock_slope < 0.1
    assert on_sheet > 0.9


@pytest.mark.parametrize("which", ["sheet", "observed"])
def test_preimages_with_domain_matches_full_encoding(which, action, observed_action,
                                                     prime_points):
    """The in-domain pre-images and the domain mask equal the full
    encoding's (:meth:`preimages`, then :meth:`in_fundamental_domain` of each
    row); the rows it leaves out are outside the domain."""
    act = action if which == "sheet" else observed_action
    k = act._action.group_size
    full = act.preimages(prime_points, k)
    rows, mask = act.preimages_with_domain(prime_points, k)
    want = act.in_fundamental_domain(full).to(torch.bool)
    assert torch.equal(mask, want)
    for name in act._prime_names:
        assert torch.equal(rows[name][mask], full[name][mask]), name
    # each point has exactly one image in the domain (a partition)
    n = len(prime_points["t_det"])
    assert torch.all(mask.view(k, n).sum(dim=0) == 1)


def test_independent_copy_of_shared_fits():
    """A plain deep copy shares the ellipse, the sheet and the group action;
    a deep copy asking for independent copies (an i-nessai level) gets its
    own, still shared among the copied holders, and refitting them leaves
    the original alone."""
    from copy import deepcopy
    from types import SimpleNamespace

    from nessai_gw._ellipse import INDEPENDENT_COPY

    action = _ellipse_action("sky", "angle", moved=False)._new
    ellipse, sheet = action._ellipse, action._sheet
    reparam = SimpleNamespace(ellipse=ellipse, sheet=sheet)
    holder = SimpleNamespace(action=action, reparam=reparam)
    plain = deepcopy(holder)
    assert plain.action is action and plain.reparam.ellipse is ellipse
    assert plain.reparam.sheet is sheet

    new = deepcopy(holder, {INDEPENDENT_COPY: True})
    assert new.action is not action
    assert new.reparam.ellipse is not ellipse
    assert new.reparam.sheet is not sheet
    # the copies keep the sharing: the action reads the reparameterisation's
    # fits
    assert new.action._ellipse is new.reparam.ellipse
    assert new.action._sheet is new.reparam.sheet
    slope = ellipse.lock_slope
    new.reparam.ellipse.set_lock_slope(0.25 if slope != 0.25 else 0.5)
    new.reparam.sheet.offset_psi = 0.3
    assert ellipse.lock_slope == slope
    assert sheet.offset_psi != 0.3


# -- psi alone (a likelihood marginalised over the phase) ---------------------

PSI_ONLY_PRIME_NAMES = ["sky_u", "sky_v", "psi_res", "theta_jn_prime"]
MARGINAL_PARAMETERS = [p for p in BNS_PARAMETERS
                       if p not in ("phase", "geocent_time", "luminosity_distance")]


def _psi_reparam(sheet):
    return SheetResidualReparameterisation(
        parameters=["psi"], prior_bounds={"psi": [0, np.pi]}, sheet=sheet)


def test_psi_only_reparam_round_trip_and_jacobian():
    rep = _psi_reparam(_response())
    assert rep.prime_parameters == ["psi_res"] and not rep.has_phase
    assert "theta_jn" not in rep.requires
    x = _physical(2000)
    xp, lj = _apply(rep, x)
    assert xp["psi_res"].min() >= -1 and xp["psi_res"].max() < 1
    y = x.copy()
    y["psi"] = np.nan
    y, _, lj_inv = rep.inverse_reparameterise(y, xp, np.zeros(len(x)))
    assert _circ(y["psi"] - x["psi"], np.pi).max() < 1e-9
    np.testing.assert_allclose(lj, -lj_inv)
    np.testing.assert_allclose(lj, np.log(2 / np.pi))
    # psi_res is psi minus the sky's psi*, and moves by 1 under psi + pi/2
    z = x.copy()
    z["psi"] = np.mod(z["psi"] + np.pi / 2, np.pi)
    zp, _ = _apply(rep, z)
    assert _circ(zp["psi_res"] - xp["psi_res"] - 1.0, 2.0).max() < 1e-9


def test_psi_only_reparam_refits_without_the_phase():
    truth = _response("sky", "sky")
    x = _on_profile(truth, 3000, seed=8)
    x["logL"] = 0.0
    x["logL"][0] = 1.0
    names = [n for n in x.dtype.names if n != "phase"]
    x = x[names].copy()  # the phase is not a live-point field
    rep = _psi_reparam(_response("sky", "sky"))
    rep.update(x)
    xp, _ = _apply(rep, x)
    conc = np.abs(np.mean(np.exp(2j * np.pi * xp["psi_res"])))  # mod the quarter turn
    assert conc > 0.99


@pytest.fixture(scope="module")
def psi_only_action():
    base = _fc.et_group(reference_time=REFERENCE_TIME, polarisation_quarter=True,
                                 phase=False)
    return _fc.prime_action(base, PSI_ONLY_PRIME_NAMES, time=False,
                                           sheet=_response())


@pytest.fixture(scope="module")
def psi_only_points(prime_points):
    return {k: prime_points[k] for k in PSI_ONLY_PRIME_NAMES}


def test_psi_only_action_binds_one_residual(psi_only_action):
    assert psi_only_action._sheet_res == ("psi_res", None)
    assert psi_only_action._action.group_size == 16


def test_psi_only_action_matches_physical(psi_only_action, psi_only_points):
    action = psi_only_action
    rep = _psi_reparam(action._sheet)
    n = len(psi_only_points["sky_u"])
    acted, _ = action._decode(psi_only_points)
    cos0 = -torch.sin(psi_only_points["theta_jn_prime"] * (0.5 * np.pi))
    phys0 = {"ra": acted["ra"], "sin_dec": acted["sin_dec"], "cos_theta_jn": cos0,
             "psi": acted["psi"]}
    base = action._action
    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        phys = base(phys0, modes)
        x = np.zeros(n, dtype=[(k, "f8") for k in ("ra", "dec", "psi")])
        x["ra"] = phys["ra"].numpy()
        x["dec"] = np.arcsin(phys["sin_dec"].numpy())
        x["psi"] = phys["psi"].numpy()
        want, _ = _apply(rep, x)
        fwd = action(psi_only_points, modes)
        d = torch.remainder(fwd["psi_res"] - torch.as_tensor(want["psi_res"]), 2.0)
        assert torch.minimum(d, 2.0 - d).max() < 1e-6, g


def test_psi_only_action_round_trip_and_domain(psi_only_action, psi_only_points):
    n = len(psi_only_points["sky_u"])
    count = torch.zeros(n)
    for g in range(psi_only_action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        fwd = psi_only_action(psi_only_points, modes)
        back = psi_only_action(fwd, modes, inverse=True)
        d = torch.remainder(back["psi_res"] - psi_only_points["psi_res"], 2.0)
        assert torch.minimum(d, 2.0 - d).max() < 1e-8, g
        count += psi_only_action.in_fundamental_domain(fwd).float()
    assert torch.all(count == 1), count.unique(return_counts=True)
    # the domain's polarisation clause is psi_res in [-1, 0)
    inside = psi_only_action.in_fundamental_domain(psi_only_points)
    assert torch.all(psi_only_points["psi_res"][inside] < 0)


def test_psi_only_preimages_with_domain(psi_only_action, psi_only_points):
    k = psi_only_action._action.group_size
    full = psi_only_action.preimages(psi_only_points, k)
    rows, mask = psi_only_action.preimages_with_domain(psi_only_points, k)
    assert torch.equal(mask, psi_only_action.in_fundamental_domain(full).to(torch.bool))
    for name in PSI_ONLY_PRIME_NAMES:
        assert torch.equal(rows[name][mask], full[name][mask]), name
    assert torch.all(mask.view(k, -1).sum(dim=0) == 1)


def test_psi_only_reparameterisations_and_prime_names():
    sheet = _response()
    reps = triangular_group_reparameterisations(
        MARGINAL_PARAMETERS, REFERENCE_TIME, phase_coordinates="sheet-residual",
        sheet_phase=sheet)
    assert reps["sheet-residual"] == {"parameters": ["psi"], "sheet": sheet}
    prime = _prime_parameter_names(
        MARGINAL_PARAMETERS, REFERENCE_TIME, psi_single=True,
        phase_coordinates="sheet-residual", sheet_phase=sheet)
    assert "psi_res" in prime
    assert not {"delta_phase_res", "psi_prime", "psi_x", "t_det"} & set(prime)


@requires_circular
def test_psi_only_proposal_end_to_end(tmp_path):
    """psi_res alone on the circle; a proposal trains and samples."""
    sheet = _response()
    cls = make_et_group_flow_proposal(
        MARGINAL_PARAMETERS, REFERENCE_TIME, phase_reflection=True,
        polarisation_quarter=True, psi_single=True,
        phase_coordinates="sheet-residual", sheet_phase=sheet,
        circular_psi_phase=True, log_mass_ratio=False,
    )
    fm = cls._FlowModelClass
    assert fm.group_size == 16
    assert fm.circular_parameters == ["psi_res"]
    model = _stub_model(MARGINAL_PARAMETERS)
    proposal = cls(
        model, output=str(tmp_path), poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            MARGINAL_PARAMETERS, REFERENCE_TIME, log_mass_ratio=False,
            phase_coordinates="sheet-residual", sheet_phase=sheet),
        flow_config={"ftype": "circular", "n_blocks": 2, "n_neurons": 8,
                     "n_layers": 1, "real_transform": "affine"},
        training_config={"max_epochs": 3, "patience": 3},
        latent_temperature=1.4,
    )
    proposal.initialise()
    circ = _check_trained_proposal(
        proposal, model, _prior_live_points(model, 1000))
    assert set(circ) == {"psi_res"}
