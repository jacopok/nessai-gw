"""The group proposal over the folds of every planar site, end to end: a
proposal trains and samples, and the density of a sample is the one the
mixture evaluates."""

import importlib.util
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nessai_gw.folds import network_group  # noqa: E402
from nessai_gw.group_mixture import (  # noqa: E402
    ET_EMR_PLANE_NORMAL,
    make_et_group_flow_proposal,
    make_triangular_group_flow_proposal,
    triangular_group_reparameterisations,
)


def _load(name):
    path = pathlib.Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location("_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_tc = _load("test_circular.py")
_ts = _load("test_sheet_residual.py")
_tf = _load("test_folds.py")
REFERENCE_TIME = _tc.REFERENCE_TIME
BNS = _tc.BNS_PARAMETERS
MARGINAL = _ts.MARGINAL_PARAMETERS


@pytest.fixture(autouse=True)
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


def _check(proposal, model):
    proposal.initialise()
    proposal.train(_tc._prior_live_points(model, 1000))
    flow = proposal.flow.model
    with torch.no_grad():
        x, log_q = flow.sample_and_log_prob(2000)
        log_p = flow.log_prob(x)
    _, info = flow.prime_space_action._decode(
        {n: x[:, i] for i, n in enumerate(flow.param_names)})
    # outside the prior (theta_jn beyond [0, pi]) every element is the
    # identity, so the mixture counts K branches where the draw has one
    valid = info["valid"].numpy()
    assert valid.mean() > 0.9
    np.testing.assert_allclose(log_q[valid], log_p[valid], rtol=1e-5, atol=1e-5)
    worst = _tc._prior_live_points(model, 1)
    worst["logL"] = -np.inf
    proposal.populate(worst, n_samples=200)
    assert len(proposal.samples) > 0
    assert np.all(np.isfinite(model.log_prior(proposal.samples)))
    return flow


@pytest.mark.parametrize("name, folds, size", [
    ("triangle", "all", 32), ("triangle", ("b1", "b2", "E"), 64),
    ("single", "all", 128), ("single", ("b1", "b2", "E"), 64),
    ("coplanar", "all", 8)])
def test_proposal_with_the_phase(tmp_path, name, folds, size):
    """Every parameter sampled (as the folding demonstration runs), on
    each site's ideal geometry."""
    group = network_group(_tf._ifos(name), REFERENCE_TIME, folds=folds)
    vertex = group.frame.vertex
    cls = make_triangular_group_flow_proposal(
        BNS, REFERENCE_TIME, None, vertex, group=group, log_mass_ratio=False)
    assert cls._FlowModelClass.group_size == size
    model = _tc._stub_model(BNS)
    proposal = cls(
        model, output=str(tmp_path), poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            BNS, REFERENCE_TIME, vertex=vertex, log_mass_ratio=False),
        flow_config={"n_blocks": 2, "n_neurons": 8, "n_layers": 1},
        training_config={"max_epochs": 3, "patience": 3},
    )
    flow = _check(proposal, model)
    assert flow.prime_space_action.group is group


def test_proposal_refuses_a_mismatched_group(tmp_path):
    group = network_group(_tf._ifos("single"), REFERENCE_TIME, phase=False)
    with pytest.raises(ValueError, match="phase"):
        make_triangular_group_flow_proposal(
            BNS, REFERENCE_TIME, None, group.frame.vertex, group=group)
    with pytest.raises(ValueError, match="polarisation quarter"):
        make_et_group_flow_proposal(BNS, REFERENCE_TIME,
                                    polarisation_quarter=False)


@_tc.requires_circular
def test_exchange_proposal_marginal_end_to_end(tmp_path):
    """The best Delta configuration's coordinates (psi relative to the sky,
    the polarisation ellipse, the phase marginalised) with the exchange: a
    32-element proposal trains and samples."""
    from nessai_gw._ellipse import PolarisationEllipse

    sheet = _ts._response()
    ellipse = PolarisationEllipse(ET_EMR_PLANE_NORMAL, REFERENCE_TIME,
                                  _ts.FIDUCIAL)
    cls = make_et_group_flow_proposal(
        MARGINAL, REFERENCE_TIME, polarisation_quarter=True, psi_single=True,
        phase_coordinates="sheet-residual", sheet_phase=sheet,
        circular_psi_phase=True, log_mass_ratio=False,
        polarisation_ellipse=ellipse, polarisation_ellipse_adaptive_width=True,
        exchange=True,
    )
    assert cls._FlowModelClass.group_size == 32
    model = _tc._stub_model(MARGINAL)
    proposal = cls(
        model, output=str(tmp_path), poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            MARGINAL, REFERENCE_TIME, log_mass_ratio=False,
            phase_coordinates="sheet-residual", sheet_phase=sheet,
            polarisation_ellipse=ellipse,
            polarisation_ellipse_adaptive_width=True),
        flow_config={"ftype": "circular", "n_blocks": 2, "n_neurons": 8,
                     "n_layers": 1, "real_transform": "affine"},
        training_config={"max_epochs": 3, "patience": 3},
        latent_temperature=1.4,
    )
    flow = _check(proposal, model)
    # the side clause cuts the base frame: the domain's mass is below one
    assert float(flow._log_domain_mass) < 0
