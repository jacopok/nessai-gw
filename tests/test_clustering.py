"""Tests for the diagonal split in nessai_gw.clustering."""

import numpy as np
import pytest
import torch

from nessai_gw.clustering import (
    MIN_BRANCH_FRACTION,
    DiagonalSplitClusterWrapper,
    diagonal_split_labels,
    gaussian_split_gain,
    make_diagonal_split_cluster_flow,
    rank_gaussianise,
    split_coordinates,
)


def _two_populations(n_plateau=3000, n_clump=3000, n_extra=6, seed=0):
    """Plateau: |cos theta_jn| < |z|, tight inclination over a broad sky;
    clump: |cos theta_jn| > |z|, broad inclination at a compact sky -- the
    heteroscedastic pair seen on ET-Delta.  ``t`` carries (c, z) plus
    ``n_extra`` coordinates whose scale also differs by branch; both signs
    of c and z occur (the fold need not fix them)."""
    rng = np.random.default_rng(seed)
    c = np.concatenate(
        [rng.normal(0.17, 0.05, n_plateau), rng.uniform(0.5, 1.0, n_clump)]
    )
    z = np.concatenate(
        [rng.uniform(0.45, 1.0, n_plateau), rng.normal(0.16, 0.04, n_clump)]
    )
    c *= rng.choice([-1, 1], len(c))
    z *= rng.choice([-1, 1], len(z))
    extra = np.concatenate(
        [
            rng.normal(0.0, 1.0, (n_plateau, n_extra)),
            rng.normal(0.0, 0.1, (n_clump, n_extra)),
        ]
    )
    truth = np.concatenate([np.zeros(n_plateau, int), np.ones(n_clump, int)])
    return c, z, np.column_stack([c, z, extra]), truth


def test_split_coordinates_theta_convention():
    theta = np.array([0.0, 0.3491, np.pi / 2, 2.5])
    canon = np.column_stack([2 * theta / np.pi - 1, [0.1, 0.2, 0.3, 0.4]])
    c, z = split_coordinates(canon, ["theta_jn_prime", "sky_v"])
    np.testing.assert_allclose(c, np.cos(theta), atol=1e-12)
    np.testing.assert_allclose(z, [0.8, 0.6, 0.4, 0.2])


def test_diagonal_labels_compare_moduli():
    c = np.array([0.5, -0.5, 0.5, -0.5, 0.2, -0.9])
    z = np.array([0.4, 0.4, -0.6, -0.6, 0.0, 0.95])
    np.testing.assert_array_equal(diagonal_split_labels(c, z), [1, 1, 0, 0, 1, 0])


def test_gain_of_meaningless_split_is_minus_label_entropy():
    rng = np.random.default_rng(1)
    t = rng.normal(size=(20000, 5))
    labels = rng.integers(0, 2, len(t))
    assert gaussian_split_gain(t, labels) == pytest.approx(
        -np.log(2), abs=0.01
    )


def test_gain_minus_inf_when_a_side_is_too_small():
    t = np.random.default_rng(2).normal(size=(100, 3))
    labels = np.zeros(100, int)
    labels[:2] = 1
    assert gaussian_split_gain(t, labels) == -np.inf


class _FakeWrapper(DiagonalSplitClusterWrapper):
    """Only the state ``_k_want`` reads; ``_split_coords`` reads (c, z) off
    the first two columns of ``t``."""

    def __init__(self, active=False, freeze_min_size=None):
        torch.nn.Module.__init__(self)
        self.n_experts = 2
        self.freeze_min_size = freeze_min_size
        self._k_now = False
        self._n_active = torch.tensor(2 if active else 1)
        self._clustering_seen = torch.tensor(True)
        self._split_gain = torch.full((), -np.inf)

    def _split_coords(self, t):
        return t[:, 0], t[:, 1]


def test_k_want_activates_on_heteroscedastic_split():
    _, _, t, truth = _two_populations()
    w = _FakeWrapper()
    assert w._k_want(t, None, None, None) == 2
    assert float(w._split_gain) > 1.0
    np.testing.assert_array_equal(w._split_labels(t[:, 0], t[:, 1]), truth)


def test_k_want_ignores_zeroed_circular_columns():
    """The routing frame zeroes circular dims (``circular-psi-phase``): the
    constant columns must not make the gain -inf and block the split."""
    _, _, t, _ = _two_populations()
    t = np.column_stack([t[:, :4], np.zeros(len(t)), t[:, 4:], np.zeros(len(t))])
    w = _FakeWrapper()
    assert w._k_want(t, None, None, None) == 2
    assert np.isfinite(float(w._split_gain)) and float(w._split_gain) > 1.0


def test_k_want_stays_one_on_single_gaussian():
    """An isotropic Gaussian: the diagonal halves it with a negative gain
    (about -0.43 nat/pt in the plane), as the prior early in a run."""
    t = np.random.default_rng(4).normal(size=(6000, 6))
    w = _FakeWrapper()
    assert w._k_want(t, None, None, None) == 1
    assert float(w._split_gain) < 0


def test_rank_gaussianise_keeps_order_with_normal_marginal():
    x = np.random.default_rng(5).standard_cauchy((4001, 2))
    z = rank_gaussianise(x)
    assert np.array_equal(np.argsort(z, axis=0), np.argsort(x, axis=0))
    assert np.allclose(z.mean(0), 0.0, atol=1e-12)
    assert np.allclose(z.std(0), 1.0, atol=0.01)


def _blind_band(n=6000, seed=6):
    """(c, z) uniform plus Gaussian coordinates, and a chirp distance
    ``d / |response|`` (``d`` uniform in volume) whose response vanishes
    near the plane (``z = 0``), all on the plateau side of the diagonal:
    the heavy tail there is the only structure."""
    rng = np.random.default_rng(seed)
    c, z = rng.uniform(-1, 1, size=n), rng.uniform(-1, 1, size=n)
    d = rng.uniform(size=n) ** (1 / 3)
    response = np.abs(z) + 0.01 * rng.uniform(size=n)
    t = np.column_stack([c, z, d / response, rng.normal(size=(n, 4))])
    return t


class _NamedFakeWrapper(_FakeWrapper):
    def __init__(self, names, **kwargs):
        super().__init__(**kwargs)
        self.experts = [type("Expert", (), {"param_names": names})()]


def test_k_want_ignores_heavy_chirp_distance_tail():
    """The chirp distance diverging near the plane must not count towards
    the gain: rank-Gaussianised, the tail's share of it is gone."""
    t = _blind_band()
    names = ["theta_jn_prime", "sky_v", "chirp_distance", "a", "b", "c", "d"]
    raw = _NamedFakeWrapper(names)
    raw.rank_gaussian_params = ()
    raw._k_want(t, None, None, None)
    w = _NamedFakeWrapper(names)
    assert w._k_want(t, None, None, None) == 1
    assert float(w._split_gain) < 0 < float(raw._split_gain)
    assert float(raw._split_gain) - float(w._split_gain) > 0.5


def test_k_want_respects_activate_min_round():
    _, _, t, _ = _two_populations()
    w = _FakeWrapper()
    w.activate_min_round = 3
    assert [w._k_want(t, None, None, None) for _ in range(3)] == [1, 1, 2]


def test_active_split_collapses_when_gain_drops():
    _, _, t, _ = _two_populations()
    w = _FakeWrapper(active=True)
    assert w._k_want(t, None, None, None) == 2
    t_single = np.random.default_rng(5).normal(size=(6000, t.shape[1]))
    assert w._k_want(t_single, None, None, None) == 1


def test_hold_structure_keeps_k():
    _, _, t, _ = _two_populations()
    t_single = np.random.default_rng(5).normal(size=(6000, t.shape[1]))
    w = _FakeWrapper(active=True)
    w.hold_structure = True
    assert w._k_want(t_single, None, None, None) == 2
    w = _FakeWrapper()
    w.hold_structure = True
    assert w._k_want(t, None, None, None) == 1


def test_action_split_coordinates_angle_sine():
    """The prime-space action decodes (cos theta_jn, z) from the angle-sine
    coordinate and sky_v."""
    from nessai_gw.group_mixture import (
        ETTriangleGroupAction,
        PrimeSpaceTriangularGroupAction,
    )

    base = ETTriangleGroupAction(
        reference_time=1187008882.4, polarisation_quarter=True
    )
    names = ["sky_u", "sky_v", "psi_prime", "delta_phase", "theta_jn_prime",
             "t_det"]
    action = PrimeSpaceTriangularGroupAction(base, names)
    theta = torch.tensor([0.1, 1.2, 2.0, 3.0], dtype=torch.float64)
    v = torch.tensor([0.05, 0.3, 0.6, 0.9], dtype=torch.float64)
    pts = dict(
        sky_u=torch.tensor([0.1, 0.4, 0.7, 0.9], dtype=torch.float64),
        sky_v=v,
        theta_jn_prime=2 * theta / np.pi - 1,
    )
    c, z = action.split_coordinates(pts)
    np.testing.assert_allclose(c.numpy(), np.cos(theta.numpy()), atol=1e-12)
    np.testing.assert_allclose(z.numpy(), 1 - 2 * v.numpy())


class _StubExpert(torch.nn.Module):
    group_size = 8

    def _carry_over_group_state(self, old):
        pass


def test_split_gain_is_state_and_survives_reset_carry_over():
    cls = type("W", (DiagonalSplitClusterWrapper,), {})
    old = cls([_StubExpert(), _StubExpert()], 4)
    assert "_split_gain" in old.state_dict()
    old._split_gain.fill_(1.2)
    new = cls([_StubExpert(), _StubExpert()], 4)
    new._carry_over_group_state(old)
    assert float(new._split_gain) == pytest.approx(1.2)


def test_make_diagonal_split_cluster_flow_sets_attributes():
    from nessai.flowmodel.group_mixture import ClusteredGroupMixtureFlowModel

    from nessai_gw.group_mixture import ETTriangleGroupAction

    action = ETTriangleGroupAction(
        reference_time=1187008882.4, polarisation_quarter=True
    )
    kw = dict(
        group_action_fn=action,
        group_size=action.group_size,
        param_names=[
            "sky_u",
            "sky_v",
            "psi_prime",
            "delta_phase",
            "theta_jn_prime",
            "t_det",
        ],
        in_fundamental_domain=action.in_fundamental_domain,
    )
    cls = make_diagonal_split_cluster_flow(**kw)
    assert issubclass(cls, ClusteredGroupMixtureFlowModel)
    assert cls.n_clusters_max == 2
    assert cls.wrapper_cls.gain_on == DiagonalSplitClusterWrapper.gain_on
    assert cls.wrapper_cls.activate_fraction == MIN_BRANCH_FRACTION

    cls2 = make_diagonal_split_cluster_flow(
        gain_on=0.7,
        gain_off=0.1,
        activate_fraction=0.08,
        activate_min_round=5,
        **kw,
    )
    w = cls2.wrapper_cls
    assert (
        w.gain_on,
        w.gain_off,
        w.activate_fraction,
        w.activate_min_round,
    ) == (0.7, 0.1, 0.08, 5)


def test_dying_side_keeps_split_until_empty():
    """With ``freeze_min_size`` set, a side below it keeps k=2 whatever the
    gain or fraction floor say, and collapses at once when its last point is
    gone."""
    _, _, t, _ = _two_populations()
    w = _FakeWrapper(active=True, freeze_min_size=200)
    assert w._k_want(t, None, None, None) == 2
    lab = w._split_labels(t[:, 0], t[:, 1])
    small = int(lab.sum() < len(lab) / 2)
    idx_small = np.flatnonzero(lab == small)
    keep = np.concatenate([np.flatnonzero(lab != small), idx_small[:30]])
    t_dying = t[keep]
    # 30 points: below freeze_min_size, and below the 1 % fraction floor
    assert 30 / len(t_dying) < w.min_branch_fraction_floor
    assert w._k_want(t_dying, None, None, None) == 2
    assert not w._k_now
    t_gone = t[np.flatnonzero(lab != small)]
    assert w._k_want(t_gone, None, None, None) == 1
    assert w._k_now


def test_split_not_born_with_a_side_below_the_freeze_size():
    """The split must not activate while its smaller side would be frozen
    (or not yet thawed) at once: that expert would never be trained.  The
    count is of unique rows, as in ``_update_frozen``."""
    # 5 % clump side: 300 unique points, gain well above gain_on
    _, _, t, _ = _two_populations(n_plateau=5700, n_clump=300)
    assert _FakeWrapper(freeze_min_size=100)._k_want(t, None, None, None) == 2
    assert _FakeWrapper(freeze_min_size=200)._k_want(t, None, None, None) == 1
    assert _FakeWrapper(freeze_min_size=500)._k_want(t, None, None, None) == 1
    # doubled training set (boundary inversion): 600 routed rows, but only
    # the 300 unique ones count
    w = _FakeWrapper(freeze_min_size=200)
    w.n_unique_rows = len(t)
    assert w._k_want(np.concatenate([t, t]), None, None, None) == 1
    w = _FakeWrapper(freeze_min_size=100)
    w.n_unique_rows = len(t)
    assert w._k_want(np.concatenate([t, t]), None, None, None) == 2


def test_without_freeze_small_side_collapses_by_fraction_floor():
    _, _, t, _ = _two_populations()
    w = _FakeWrapper(active=True)
    assert w._k_want(t, None, None, None) == 2
    lab = w._split_labels(t[:, 0], t[:, 1])
    small = int(lab.sum() < len(lab) / 2)
    keep = np.concatenate(
        [np.flatnonzero(lab != small), np.flatnonzero(lab == small)[:10]]
    )
    assert w._k_want(t[keep], None, None, None) == 1
    assert not w._k_now


class _ResettableStub(torch.nn.Module):
    group_size = 8

    def __init__(self):
        super().__init__()
        self.register_buffer("_canon_seen", torch.ones(3, dtype=torch.bool))
        self._domain_mass_seen = True

    def _carry_over_group_state(self, old):
        pass


def _shrink_wrapper(k=2, ref=(1.0, 1.0)):
    cls = type("W", (DiagonalSplitClusterWrapper,), {})
    w = cls([_ResettableStub(), _ResettableStub()], 4, freeze_min_size=50)
    w._n_active.fill_(k)
    if ref is not None:
        w._expert_ref_size = np.array(ref, dtype=float)
        w._expert_ref_k = k
    if hasattr(w, "_trained"):
        w._trained.fill_(True)
    return w


def _labels(n0, n1):
    return torch.as_tensor(np.r_[np.zeros(n0), np.ones(n1)].astype(int))


def test_shrink_reset_skips_frozen_experts():
    w = _shrink_wrapper(ref=(0.9, 0.9))
    w._frozen[0] = True
    w._maybe_reset_shrunk_experts(_labels(80, 20))
    assert bool(w.experts[0]._canon_seen.all())       # frozen: untouched
    assert not bool(w.experts[1]._canon_seen.any())   # 0.9 -> 0.2: reset
    if hasattr(w, "_trained"):
        # a reset expert must train again before it may be frozen
        assert bool(w._trained[0]) and not bool(w._trained[1])


def test_shrink_reset_ignores_mirror_copies():
    """The reference is a share of the rows: dropping the mirror copies
    (every count halved) is not a shrink."""
    w = _shrink_wrapper(ref=None)
    w._maybe_reset_shrunk_experts(_labels(6000, 9000))
    w._maybe_reset_shrunk_experts(_labels(3000, 4500))
    assert all(bool(e._canon_seen.all()) for e in w.experts)
    np.testing.assert_allclose(w._expert_ref_size, [0.4, 0.6])


def test_shrink_reset_restarts_when_the_split_switches_on():
    w = _shrink_wrapper(k=1, ref=None)
    w._maybe_reset_shrunk_experts(_labels(15000, 0))
    w._n_active.fill_(2)
    w._maybe_reset_shrunk_experts(_labels(4000, 11000))
    assert all(bool(e._canon_seen.all()) for e in w.experts)
    np.testing.assert_allclose(w._expert_ref_size, [4 / 15, 11 / 15])
    # a real shrink of expert 0 since then still resets it
    w._maybe_reset_shrunk_experts(_labels(1500, 13500))
    assert not bool(w.experts[0]._canon_seen.any())
    assert bool(w.experts[1]._canon_seen.all())
    assert w._expert_was_reset


def test_shrink_reset_held():
    w = _shrink_wrapper(ref=(0.9, 0.9))
    w.hold_structure = True
    w._maybe_reset_shrunk_experts(_labels(80, 20))
    assert all(bool(e._canon_seen.all()) for e in w.experts)


def test_make_diagonal_split_cluster_flow_forwards_freeze_options():
    from nessai_gw.group_mixture import ETTriangleGroupAction

    action = ETTriangleGroupAction(
        reference_time=1187008882.4, polarisation_quarter=True
    )
    cls = make_diagonal_split_cluster_flow(
        freeze_min_size=150,
        importance_weights=True,
        group_action_fn=action,
        group_size=action.group_size,
        param_names=["sky_u", "sky_v", "psi_prime", "delta_phase",
                     "theta_jn_prime", "t_det"],
        in_fundamental_domain=action.in_fundamental_domain,
    )
    assert cls.freeze_min_size == 150
    assert cls.importance_weights is True


_REFERENCE_TIME = 1187008882.4
_BNS_PARAMETERS = [
    "chirp_mass", "mass_ratio", "chi_1", "chi_2", "luminosity_distance",
    "theta_jn", "psi", "phase", "ra", "dec", "geocent_time",
]
_BOUNDS = {
    "chirp_mass": [1.19, 1.21], "mass_ratio": [0.5, 1.0],
    "chi_1": [-0.05, 0.05], "chi_2": [-0.05, 0.05],
    "luminosity_distance": [25.0, 4000.0], "theta_jn": [0.0, np.pi],
    "psi": [0.0, np.pi], "phase": [0.0, 2 * np.pi],
    "ra": [0.0, 2 * np.pi], "dec": [-np.pi / 2, np.pi / 2],
    "geocent_time": [_REFERENCE_TIME - 0.1, _REFERENCE_TIME + 0.1],
}


def _stub_model():
    from nessai.model import Model

    class _StubModel(Model):
        def __init__(self):
            self.names = list(_BNS_PARAMETERS)
            self.bounds = {k: np.asarray(_BOUNDS[k]) for k in self.names}

        def log_prior(self, x):
            return np.log(self.in_bounds(x), dtype=float)

        def log_likelihood(self, x):
            return np.zeros(len(np.atleast_1d(x)))

    model = _StubModel()
    model.set_rng(np.random.default_rng(0))
    return model


def _prior_live_points(model, n, seed=7):
    from nessai.livepoint import numpy_array_to_live_points

    names = list(model.names)
    rng = np.random.default_rng(seed)
    theta = np.column_stack([rng.uniform(*model.bounds[p], n) for p in names])
    theta[:, names.index("theta_jn")] = np.arccos(rng.uniform(-1, 1, n))
    theta[:, names.index("dec")] = np.arcsin(rng.uniform(-1, 1, n))
    live = numpy_array_to_live_points(theta, names)
    live["logL"] = 0.0
    live["logP"] = model.log_prior(live)
    return live


def test_split_coordinates_end_to_end_with_the_polarisation_ellipse(tmp_path):
    """On a real ET proposal with the polarisation ellipse (whose
    ``theta_jn_prime`` is a residual, not the angle), the wrapper's split
    coordinates are the physical ``|cos theta_jn|`` and ``|cos theta|``
    (the sky's component along the plane normal)."""
    from nessai.livepoint import live_points_to_array

    from nessai_gw._ellipse import PolarisationEllipse
    from nessai_gw.group_mixture import (
        ET_EMR_PLANE_NORMAL,
        make_et_group_flow_proposal,
        triangular_group_reparameterisations,
    )
    ellipse = PolarisationEllipse(
        ET_EMR_PLANE_NORMAL,
        _REFERENCE_TIME,
        dict(ra=3.4462, dec=-0.4081, psi=1.57, theta_jn=0.3491),
    )
    cls = make_et_group_flow_proposal(
        _BNS_PARAMETERS, _REFERENCE_TIME, phase_reflection=True,
        polarisation_quarter=True, psi_single=True, log_mass_ratio=False,
        n_clusters_max=2, flow_model_factory=make_diagonal_split_cluster_flow,
        polarisation_ellipse=ellipse,
    )
    model = _stub_model()
    proposal = cls(
        model,
        output=str(tmp_path),
        poolsize=200,
        reparameterisations=triangular_group_reparameterisations(
            _BNS_PARAMETERS, _REFERENCE_TIME, log_mass_ratio=False,
            polarisation_ellipse=ellipse,
        ),
        flow_config={"n_blocks": 2, "n_neurons": 8, "n_layers": 1},
        training_config={"max_epochs": 2, "patience": 2},
    )
    proposal.initialise()
    live = _prior_live_points(model, 1000)
    proposal.train(live)
    wrapper = proposal.flow.model
    assert isinstance(wrapper, DiagonalSplitClusterWrapper)
    x_prime, _ = proposal.rescale(live)
    x = torch.as_tensor(
        np.ascontiguousarray(
            live_points_to_array(x_prime, proposal.prime_parameters)
        ),
        dtype=torch.get_default_dtype(),
    )
    with torch.no_grad():
        # the leading rows are the points themselves (mirror copies follow)
        t = wrapper._fold_to_base(x).cpu().numpy()[: len(live)]
    c, z = wrapper._split_coords(t)
    np.testing.assert_allclose(
        np.abs(c), np.abs(np.cos(live["theta_jn"])), atol=1e-5
    )
    R = np.asarray(wrapper.experts[0].prime_space_action.sky_frame_rotation)
    cd = np.cos(live["dec"])
    v_eq = np.stack(
        [cd * np.cos(live["ra"]), cd * np.sin(live["ra"]), np.sin(live["dec"])]
    )
    np.testing.assert_allclose(np.abs(z), np.abs((R @ v_eq)[2]), atol=1e-5)
