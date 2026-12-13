"""Tests for the triangular-detector group-mixture proposal wiring in :mod:`nessai_gw.group_mixture`.

These exercise the prime-space adapter, the reparameterisation profile, the
prime-name probe and the proposal factory.  Only the proposal-factory tests
need a version of nessai that ships ``nessai.flowmodel.group_mixture``; they
skip otherwise.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nessai_gw.group_mixture import (  # noqa: E402
    ETTriangleGroupAction,
    PrimeSpaceTriangularGroupAction,
    TriangularDetectorGroupAction,
    _prime_parameter_names,
    recommended_polarisation_offset,
    triangular_group_reparameterisations,
    make_et_group_flow_proposal,
)

REFERENCE_TIME = 1187008882.4

BNS_PARAMETERS = [
    "chirp_mass",
    "mass_ratio",
    "chi_1",
    "chi_2",
    "lambda_1",
    "lambda_2",
    "luminosity_distance",
    "theta_jn",
    "psi",
    "phase",
    "ra",
    "dec",
    "geocent_time",
]

PRIME_NAMES = [
    "sky_u",
    "sky_v",
    "psi_x",
    "psi_y",
    "delta_phase",
    "theta_jn_prime",
    "t_det",
]

def _has_group_mixture():
    try:
        import nessai.flowmodel.group_mixture  # noqa: F401

        return True
    except ImportError:
        return False


requires_group_mixture = pytest.mark.skipif(
    not _has_group_mixture(),
    reason="nessai.flowmodel.group_mixture not available",
)


def test_triangular_group_reparameterisations():
    reps = triangular_group_reparameterisations(BNS_PARAMETERS, REFERENCE_TIME)
    assert reps["chi_1"] == {"reparameterisation": "aligned-spin"}
    assert reps["chi_2"] == {"reparameterisation": "aligned-spin"}
    assert reps["lambda_1"]["reparameterisation"] == "logit"
    assert reps["lambda_1"]["update_bounds"] is False
    assert reps["theta_jn"] == {
        "reparameterisation": "angle-sine",
        "update_bounds": False,
    }
    assert (
        reps["geocent_time"]["reparameterisation"] == "detector-center-time"
    )
    assert reps["geocent_time"]["reference_time"] == pytest.approx(
        REFERENCE_TIME
    )
    assert len(reps["geocent_time"]["vertex"]) == 3
    assert reps["phase"] == {"reparameterisation": "polarisation-phase"}
    # parameters that get the default GW reparameterisation are not listed
    assert "ra" not in reps
    assert "psi" not in reps
    assert "chirp_mass" not in reps


@pytest.fixture(scope="module")
def prime_points():
    rng = np.random.default_rng(2024)
    n = 4000
    psi = rng.uniform(0, np.pi, n)
    r_psi = rng.uniform(0.5, 1.5, n)
    # single [-1, 1) polarisation-phase coordinate
    delta_phase = rng.uniform(-1.0, 1.0, n)
    return {
        # equal-area sky, uniform on the unit square under the sky prior
        "sky_u": torch.as_tensor(rng.uniform(0, 1, n)),
        "sky_v": torch.as_tensor(rng.uniform(0, 1, n)),
        "psi_x": torch.as_tensor(r_psi * np.cos(2.0 * psi)),
        "psi_y": torch.as_tensor(r_psi * np.sin(2.0 * psi)),
        "delta_phase": torch.as_tensor(delta_phase),
        "theta_jn_prime": torch.as_tensor(rng.uniform(-1, 1, n)),
        # detector-centre arrival time (invariant under the group)
        "t_det": torch.as_tensor(rng.uniform(-20, 20, n)),
    }


def test_et_action_is_triangular_subclass():
    assert issubclass(ETTriangleGroupAction, TriangularDetectorGroupAction)


@pytest.fixture(scope="module")
def prime_action():
    base = ETTriangleGroupAction(reference_time=REFERENCE_TIME)
    return PrimeSpaceTriangularGroupAction(base, PRIME_NAMES)


@pytest.fixture(scope="module")
def prime_action_16():
    base = ETTriangleGroupAction(
        reference_time=REFERENCE_TIME, phase_reflection=True
    )
    return PrimeSpaceTriangularGroupAction(base, PRIME_NAMES)


def test_prime_space_action_missing_coordinate():
    base = ETTriangleGroupAction(reference_time=REFERENCE_TIME)
    with pytest.raises(RuntimeError, match="prime space is missing"):
        PrimeSpaceTriangularGroupAction(base, ["sky_u", "sky_v"])


@pytest.mark.parametrize("g", range(ETTriangleGroupAction.group_size))
def test_prime_space_action_inverse_round_trip(prime_action, prime_points, g):
    n = len(prime_points["t_det"])
    modes = torch.full((n,), g, dtype=torch.long)
    mapped = prime_action(prime_points, modes)
    back = prime_action(mapped, modes, inverse=True)
    for name in PRIME_NAMES:
        assert torch.allclose(
            back[name], prime_points[name], atol=1e-6, rtol=1e-6
        ), name


def test_prime_space_action_identity(prime_action, prime_points):
    n = len(prime_points["t_det"])
    modes = torch.zeros(n, dtype=torch.long)
    mapped = prime_action(prime_points, modes)
    for name in PRIME_NAMES:
        assert torch.allclose(
            mapped[name], prime_points[name], atol=1e-6, rtol=1e-6
        ), name


def test_prime_space_action_t_det_invariant(prime_action, prime_points):
    """The detector-centre arrival time is carried through untouched by every
    group element (Tissino et al. 2026, arXiv:2606.04918)."""
    n = len(prime_points["t_det"])
    for g in range(ETTriangleGroupAction.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        mapped = prime_action(prime_points, modes)
        assert torch.equal(mapped["t_det"], prime_points["t_det"]), g


def _decode_pair(px, py, scale):
    r = torch.hypot(px, py)
    ang = torch.remainder(torch.atan2(py, px), 2 * np.pi) / scale
    return ang, r


def _decode_delta_phase(prime, scale=1.0):
    """Single ``delta_phase`` coordinate in ``[-1, 1)`` -> physical angle."""
    return torch.remainder((prime + 1.0) * np.pi / scale, 2 * np.pi)


def _to_physical(points):
    """prime-space dict -> physical (ra, sin_dec, cos_theta_jn, psi, phase)."""
    # Flow sky coordinates are detector-frame; rotate back to equatorial to
    # match PrimeSpaceTriangularGroupAction._decode.
    _R = torch.as_tensor(
        ETTriangleGroupAction(
            reference_time=REFERENCE_TIME
        ).sky_frame_rotation
    )
    # EqualAreaSky: (sky_u, sky_v) -> detector-frame unit vector
    lam_f = 2 * np.pi * points["sky_u"]
    z_f = torch.clamp(1.0 - 2.0 * points["sky_v"], -1.0, 1.0)
    rho = torch.sqrt(torch.clamp(1.0 - z_f * z_f, min=0.0))
    _dx, _dy, _dz = rho * torch.cos(lam_f), rho * torch.sin(lam_f), z_f
    sx = _R[0, 0] * _dx + _R[1, 0] * _dy + _R[2, 0] * _dz
    sy = _R[0, 1] * _dx + _R[1, 1] * _dy + _R[2, 1] * _dz
    sz = _R[0, 2] * _dx + _R[1, 2] * _dy + _R[2, 2] * _dz
    r_sky = torch.sqrt(sx * sx + sy * sy + sz * sz)
    ra = torch.remainder(torch.atan2(sy, sx), 2 * np.pi)
    sin_dec = torch.clamp(sz / r_sky, -1.0, 1.0)
    psi, _ = _decode_pair(points["psi_x"], points["psi_y"], 2.0)
    dphase = _decode_delta_phase(points["delta_phase"])
    u = points["theta_jn_prime"]
    # angle-sine: u = 2 theta_jn / pi - 1  ->  cos(theta_jn) sign = -sign(u)
    cos_theta_jn = torch.cos(0.5 * np.pi * (u + 1.0))
    sign_ct = -torch.sign(u)
    phase = torch.remainder(dphase - sign_ct * psi, 2 * np.pi)
    return {
        "ra": ra,
        "sin_dec": sin_dec,
        "cos_theta_jn": cos_theta_jn,
        "psi": psi,
        "phase": phase,
    }


def _delta_phase_from_physical(phys):
    return torch.remainder(
        phys["phase"] + torch.sign(phys["cos_theta_jn"]) * phys["psi"],
        2 * np.pi,
    )


def test_prime_space_action_physical_phase_invariant(prime_action, prime_points):
    """The group-invariant physical ``phase`` is unchanged by every element."""
    n = len(prime_points["t_det"])
    phase0 = _to_physical(prime_points)["phase"]
    for g in range(ETTriangleGroupAction.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        mapped = prime_action(prime_points, modes)
        d = torch.remainder(_to_physical(mapped)["phase"] - phase0, 2 * np.pi)
        d = torch.minimum(d, 2 * np.pi - d)
        assert d.max() < 1e-5, g


def test_prime_space_action_preserves_radii(prime_action, prime_points):
    n = len(prime_points["t_det"])
    r_psi = torch.hypot(prime_points["psi_x"], prime_points["psi_y"])
    for g in range(ETTriangleGroupAction.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        mapped = prime_action(prime_points, modes)
        r_psi_t = torch.hypot(mapped["psi_x"], mapped["psi_y"])
        assert torch.allclose(r_psi_t, r_psi, atol=1e-6)
        # single delta_phase coordinate stays in [-1, 1)
        assert torch.all(mapped["delta_phase"] >= -1.0 - 1e-9)
        assert torch.all(mapped["delta_phase"] < 1.0 + 1e-9)


def test_prime_space_action_delta_phase_matches_physical(
    prime_action, prime_points
):
    """The adapter's delta_phase == (decode fully -> run the physical action ->
    apply ``phase' + sign(cos theta_jn') * psi'``)."""
    n = len(prime_points["t_det"])
    base = prime_action._action
    phys0 = _to_physical(prime_points)
    for g in range(ETTriangleGroupAction.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        phys = base(phys0, modes)
        want = _delta_phase_from_physical(phys)
        mapped = prime_action(prime_points, modes)
        got = _decode_delta_phase(mapped["delta_phase"])
        d = torch.remainder(got - want, 2 * np.pi)
        d = torch.minimum(d, 2 * np.pi - d)
        assert d.max() < 1e-5, g


@pytest.mark.parametrize("g", range(16))
def test_prime_space_action_16_inverse_round_trip(
    prime_action_16, prime_points, g
):
    n = len(prime_points["t_det"])
    modes = torch.full((n,), g, dtype=torch.long)
    mapped = prime_action_16(prime_points, modes)
    back = prime_action_16(mapped, modes, inverse=True)
    for name in PRIME_NAMES:
        assert torch.allclose(
            back[name], prime_points[name], atol=1e-6, rtol=1e-6
        ), (g, name)


def test_prime_space_action_16_physical_phase(prime_action_16, prime_points):
    """Physical phase is invariant mod 2pi for modes 0..7 and shifted by pi
    for modes 8..15 (invariant mod pi across all 16)."""
    n = len(prime_points["t_det"])
    phase0 = _to_physical(prime_points)["phase"]
    for g in range(16):
        modes = torch.full((n,), g, dtype=torch.long)
        mapped = prime_action_16(prime_points, modes)
        got = _to_physical(mapped)["phase"]
        shift = np.pi if g >= 8 else 0.0
        d = torch.remainder(got - phase0 - shift, 2 * np.pi)
        d = torch.minimum(d, 2 * np.pi - d)
        assert d.max() < 1e-5, g
        # always invariant modulo pi
        dpi = torch.remainder(got - phase0, np.pi)
        dpi = torch.minimum(dpi, np.pi - dpi)
        assert dpi.max() < 1e-5, g


def test_prime_space_action_16_delta_phase_matches_physical(
    prime_action_16, prime_points
):
    n = len(prime_points["t_det"])
    base = prime_action_16._action
    phys0 = _to_physical(prime_points)
    for g in range(16):
        modes = torch.full((n,), g, dtype=torch.long)
        phys = base(phys0, modes)
        want = _delta_phase_from_physical(phys)
        mapped = prime_action_16(prime_points, modes)
        got = _decode_delta_phase(mapped["delta_phase"])
        d = torch.remainder(got - want, 2 * np.pi)
        d = torch.minimum(d, 2 * np.pi - d)
        assert d.max() < 1e-5, g


def _in_domain_count(action, prime_points, group_size):
    """For each point, how many of its ``group_size`` orbit images the adapter
    reports as canonical."""
    n = len(prime_points["t_det"])
    count = torch.zeros(n)
    for g in range(group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        image = action(prime_points, modes)
        count += action.in_fundamental_domain(image).float()
    return count


def test_prime_space_fundamental_domain_partitions_orbit(
    prime_action, prime_points
):
    """Exactly one of the 8 orbit images is canonical (generic points)."""
    count = _in_domain_count(prime_action, prime_points, 8)
    assert torch.all(count == 1), count.unique(return_counts=True)


def test_prime_space_16_fundamental_domain_partitions_orbit(
    prime_action_16, prime_points
):
    """With ``phase_reflection`` exactly one of the 16 orbit images is
    canonical, and it is the one with ``delta_phase in [0, pi)`` -- i.e. the
    Z2 is folded on the flow coordinate, not the (unconstrained) raw phase."""
    count = _in_domain_count(prime_action_16, prime_points, 16)
    assert torch.all(count == 1), count.unique(return_counts=True)

    n = len(prime_points["t_det"])
    for g in range(16):
        modes = torch.full((n,), g, dtype=torch.long)
        image = prime_action_16(prime_points, modes)
        canon = prime_action_16.in_fundamental_domain(image)
        dphase = _decode_delta_phase(image["delta_phase"])
        assert torch.all(dphase[canon] < np.pi + 1e-6), g


# ---------------------------------------------------------------------------
# arg-alpha-beta phase coordinates
# ---------------------------------------------------------------------------
ARG_AB_PRIME_NAMES = [
    "sky_u",
    "sky_v",
    "arg_alpha",
    "arg_beta",
    "theta_jn_prime",
    "t_det",
]


@pytest.fixture(scope="module")
def arg_ab_prime_points():
    rng = np.random.default_rng(7)
    n = 4000
    return {
        "sky_u": torch.as_tensor(rng.uniform(0, 1, n)),
        "sky_v": torch.as_tensor(rng.uniform(0, 1, n)),
        "arg_alpha": torch.as_tensor(rng.uniform(-1.0, 1.0, n)),
        "arg_beta": torch.as_tensor(rng.uniform(-1.0, 1.0, n)),
        "theta_jn_prime": torch.as_tensor(rng.uniform(-1, 1, n)),
        "t_det": torch.as_tensor(rng.uniform(-20, 20, n)),
    }


def _arg_ab_of(psi, phase):
    return (
        torch.remainder(phase - psi, 2 * np.pi) / np.pi - 1.0,
        torch.remainder(phase + psi, 2 * np.pi) / np.pi - 1.0,
    )


@pytest.mark.parametrize("polarisation_quarter", [False, True])
def test_triangular_group_reparameterisations_arg_alpha_beta(
    polarisation_quarter,
):
    reps = triangular_group_reparameterisations(
        BNS_PARAMETERS, REFERENCE_TIME, phase_coordinates="arg-alpha-beta"
    )
    assert "phase" not in reps
    assert reps["arg-alpha-beta"] == {"parameters": ["psi", "phase"]}
    # the polarisation-phase / psi entries are gone
    assert "psi" not in reps


def test_triangular_group_reparameterisations_bad_phase_coordinates():
    with pytest.raises(ValueError, match="phase_coordinates"):
        triangular_group_reparameterisations(
            BNS_PARAMETERS, REFERENCE_TIME, phase_coordinates="nope"
        )


def test_prime_parameter_names_arg_alpha_beta():
    prime = _prime_parameter_names(
        BNS_PARAMETERS, REFERENCE_TIME, phase_coordinates="arg-alpha-beta"
    )
    assert "arg_alpha" in prime and "arg_beta" in prime
    assert "delta_phase" not in prime
    assert "psi_x" not in prime and "psi_prime" not in prime


@pytest.fixture(scope="module", params=[False, True],
                ids=["group8", "group32"])
def arg_ab_action(request):
    base = ETTriangleGroupAction(
        reference_time=REFERENCE_TIME,
        polarisation_quarter=request.param,
        phase_reflection=request.param,
    )
    return PrimeSpaceTriangularGroupAction(base, ARG_AB_PRIME_NAMES)


def test_arg_ab_action_detected(arg_ab_action):
    assert arg_ab_action._arg_ab == ("arg_alpha", "arg_beta")


def test_arg_ab_action_inverse_round_trip(arg_ab_action, arg_ab_prime_points):
    n = len(arg_ab_prime_points["t_det"])
    for g in range(arg_ab_action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        fwd = arg_ab_action(arg_ab_prime_points, modes)
        back = arg_ab_action(fwd, modes, inverse=True)
        for name in ARG_AB_PRIME_NAMES:
            d = (back[name] - arg_ab_prime_points[name]).abs().max()
            assert d < 1e-9, (g, name, float(d))


def test_arg_ab_action_t_det_and_theta_jn(arg_ab_action, arg_ab_prime_points):
    n = len(arg_ab_prime_points["t_det"])
    for g in range(arg_ab_action._action.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        fwd = arg_ab_action(arg_ab_prime_points, modes)
        assert torch.allclose(fwd["t_det"], arg_ab_prime_points["t_det"])
        assert torch.allclose(
            fwd["theta_jn_prime"].abs(),
            arg_ab_prime_points["theta_jn_prime"].abs(),
        )
        for k in ("arg_alpha", "arg_beta"):
            assert fwd[k].min() >= -1 - 1e-9 and fwd[k].max() < 1 + 1e-9


def test_arg_ab_action_fundamental_domain_partitions_orbit(
    arg_ab_action, arg_ab_prime_points
):
    count = _in_domain_count(
        arg_ab_action, arg_ab_prime_points, arg_ab_action._action.group_size
    )
    assert torch.all(count == 1), count.unique(return_counts=True)


def test_arg_ab_action_matches_physical(arg_ab_action, arg_ab_prime_points):
    """The prime (arg_alpha, arg_beta) action equals the physical action on
    (psi, phase) mapped through arg-alpha-beta."""
    n = len(arg_ab_prime_points["t_det"])
    acted, _ = arg_ab_action._decode(arg_ab_prime_points)
    phys0 = {
        "ra": acted["ra"],
        "sin_dec": acted["sin_dec"],
        "cos_theta_jn": torch.full_like(acted["ra"], 0.3),
        "psi": acted["psi"],
        "phase": acted["phase"],
    }
    base = arg_ab_action._action
    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        phys = base(phys0, modes)
        aa, bb = _arg_ab_of(phys["psi"], phys["phase"])
        fwd = arg_ab_action(arg_ab_prime_points, modes)
        for got, want in ((fwd["arg_alpha"], aa), (fwd["arg_beta"], bb)):
            d = torch.remainder(got - want, 2.0)
            d = torch.minimum(d, 2.0 - d)
            assert d.max() < 1e-6, g


def test_prime_parameter_names():
    prime = _prime_parameter_names(BNS_PARAMETERS, REFERENCE_TIME)
    assert {"sky_u", "sky_v"} <= set(prime)
    assert not any(n.startswith("ra_dec") for n in prime)
    assert "psi_x" in prime and "psi_y" in prime
    assert "delta_phase" in prime
    assert "delta_phase_x" not in prime and "delta_phase_y" not in prime
    assert "phase_x" not in prime and "phase_y" not in prime
    # every physical parameter contributes at least one prime coordinate
    assert len(prime) >= len(BNS_PARAMETERS)


@requires_group_mixture
@pytest.mark.parametrize("phase_reflection", [False, True])
def test_make_et_group_flow_proposal(phase_reflection):
    cls = make_et_group_flow_proposal(
        BNS_PARAMETERS,
        REFERENCE_TIME,
        phase_reflection=phase_reflection,
        polarisation_quarter=False,
    )
    from nessai.proposal import FlowProposal
    from nessai.flowmodel.group_mixture import GroupFlowProposalMixin
    from nessai_gw.proposals import GWReparamMixin

    assert cls._FlowModelClass.group_size == (16 if phase_reflection else 8)
    assert cls.__qualname__ == "TriangularGroupFlowProposal"
    assert cls.__module__ == "nessai_gw.group_mixture"
    assert issubclass(cls, (GWReparamMixin, GroupFlowProposalMixin, FlowProposal))
    mro = cls.__mro__
    assert mro.index(GWReparamMixin) < mro.index(GroupFlowProposalMixin)
    assert mro.index(GroupFlowProposalMixin) < mro.index(FlowProposal)
    assert cls._FlowModelClass is not None
    # class is resolvable by module.qualname (nessai checkpoints via pickle)
    import nessai_gw.group_mixture as gm

    assert getattr(gm, "TriangularGroupFlowProposal") is cls


def test_fundamental_domain_is_sky_sub_square(prime_action, prime_points):
    """With the detector-frame rotation, the canonical image of each orbit is
    in the equal-area sub-square ``sky_u < 1/4``, ``sky_v < 1/2``."""
    n = len(prime_points["t_det"])
    seen = torch.zeros(n, dtype=torch.bool)
    for g in range(8):
        modes = torch.full((n,), g, dtype=torch.long)
        image = prime_action(prime_points, modes)
        canon = prime_action.in_fundamental_domain(image)
        assert torch.all(image["sky_u"][canon] < 0.25 + 1e-9), g
        assert torch.all(image["sky_v"][canon] < 0.5 + 1e-9), g
        seen |= canon
    assert torch.all(seen)


def test_azimuth_offset_rotates_frame_and_moves_seam():
    a0 = ETTriangleGroupAction(reference_time=REFERENCE_TIME)
    off = 0.6
    a1 = ETTriangleGroupAction(
        reference_time=REFERENCE_TIME, azimuth_offset=off
    )
    # e3 (normal) unchanged; e1/e2 rotated by `off` about e3
    np.testing.assert_allclose(a1._basis_np[2], a0._basis_np[2], atol=1e-12)
    c, s = np.cos(off), np.sin(off)
    np.testing.assert_allclose(
        a1._basis_np[0], c * a0._basis_np[0] + s * a0._basis_np[1], atol=1e-12
    )
    # sky_frame_rotation follows, still orthogonal
    np.testing.assert_allclose(
        a1.sky_frame_rotation @ a1.sky_frame_rotation.T, np.eye(3), atol=1e-10
    )


def test_recommended_polarisation_offset_centres_the_seam():
    """A psi blob straddling the pi/2 seam: the recommended offset moves its
    folded circular mean to pi/4, and re-measuring confirms it."""
    rng = np.random.default_rng(1)
    # centred near the pi/2 seam itself -- the worst case for the default
    # (unshifted) fold, exactly what motivates this offset.
    psi = np.mod(rng.normal(0.5 * np.pi, 0.08, 4000), np.pi)
    d0 = recommended_polarisation_offset(psi)
    assert d0["concentration"] > 0.8
    offset = d0["recommended_azimuth_offset"]
    psi_shifted = np.mod(psi - offset, np.pi)
    d1 = recommended_polarisation_offset(psi_shifted)
    assert d1["circ_mean_lambda"] == pytest.approx(np.pi / 4, abs=0.02)
    assert d1["recommended_azimuth_offset"] == pytest.approx(0.0, abs=0.02)


def test_recommended_polarisation_offset_low_concentration_when_spread_out():
    rng = np.random.default_rng(2)
    psi = rng.uniform(0, np.pi, 4000)
    d = recommended_polarisation_offset(psi)
    assert d["concentration"] < 0.2


def test_polarisation_offset_moves_the_seam_not_the_group_action():
    """Every physical point still has exactly one canonical image among the
    32, for any polarisation_offset -- the offset only relabels which image
    that is, it must not break exclusivity/coverage of the fold."""
    rng = np.random.default_rng(3)
    n = 500
    ra = torch.as_tensor(rng.uniform(0, 2 * np.pi, n))
    dec = torch.asin(torch.as_tensor(rng.uniform(-1, 1, n)))
    psi = torch.as_tensor(rng.uniform(0, np.pi, n))
    cos_theta_jn = torch.as_tensor(rng.uniform(-1, 1, n))
    phase = torch.as_tensor(rng.uniform(0, 2 * np.pi, n))
    point = dict(ra=ra, sin_dec=torch.sin(dec), psi=psi,
                cos_theta_jn=cos_theta_jn, phase=phase)

    for offset in (0.0, 0.4, -0.9, np.pi / 2, 2.3):
        action = ETTriangleGroupAction(
            reference_time=REFERENCE_TIME, polarisation_quarter=True,
            polarisation_offset=offset,
        )
        seen = torch.zeros(n, dtype=torch.bool)
        for g in range(action.group_size):
            modes = torch.full((n,), g, dtype=torch.long)
            image = action(point, modes)
            canon = action.in_fundamental_domain(image)
            # exactly one image per point should be canonical
            assert not torch.any(canon & seen), offset
            seen |= canon
        assert torch.all(seen), offset


def test_polarisation_offset_default_matches_unshifted_behaviour():
    action0 = ETTriangleGroupAction(
        reference_time=REFERENCE_TIME, polarisation_quarter=True,
    )
    action1 = ETTriangleGroupAction(
        reference_time=REFERENCE_TIME, polarisation_quarter=True,
        polarisation_offset=0.0,
    )
    assert action0.polarisation_offset == action1.polarisation_offset == 0.0


@requires_group_mixture
def test_make_et_group_flow_proposal_missing_parameter():
    with pytest.raises(RuntimeError, match="missing"):
        make_et_group_flow_proposal(["ra", "dec", "psi"], REFERENCE_TIME)


# 2-D equal-area sky path (EqualAreaSky + SkyOctantProbit)
# ---------------------------------------------------------------------------
from nessai_gw.group_mixture import (  # noqa: E402
    SkyOctantProbit,
)
from nessai_gw.reparameterisations.sky import EqualAreaSky  # noqa: E402

PRIME_NAMES_2D = [
    "sky_u",
    "sky_v",
    "psi_x",
    "psi_y",
    "delta_phase",
    "theta_jn_prime",
    "t_det",
]


def _et_action(phase_reflection=False):
    return ETTriangleGroupAction(
        reference_time=REFERENCE_TIME, phase_reflection=phase_reflection
    )


def _sky_rotation():
    return _et_action().sky_frame_rotation


def test_equal_area_sky_round_trip_and_uniform_prior():
    from nessai.livepoint import empty_structured_array

    rep = EqualAreaSky(
        parameters=["ra", "dec"],
        prior_bounds={"ra": [0.0, 2 * np.pi], "dec": [-np.pi / 2, np.pi / 2]},
        rotation=_sky_rotation(),
    )
    assert rep.prime_parameters == ["sky_u", "sky_v"]

    rng = np.random.default_rng(0)
    n = 20000
    x = empty_structured_array(n, names=["ra", "dec"])
    x["ra"] = rng.uniform(0, 2 * np.pi, n)
    x["dec"] = np.arcsin(rng.uniform(-1, 1, n))
    xp = empty_structured_array(n, names=["sky_u", "sky_v"])
    x, xp, lj = rep.reparameterise(x, xp, np.zeros(n))

    # uniform-on-sphere prior -> (u, v) uniform on the unit square, independent
    for c in ("sky_u", "sky_v"):
        assert xp[c].min() >= 0 and xp[c].max() <= 1
        assert abs(xp[c].mean() - 0.5) < 0.02
        assert abs(xp[c].std() - np.sqrt(1 / 12)) < 0.01
    assert abs(np.corrcoef(xp["sky_u"], xp["sky_v"])[0, 1]) < 0.03

    x2 = empty_structured_array(n, names=["ra", "dec"])
    x2, xp, lj2 = rep.inverse_reparameterise(x2, xp.copy(), np.zeros(n))
    dra = np.abs(x2["ra"] - x["ra"])
    dra = np.minimum(dra, 2 * np.pi - dra)
    assert dra.max() < 1e-9
    assert np.abs(x2["dec"] - x["dec"]).max() < 1e-9
    assert np.allclose(lj, -lj2, atol=1e-9)


def _folded_sub_square(n, seed=3):
    """canon tensor with sky_u in [0, 1/4), sky_v in [0, 1/2) (fundamental)."""
    rng = np.random.default_rng(seed)
    cols = {k: torch.as_tensor(rng.normal(size=n)) for k in PRIME_NAMES_2D}
    cols["sky_u"] = torch.as_tensor(rng.uniform(0, 0.25, n))
    cols["sky_v"] = torch.as_tensor(rng.uniform(0, 0.5, n))
    return torch.stack([cols[k] for k in PRIME_NAMES_2D], dim=-1)


def test_sky_octant_probit_round_trip_and_jacobian():
    t = SkyOctantProbit(PRIME_NAMES_2D)
    canon = _folded_sub_square(256)
    base, ljf = t.forward(canon)
    back, lji = t.inverse(base)
    assert torch.allclose(back, canon, atol=1e-6)
    assert torch.allclose(ljf, -lji, atol=1e-6)
    for i, name in enumerate(PRIME_NAMES_2D):
        if name not in ("sky_u", "sky_v"):
            assert torch.allclose(base[:, i], canon[:, i])
    # numeric Jacobian of the 2x2 sky block
    iu, iv = PRIME_NAMES_2D.index("sky_u"), PRIME_NAMES_2D.index("sky_v")
    eps = 1e-6
    jac = torch.zeros(canon.shape[0], 2, 2, dtype=torch.float64)
    for j, col in enumerate((iu, iv)):
        for s in (+1, -1):
            pert = canon.clone()
            pert[:, col] += s * eps
            fp, _ = t.forward(pert)
            jac[:, :, j] += s * fp[:, [iu, iv]] / (2 * eps)
    logdet = torch.log(torch.linalg.det(jac).abs())
    assert torch.allclose(ljf, logdet, atol=1e-4)


def test_sky_octant_probit_gaussianises_folded_prior():
    rng = np.random.default_rng(0)
    n = 200_000
    canon = torch.zeros(n, len(PRIME_NAMES_2D), dtype=torch.float64)
    canon[:, 0] = torch.as_tensor(rng.uniform(0, 0.25, n))  # sky_u
    canon[:, 1] = torch.as_tensor(rng.uniform(0, 0.5, n))   # sky_v
    base, _ = SkyOctantProbit(PRIME_NAMES_2D).forward(canon)
    a, b = base[:, 0].numpy(), base[:, 1].numpy()
    assert abs(a.mean()) < 0.02 and abs(b.mean()) < 0.02
    assert abs(a.std() - 1.0) < 0.02 and abs(b.std() - 1.0) < 0.02
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.02


@requires_group_mixture
def test_make_et_group_flow_proposal_sky_2d():
    cls = make_et_group_flow_proposal(BNS_PARAMETERS, REFERENCE_TIME)
    ct = getattr(cls._FlowModelClass, "canonical_transform", None)
    assert isinstance(ct, SkyOctantProbit)
    names = list(cls._FlowModelClass.param_names)
    assert "sky_u" in names and "sky_v" in names
    assert not any(n.startswith("ra_dec") for n in names)


# ---------------------------------------------------------------------------
# single psi coordinate (SingleAngleReparameterisation + psi_single wiring)
# ---------------------------------------------------------------------------
from nessai_gw.reparameterisations.phase import (  # noqa: E402
    SingleAngleReparameterisation,
)

PRIME_NAMES_PSI1 = [
    "sky_u",
    "sky_v",
    "psi_prime",
    "delta_phase",
    "theta_jn_prime",
    "t_det",
]


def test_single_angle_reparameterisation_round_trip():
    from nessai.livepoint import empty_structured_array

    rep = SingleAngleReparameterisation(
        parameters=["psi"], prior_bounds={"psi": [0.0, np.pi]}, scale=2.0
    )
    assert rep.prime_parameters == ["psi_prime"]
    rng = np.random.default_rng(0)
    n = 10000
    x = empty_structured_array(n, names=["psi"])
    x["psi"] = rng.uniform(0, np.pi, n)
    xp = empty_structured_array(n, names=["psi_prime"])
    x, xp, lj = rep.reparameterise(x, xp, np.zeros(n))
    assert xp["psi_prime"].min() >= -1 and xp["psi_prime"].max() < 1
    assert abs(xp["psi_prime"].mean()) < 0.03  # ~uniform
    assert np.allclose(lj, np.log(2.0 / np.pi))
    x2 = empty_structured_array(n, names=["psi"])
    x2, xp, lj2 = rep.inverse_reparameterise(x2, xp.copy(), np.zeros(n))
    dpsi = np.abs(x2["psi"] - x["psi"])
    dpsi = np.minimum(dpsi, np.pi - dpsi)
    assert dpsi.max() < 1e-9
    assert np.allclose(lj, -lj2)


def test_prime_space_action_single_psi_matches_pair(prime_points):
    base = _et_action(phase_reflection=True)
    a_pair = PrimeSpaceTriangularGroupAction(base, PRIME_NAMES)
    a_single = PrimeSpaceTriangularGroupAction(base, PRIME_NAMES_PSI1)
    assert a_single._psi_single and not a_pair._psi_single

    # recover physical psi from the pair, build the single-coord input
    acted, _ = a_pair._decode(prime_points)
    psi = acted["psi"]
    pts1 = {k: prime_points[k] for k in PRIME_NAMES_PSI1 if k in prime_points}
    pts1["psi_prime"] = (
        torch.remainder(psi * 2.0, 2 * np.pi) / np.pi - 1.0
    )
    for g in range(16):
        modes = torch.full((psi.shape[0],), g)
        m_pair = a_pair(prime_points, modes)
        m_single = a_single(pts1, modes)
        dp, _ = a_pair._decode(m_pair)
        ds, _ = a_single._decode(m_single)
        dpsi = torch.remainder(dp["psi"] - ds["psi"], np.pi)
        dpsi = torch.minimum(dpsi, np.pi - dpsi)
        assert dpsi.abs().max() < 1e-6, g
        assert torch.allclose(m_pair["delta_phase"], m_single["delta_phase"],
                              atol=1e-6), g


@requires_group_mixture
def test_make_et_group_flow_proposal_psi_single():
    cls = make_et_group_flow_proposal(
        BNS_PARAMETERS, REFERENCE_TIME, psi_single=True
    )
    names = list(cls._FlowModelClass.param_names)
    assert "psi_prime" in names
    assert "psi_x" not in names and "psi_y" not in names
    base = make_et_group_flow_proposal(
        BNS_PARAMETERS, REFERENCE_TIME, psi_single=False
    )
    assert "psi_x" in base._FlowModelClass.param_names
    assert len(names) == len(base._FlowModelClass.param_names) - 1
    # on by default
    dflt = list(
        make_et_group_flow_proposal(
            BNS_PARAMETERS, REFERENCE_TIME
        )._FlowModelClass.param_names
    )
    assert "psi_prime" in dflt


# ---------------------------------------------------------------------------
# 32-element group: the {psi+pi/2, phase-pi/2} polarisation/phase quarter turn
# ---------------------------------------------------------------------------
def test_polarisation_quarter_group_size_and_decode():
    a = _et_action()
    assert a.group_size == 8
    a16 = _et_action(phase_reflection=True)
    assert a16.group_size == 16
    aq = ETTriangleGroupAction(
        reference_time=REFERENCE_TIME, polarisation_quarter=True
    )
    assert aq.group_size == 32 and aq.phase_reflection  # implies phase_reflection
    modes = torch.arange(32)
    k, refl, step = aq._decode(modes)
    assert torch.equal(step, torch.div(modes, 8, rounding_mode="floor"))
    # every element composed with its inverse is the identity, inverse is a perm
    inv = aq.invert_modes(modes)
    assert torch.equal(aq.invert_modes(inv), modes)
    assert sorted(inv.tolist()) == list(range(32))


def _pq_prime_action():
    base = ETTriangleGroupAction(
        reference_time=REFERENCE_TIME, polarisation_quarter=True
    )
    return PrimeSpaceTriangularGroupAction(base, PRIME_NAMES)


def test_polarisation_quarter_prime_action_round_trip(prime_points):
    a = _pq_prime_action()
    for g in range(32):
        modes = torch.full((prime_points["t_det"].shape[0],), g)
        fwd = a(prime_points, modes, inverse=False)
        back = a(fwd, modes, inverse=True)
        for c in PRIME_NAMES:
            assert torch.allclose(
                torch.as_tensor(back[c]), prime_points[c], atol=1e-6
            ), (g, c)


def test_polarisation_quarter_fundamental_domain_partitions_orbit(prime_points):
    a = _pq_prime_action()
    n = prime_points["t_det"].shape[0]
    counts = torch.zeros(n)
    for g in range(32):
        modes = torch.full((n,), g)
        img = a(prime_points, modes, inverse=True)
        counts += a.in_fundamental_domain(img).float()
    assert torch.all(counts == 1)


def test_polarisation_quarter_preserves_physical_symmetry(prime_points):
    """step==2 must reproduce the phase -> phase + pi flip (delta_phase + pi)."""
    a = _pq_prime_action()
    n = prime_points["t_det"].shape[0]
    m0 = a(prime_points, torch.zeros(n, dtype=torch.long))
    m2 = a(prime_points, torch.full((n,), 16))  # step = 16 // 8 = 2
    d = torch.remainder(
        (m2["delta_phase"] - m0["delta_phase"]) - 1.0, 2.0
    )  # delta_phase_prime is in [-1, 1); +pi -> +1 unit
    d = torch.minimum(d, 2.0 - d)
    assert d.abs().max() < 1e-6
    # psi unchanged by step 2 (psi -> psi + pi == psi)
    assert torch.allclose(m2["theta_jn_prime"], m0["theta_jn_prime"], atol=1e-6)


@requires_group_mixture
def test_make_et_group_flow_proposal_polarisation_quarter():
    cls = make_et_group_flow_proposal(
        BNS_PARAMETERS, REFERENCE_TIME, polarisation_quarter=True
    )
    fm = cls._FlowModelClass
    assert fm.group_size == 32
    # on by default
    dflt = make_et_group_flow_proposal(BNS_PARAMETERS, REFERENCE_TIME)
    assert dflt._FlowModelClass.group_size == 32
    off = make_et_group_flow_proposal(
        BNS_PARAMETERS, REFERENCE_TIME, polarisation_quarter=False,
        phase_reflection=True,
    )
    assert off._FlowModelClass.group_size == 16


@requires_group_mixture
def test_make_et_group_flow_proposal_clustered():
    """Default is a single flow; n_clusters_max > 1 needs a factory."""
    from nessai.flowmodel.group_mixture import ClusteredGroupMixtureFlowModel

    dflt = make_et_group_flow_proposal(BNS_PARAMETERS, REFERENCE_TIME)
    assert not issubclass(
        dflt._FlowModelClass, ClusteredGroupMixtureFlowModel
    )

    with pytest.raises(RuntimeError, match="flow_model_factory"):
        make_et_group_flow_proposal(
            BNS_PARAMETERS, REFERENCE_TIME, n_clusters_max=3)


@requires_group_mixture
def test_reset_model_weights_realigns_prime_parameter_order(tmp_path):
    """Regression test for the ``--reset-flow`` prime-dimension mixup.

    ``TriangularGroupFlowProposal._FlowModelClass.param_names`` starts as
    ``_prime_parameter_names``'s throwaway-probe *prediction* of the real
    proposal's prime-parameter order (the probe uses a plain
    ``GWFlowProposal``, not ``TriangularGroupFlowProposal``, and so cannot
    see this proposal's own ``add_default_reparameterisations`` overrides,
    e.g. ``EqualAreaSky``/``RotatedAnglePair``/``SingleAngleReparameterisation``).
    ``initialise()`` corrects this once, binding the model (and the shared
    prime-space ``action``) to the real ``self.prime_parameters`` order.

    ``FlowModel.reset_model()`` (triggered on every ``--reset-flow`` round)
    rebuilds the model via ``get_model()``, which falls back to the
    *uncorrected* class-attribute order -- unless
    ``reset_model_weights`` re-applies the same correction. This builds a
    real, fully-initialised proposal, deliberately corrupts the predicted
    class-attribute order (simulating a probe/proposal mismatch), resets
    the flow, and asserts the model and action stay correctly bound to the
    live ``prime_parameters`` order rather than reverting to the corrupted
    one.
    """
    from nessai.model import Model

    bounds = {
        name: np.asarray(
            {
                "chirp_mass": (1.0, 2.0),
                "mass_ratio": (0.125, 1.0),
                "chi_1": (-0.99, 0.99),
                "chi_2": (-0.99, 0.99),
                "luminosity_distance": (10.0, 5000.0),
                "theta_jn": (0.0, np.pi),
                "psi": (0.0, np.pi),
                "phase": (0.0, 2 * np.pi),
                "ra": (0.0, 2 * np.pi),
                "dec": (-np.pi / 2, np.pi / 2),
                "geocent_time": (
                    REFERENCE_TIME - 0.1,
                    REFERENCE_TIME + 0.1,
                ),
            }[name],
            dtype=float,
        )
        for name in BNS_PARAMETERS
        if name not in ("lambda_1", "lambda_2")
    }
    names = list(bounds)

    class _StubModel(Model):
        def __init__(self):
            self.names = names
            self.bounds = bounds

        def log_prior(self, x):
            return np.zeros(len(np.atleast_1d(x)))

        def log_likelihood(self, x):
            return np.zeros(len(np.atleast_1d(x)))

    cls = make_et_group_flow_proposal(
        names, REFERENCE_TIME, n_clusters_max=1,
    )
    from nessai_gw.group_mixture import triangular_group_reparameterisations

    proposal = cls(
        _StubModel(),
        output=str(tmp_path),
        poolsize=100,
        reparameterisations=triangular_group_reparameterisations(
            names, REFERENCE_TIME
        ),
        flow_config={"n_blocks": 1, "n_neurons": 4, "n_layers": 1},
    )
    proposal.initialise()

    model = proposal.flow.model
    prime = list(proposal.prime_parameters)
    assert model.param_names == prime

    # Simulate a probe/proposal order mismatch: corrupt the *predicted*
    # class-attribute order that get_model() falls back to on a reset.
    flow_model_cls = type(model)
    corrupted = list(reversed(prime))
    flow_model_cls.param_names = corrupted
    assert model.param_names == prime  # instance override unaffected yet

    proposal.reset_model_weights(weights=True, permutations=True)

    new_model = proposal.flow.model
    assert new_model is not model  # a fresh instance was built
    assert new_model.param_names == prime
    assert new_model.param_names != corrupted


@requires_group_mixture
def test_et_proposal_with_chirp_distance_and_effective_spin(tmp_path):
    """The triangular proposal wired with both Roulet et al. coordinates:
    the flow sees ``chirp_distance`` and ``chi_eff_prime`` /
    ``chi_diff_prime``, the prime-space action binds to them (passing them
    through) and the rescaling round-trips."""
    from nessai.livepoint import numpy_array_to_live_points
    from nessai.model import Model

    from nessai_gw.group_mixture import triangular_group_reparameterisations

    bounds = {
        "chirp_mass": (1.19, 1.21),
        "mass_ratio": (0.5, 1.0),
        "chi_1": (-0.05, 0.05),
        "chi_2": (-0.05, 0.05),
        "luminosity_distance": (10.0, 500.0),
        "theta_jn": (0.0, np.pi),
        "psi": (0.0, np.pi),
        "phase": (0.0, 2 * np.pi),
        "ra": (0.0, 2 * np.pi),
        "dec": (-np.pi / 2, np.pi / 2),
        "geocent_time": (REFERENCE_TIME - 0.1, REFERENCE_TIME + 0.1),
    }
    names = list(bounds)
    fiducial = {"ra": 3.4462, "dec": -0.4081, "psi": 1.57, "theta_jn": 0.3491}

    class _StubModel(Model):
        def __init__(self):
            self.names = names
            self.bounds = {k: np.asarray(v) for k, v in bounds.items()}

        def log_prior(self, x):
            return np.log(self.in_bounds(x), dtype=float)

        def log_likelihood(self, x):
            return np.zeros(len(np.atleast_1d(x)))

    kwargs = {"chirp_distance": True, "effective_spin": True}
    cls = make_et_group_flow_proposal(
        names, REFERENCE_TIME, n_clusters_max=1, **kwargs
    )
    proposal = cls(
        _StubModel(),
        output=str(tmp_path),
        poolsize=100,
        reparameterisations=triangular_group_reparameterisations(
            names, REFERENCE_TIME, chirp_distance_fiducial=fiducial, **kwargs
        ),
        flow_config={"n_blocks": 1, "n_neurons": 4, "n_layers": 1},
    )
    proposal.initialise()
    prime = list(proposal.prime_parameters)
    assert {"chirp_distance", "chi_eff_prime", "chi_diff_prime"} <= set(prime)
    assert not {
        "luminosity_distance_prime", "chi_1_prime", "chi_2_prime"
    } & set(prime)
    assert proposal.flow.model.param_names == prime

    rng = np.random.default_rng(3)
    n = 300
    theta = np.column_stack([rng.uniform(*bounds[k], n) for k in names])
    for k in ("chi_1", "chi_2"):
        theta[:, names.index(k)] = (
            0.05 * rng.uniform(0, 1, n) * rng.uniform(-1, 1, n)
        )
    live = numpy_array_to_live_points(theta, names)
    x_prime, log_j = proposal.rescale(live)
    back, log_j_inv = proposal.inverse_rescale(x_prime)
    for k in ("luminosity_distance", "chi_1", "chi_2", "mass_ratio"):
        np.testing.assert_allclose(back[k][:n], live[k], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(log_j[:n], -log_j_inv[:n], atol=1e-7)


@requires_group_mixture
def _reference_epoch_proposal(tmp_path, epoch_kwargs=None):
    """A proposal with ``reference_epoch`` at the merger, and live points
    whose amplitude is sharpest 5 h before it."""
    from nessai.livepoint import numpy_array_to_live_points
    from nessai.model import Model

    from nessai_gw._effective_distance import response_R
    from nessai_gw._geometry import geocenter_time_delay, gmst_hours_before
    from nessai_gw.group_mixture import (
        ET_EMR_DETECTOR_TENSORS,
        ET_EMR_VERTEX,
        triangular_group_reparameterisations,
    )

    bounds = {
        "chirp_mass": (1.19, 1.21),
        "mass_ratio": (0.5, 1.0),
        "luminosity_distance": (1.0, 1000.0),
        "theta_jn": (0.0, np.pi),
        "psi": (0.0, np.pi),
        "phase": (0.0, 2 * np.pi),
        "ra": (0.0, 2 * np.pi),
        "dec": (-np.pi / 2, np.pi / 2),
        "geocent_time": (REFERENCE_TIME - 0.1, REFERENCE_TIME + 0.1),
    }
    names = list(bounds)

    class _StubModel(Model):
        def __init__(self):
            self.names = names
            self.bounds = {k: np.asarray(v) for k, v in bounds.items()}

        def log_prior(self, x):
            return np.log(self.in_bounds(x), dtype=float)

        def log_likelihood(self, x):
            return np.zeros(len(np.atleast_1d(x)))

    kwargs = {"chirp_distance": True, "chirp_distance_k0": 0}
    cls = make_et_group_flow_proposal(
        names, REFERENCE_TIME, n_clusters_max=1,
        reference_epoch={"max_hours": 8.0, **(epoch_kwargs or {})}, **kwargs
    )
    proposal = cls(
        _StubModel(),
        output=str(tmp_path),
        poolsize=100,
        reparameterisations=triangular_group_reparameterisations(
            names, REFERENCE_TIME, **kwargs
        ),
        flow_config={"n_blocks": 1, "n_neurons": 4, "n_layers": 1},
    )
    proposal.initialise()
    epoch = proposal.reference_epoch
    assert epoch.hours == float((epoch_kwargs or {}).get("hours", 0.0))
    action = proposal.flow.model.prime_space_action
    merger_gmst = action.sky_frame_merger_gmst

    # live points whose amplitude at 5 h before the merger is fixed
    rng = np.random.default_rng(5)
    n = 2000
    theta = np.column_stack([rng.uniform(*bounds[k], n) for k in names])
    live = numpy_array_to_live_points(theta, names)
    live["dec"] = np.arcsin(rng.uniform(-1, 1, n))
    live["theta_jn"] = np.arccos(rng.uniform(-1, 1, n))
    target = gmst_hours_before(merger_gmst, 5.0)
    r = np.abs(response_R(ET_EMR_DETECTOR_TENSORS, live["ra"], live["dec"],
                          live["psi"], live["theta_jn"], target)[:, 0])
    live["luminosity_distance"] = (
        50.0 * live["chirp_mass"] ** (5 / 6) * r
        * np.exp(0.05 * rng.standard_normal(n))
    )
    return proposal, live, bounds, names, _StubModel


def test_reference_epoch_moves_every_frame(tmp_path):
    """With ``reference_epoch``, the epoch moves to where the training
    points' amplitude is sharpest; the sky frame, the group's frame, the
    chirp distance and the detector-centre time all follow it, the rescaling
    still round-trips, and the group's images keep the luminosity distance
    and the detector-centre time (the coordinates stay invariant) in the new
    frame."""
    from nessai_gw._geometry import geocenter_time_delay
    from nessai_gw.group_mixture import ET_EMR_VERTEX

    proposal, live, bounds, names, _StubModel = _reference_epoch_proposal(
        tmp_path
    )
    epoch = proposal.reference_epoch
    action = proposal.flow.model.prime_space_action
    merger_gmst = action.sky_frame_merger_gmst
    n = len(live)
    proposal.check_state(live)
    assert abs(epoch.hours - 5.0) < 0.1
    reps = proposal._reparameterisation
    cd = next(v for v in reps.values() if hasattr(v, "log_spread"))
    sky = next(v for v in reps.values() if hasattr(v, "set_rotation"))
    t_rep = next(v for v in reps.values()
                 if hasattr(v, "set_gmst") and not hasattr(v, "log_spread"))
    assert action._action.gmst == pytest.approx(epoch.gmst)
    assert cd.gmst == pytest.approx(epoch.gmst)
    assert t_rep._gmst == pytest.approx(epoch.gmst)
    np.testing.assert_allclose(sky._R, action.sky_frame_rotation)
    # a second call on the same points keeps the epoch
    hours = epoch.hours
    proposal.check_state(live)
    assert epoch.hours == hours

    x_prime, log_j = proposal.rescale(live)
    back, log_j_inv = proposal.inverse_rescale(x_prime)
    for k in ("luminosity_distance", "ra", "dec", "geocent_time"):
        np.testing.assert_allclose(back[k][:n], live[k], rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(log_j[:n], -log_j_inv[:n], atol=1e-7)

    prime = list(proposal.prime_parameters)
    tensors = {k: torch.as_tensor(np.array(x_prime[k][:n], dtype=float))
               for k in prime}
    t_det = live["geocent_time"] + geocenter_time_delay(
        ET_EMR_VERTEX, epoch.gmst, live["ra"], live["dec"])
    for g in (1, 2, 5, 6):
        mapped = action(tensors, torch.full((n,), g, dtype=torch.long))
        image = x_prime[:n].copy()
        for k in prime:
            image[k] = mapped[k].numpy()
        phys, _ = proposal.inverse_rescale(image)
        # |R_k0| is invariant to ~1e-3 on the real tensors (more near
        # its zeros)
        rel = np.abs(phys["luminosity_distance"] / live["luminosity_distance"]
                     - 1.0)
        assert np.median(rel) < 1e-3
        assert np.mean(rel < 2e-2) > 0.99
        t_img = phys["geocent_time"] + geocenter_time_delay(
            ET_EMR_VERTEX, epoch.gmst, phys["ra"], phys["dec"])
        np.testing.assert_allclose(t_img, t_det, atol=1e-9)
        # the image's sky is a different direction (not the identity)
        assert np.mean(np.abs(phys["ra"] - live["ra"]) > 1e-3) > 0.5

    # a resumed run: the action is rebuilt at the merger (a new process) and
    # the pickled proposal puts it back at its epoch
    import pickle

    resumed = pickle.loads(pickle.dumps(proposal))
    action.set_gmst(merger_gmst)
    resumed.resume(_StubModel(), dict(proposal.flow_config))
    assert resumed.reference_epoch.hours == epoch.hours
    assert action._action.gmst == pytest.approx(epoch.gmst)
    x_prime_2, _ = resumed.rescale(live)
    for k in prime:
        np.testing.assert_allclose(x_prime_2[k][:n], x_prime[k][:n],
                                   atol=1e-12)


# ---------------------------------------------------------------------------
# polarisation-ellipse inclination coordinate
# ---------------------------------------------------------------------------
ELLIPSE_FIDUCIAL = dict(ra=3.4462, dec=-0.4081, psi=1.57, theta_jn=0.3491)


@pytest.fixture(scope="module")
def ellipse():
    from nessai_gw._ellipse import PolarisationEllipse
    from nessai_gw.group_mixture import ET_EMR_PLANE_NORMAL

    return PolarisationEllipse(
        ET_EMR_PLANE_NORMAL, REFERENCE_TIME, ELLIPSE_FIDUCIAL
    )


def test_reparameterisations_use_the_ellipse_for_theta_jn(ellipse):
    reps = triangular_group_reparameterisations(
        BNS_PARAMETERS, REFERENCE_TIME, polarisation_ellipse=ellipse
    )
    assert reps["theta_jn"]["reparameterisation"] == "polarisation-ellipse"
    assert reps["theta_jn"]["ellipse"] is ellipse
    assert reps["theta_jn"]["adaptive_width"] is False
    reps_w = triangular_group_reparameterisations(
        BNS_PARAMETERS, REFERENCE_TIME, polarisation_ellipse=ellipse,
        polarisation_ellipse_adaptive_width=True,
    )
    assert reps_w["theta_jn"]["adaptive_width"] is True
    # theta_jn supplies what polarisation-phase consumes on the inverse, and
    # consumes ra/dec itself, so it must sit between phase and the sky.
    order = list(reps)
    assert order.index("phase") < order.index("theta_jn")
    assert order.index("theta_jn") < order.index("geocent_time")


def test_reparameterisations_default_to_angle_sine():
    reps = triangular_group_reparameterisations(BNS_PARAMETERS, REFERENCE_TIME)
    assert reps["theta_jn"]["reparameterisation"] == "angle-sine"


@pytest.mark.parametrize("coordinate", ["angle", "cos"])
def test_prime_action_recovers_sign_cos_theta_jn(ellipse, coordinate):
    """The fold needs sign(cos theta_jn); with a residual coordinate it can no
    longer read it off the sign of the prime, so the ellipse must supply it."""
    action = PrimeSpaceTriangularGroupAction(
        ETTriangleGroupAction(reference_time=REFERENCE_TIME),
        PRIME_NAMES,
        ellipse=ellipse,
        ellipse_coordinate=coordinate,
    )
    rng = np.random.default_rng(11)
    n = 3000
    ra = rng.uniform(0, 2 * np.pi, n)
    dec = np.arcsin(rng.uniform(-1, 1, n))
    theta_jn = np.arccos(rng.uniform(-1, 1, n))
    centre = ellipse.cos_iota(ra, dec)
    if coordinate == "cos":
        prime = np.cos(theta_jn) - centre
    else:
        prime = (theta_jn - np.arccos(np.clip(centre, -1, 1))) * 2.0 / np.pi
    cos_dec = np.cos(dec)
    # the flow's sky coordinates are detector-frame (EqualAreaSky), so feed
    # v_det = R v_eq -- _decode rotates back with R^T.
    v_eq = np.stack(
        [cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)], axis=-1
    )
    v_det = v_eq @ np.asarray(action._action.sky_frame_rotation).T
    points = {
        "sky_u": torch.as_tensor(
            np.mod(np.arctan2(v_det[:, 1], v_det[:, 0]), 2 * np.pi) / (2 * np.pi)),
        "sky_v": torch.as_tensor(0.5 * (1.0 - v_det[:, 2])),
        "psi_x": torch.as_tensor(np.cos(2.0 * rng.uniform(0, np.pi, n))),
        "psi_y": torch.as_tensor(np.sin(2.0 * rng.uniform(0, np.pi, n))),
        "delta_phase": torch.as_tensor(rng.uniform(-1.0, 1.0, n)),
        "theta_jn_prime": torch.as_tensor(prime),
        "t_det": torch.as_tensor(rng.uniform(-20, 20, n)),
    }
    _, aux = action._decode(points)
    assert np.array_equal(
        aux["sign_ct"].numpy(), np.sign(np.cos(theta_jn))
    )
    # the diagonal split's coordinates: cos theta_jn itself, and the sky's
    # component along the plane normal
    c, z = action.split_coordinates(points)
    np.testing.assert_allclose(c.numpy(), np.cos(theta_jn), atol=1e-9)
    np.testing.assert_allclose(z.numpy(), v_det[:, 2], atol=1e-12)


@pytest.mark.parametrize("coordinate", ["angle", "cos"])
def test_prime_action_sign_cos_theta_jn_with_adaptive_width(coordinate):
    """Sign recovery must survive the heteroskedastic residual: _decode has to
    undo the same s(|cos iota*|) the reparameterisation divided by."""
    from nessai_gw._ellipse import PolarisationEllipse
    from nessai_gw.group_mixture import ET_EMR_PLANE_NORMAL

    e = PolarisationEllipse(
        ET_EMR_PLANE_NORMAL, REFERENCE_TIME, ELLIPSE_FIDUCIAL
    )
    e.set_width([0.0, 0.2, 0.6, 1.0], [0.06, 0.09, 0.3, 0.55])
    action = PrimeSpaceTriangularGroupAction(
        ETTriangleGroupAction(reference_time=REFERENCE_TIME),
        PRIME_NAMES, ellipse=e, ellipse_coordinate=coordinate,
    )
    rng = np.random.default_rng(11)
    n = 3000
    ra = rng.uniform(0, 2 * np.pi, n)
    dec = np.arcsin(rng.uniform(-1, 1, n))
    theta_jn = np.arccos(rng.uniform(-1, 1, n))
    centre = e.cos_iota(ra, dec)
    s = e.residual_width(np.abs(np.clip(centre, -1, 1)))
    if coordinate == "cos":
        prime = (np.cos(theta_jn) - centre) / s
    else:
        prime = (theta_jn - np.arccos(np.clip(centre, -1, 1))) * (2.0 / np.pi) / s
    cos_dec = np.cos(dec)
    v_eq = np.stack(
        [cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)], axis=-1
    )
    v_det = v_eq @ np.asarray(action._action.sky_frame_rotation).T
    points = {
        "sky_u": torch.as_tensor(
            np.mod(np.arctan2(v_det[:, 1], v_det[:, 0]), 2 * np.pi) / (2 * np.pi)),
        "sky_v": torch.as_tensor(0.5 * (1.0 - v_det[:, 2])),
        "psi_x": torch.as_tensor(np.cos(2.0 * rng.uniform(0, np.pi, n))),
        "psi_y": torch.as_tensor(np.sin(2.0 * rng.uniform(0, np.pi, n))),
        "delta_phase": torch.as_tensor(rng.uniform(-1.0, 1.0, n)),
        "theta_jn_prime": torch.as_tensor(prime),
        "t_det": torch.as_tensor(rng.uniform(-20, 20, n)),
    }
    _, aux = action._decode(points)
    assert np.array_equal(
        aux["sign_ct"].numpy(), np.sign(np.cos(theta_jn))
    )


@pytest.mark.parametrize("g", range(ETTriangleGroupAction.group_size))
def test_prime_action_with_ellipse_width_round_trips(prime_points, g):
    """The group action round-trips with a non-trivial residual width set."""
    from nessai_gw._ellipse import PolarisationEllipse
    from nessai_gw.group_mixture import ET_EMR_PLANE_NORMAL

    e = PolarisationEllipse(
        ET_EMR_PLANE_NORMAL, REFERENCE_TIME, ELLIPSE_FIDUCIAL
    )
    e.set_width([0.0, 0.2, 0.6, 1.0], [0.1, 0.14, 0.35, 0.6])
    action = PrimeSpaceTriangularGroupAction(
        ETTriangleGroupAction(reference_time=REFERENCE_TIME),
        PRIME_NAMES, ellipse=e,
    )
    modes = torch.full(
        (prime_points["t_det"].shape[0],), g, dtype=torch.long
    )
    moved = action(prime_points, modes)
    back = action(moved, modes, inverse=True)
    for name in PRIME_NAMES:
        assert torch.allclose(back[name], prime_points[name], atol=1e-8), name


@pytest.mark.parametrize("g", range(ETTriangleGroupAction.group_size))
def test_prime_action_with_ellipse_round_trips(ellipse, prime_points, g):
    action = PrimeSpaceTriangularGroupAction(
        ETTriangleGroupAction(reference_time=REFERENCE_TIME),
        PRIME_NAMES,
        ellipse=ellipse,
    )
    modes = torch.full((prime_points["t_det"].shape[0],), g, dtype=torch.long)
    moved = action(prime_points, modes)
    back = action(moved, modes, inverse=True)
    for name in PRIME_NAMES:
        assert torch.allclose(
            back[name], prime_points[name], atol=1e-8
        ), name


# ---------------------------------------------------------------------------
# Precessing spins: phi_jl -> phi_jl + pi under the plane reflection
# ---------------------------------------------------------------------------

PRECESSING_PARAMETERS = [
    name for name in BNS_PARAMETERS if name not in ("chi_1", "chi_2")
] + ["a_1", "tilt_1", "a_2", "tilt_2", "phi_12", "phi_jl"]


@pytest.mark.parametrize(
    "option, coordinates",
    [(True, "cogwheel"), ("cogwheel", "cogwheel"), ("cartesian", "cartesian")],
)
def test_triangular_group_reparameterisations_precessing_spin(option, coordinates):
    reps = triangular_group_reparameterisations(
        PRECESSING_PARAMETERS, REFERENCE_TIME, precessing_spin=option
    )
    assert reps["a_1"] == {
        "reparameterisation": "precessing-spin",
        "parameters": ["a_1", "tilt_1", "a_2", "tilt_2", "phi_12", "phi_jl"],
        "coordinates": coordinates,
    }
    for name in ("tilt_1", "a_2", "tilt_2", "phi_12", "phi_jl"):
        assert name not in reps
    # ahead of everything (it reads mass_ratio on its inverse)
    assert list(reps)[0] == "a_1"
    # off by default, and without all six parameters
    assert "a_1" not in triangular_group_reparameterisations(
        PRECESSING_PARAMETERS, REFERENCE_TIME
    )
    assert "a_1" not in triangular_group_reparameterisations(
        [n for n in PRECESSING_PARAMETERS if n != "phi_12"], REFERENCE_TIME,
        precessing_spin=True,
    )
    with pytest.raises(ValueError, match="mass_ratio"):
        triangular_group_reparameterisations(
            [n for n in PRECESSING_PARAMETERS if n != "mass_ratio"],
            REFERENCE_TIME, precessing_spin=option,
        )


def test_chirp_distance_response_and_spin_chart_specs():
    """The specs carry ``response`` / ``spin_chart`` only when asked for."""
    kwargs = dict(chirp_distance=True, chirp_distance_k0=0, precessing_spin=True)
    default = triangular_group_reparameterisations(
        PRECESSING_PARAMETERS, REFERENCE_TIME, **kwargs)
    assert "response" not in default["luminosity_distance"]
    assert "spin_chart" not in default["a_1"]
    reps = triangular_group_reparameterisations(
        PRECESSING_PARAMETERS, REFERENCE_TIME, chirp_distance_response="network",
        spin_chart="spin-orbit", **kwargs)
    assert reps["luminosity_distance"]["response"] == "network"
    assert reps["a_1"]["spin_chart"] == "spin-orbit"
    # nothing else changes
    for spec in (reps["luminosity_distance"], reps["a_1"]):
        spec.pop("response", None), spec.pop("spin_chart", None)
    assert reps.keys() == default.keys()
    assert all(
        np.array_equal(v, default[name][k]) if isinstance(v, np.ndarray)
        else v == default[name][k]
        for name, spec in reps.items() for k, v in spec.items()
    )
    aligned = triangular_group_reparameterisations(
        BNS_PARAMETERS, REFERENCE_TIME, effective_spin="tabulated",
        spin_chart="spin-orbit")
    assert aligned["chi_1"]["spin_chart"] == "spin-orbit"
    with pytest.raises(ValueError, match="chirp_distance_response"):
        triangular_group_reparameterisations(
            PRECESSING_PARAMETERS, REFERENCE_TIME, chirp_distance_response="nearest",
            **kwargs)
    with pytest.raises(ValueError, match="spin_chart"):
        triangular_group_reparameterisations(
            PRECESSING_PARAMETERS, REFERENCE_TIME, spin_chart="chi_eff", **kwargs)


def test_proposal_with_network_response_and_spin_orbit_chart(tmp_path):
    """A proposal built from the specs has the network response and the
    spin-orbit chart, and maps the prior's points there and back."""
    from nessai.model import Model

    from nessai_gw.reparameterisations.chirp_distance import (
        ChirpDistanceReparameterisation)
    from nessai_gw.reparameterisations.spin import PrecessingSpinReparameterisation

    bounds = {
        "chirp_mass": (1.19, 1.21), "mass_ratio": (0.5, 1.0),
        "luminosity_distance": (1.0, 1000.0), "theta_jn": (0.0, np.pi),
        "psi": (0.0, np.pi), "phase": (0.0, 2 * np.pi), "ra": (0.0, 2 * np.pi),
        "dec": (-np.pi / 2, np.pi / 2),
        "geocent_time": (REFERENCE_TIME - 0.1, REFERENCE_TIME + 0.1),
        "a_1": (0.0, 0.05), "tilt_1": (0.0, np.pi), "a_2": (0.0, 0.05),
        "tilt_2": (0.0, np.pi), "phi_12": (0.0, 2 * np.pi), "phi_jl": (0.0, 2 * np.pi),
    }
    names = list(bounds)

    class _StubModel(Model):
        def __init__(self):
            self.names = names
            self.bounds = {k: np.asarray(v) for k, v in bounds.items()}
            self.rng = np.random.default_rng(3)

        def log_prior(self, x):
            return np.log(self.in_bounds(x), dtype=float)

        def log_likelihood(self, x):
            return np.zeros(len(np.atleast_1d(x)))

    kwargs = dict(chirp_distance=True, chirp_distance_k0=0, precessing_spin=True)
    cls = make_et_group_flow_proposal(names, REFERENCE_TIME, n_clusters_max=1, **kwargs)
    proposal = cls(
        _StubModel(), output=str(tmp_path), poolsize=100,
        reparameterisations=triangular_group_reparameterisations(
            names, REFERENCE_TIME, chirp_distance_response="network",
            spin_chart="spin-orbit", **kwargs),
        # the cogwheel angles are circular dimensions of the flow
        flow_config={"ftype": "circular", "real_transform": "affine", "n_blocks": 1,
                     "n_neurons": 4, "n_layers": 1},
    )
    proposal.initialise()
    reparams = list(proposal._reparameterisation.values())
    (distance,) = [r for r in reparams if isinstance(r, ChirpDistanceReparameterisation)]
    (spins,) = [r for r in reparams if isinstance(r, PrecessingSpinReparameterisation)]
    assert distance.response == "network"
    assert spins.spin_chart == "spin-orbit"
    x = proposal.model.new_point(N=50)
    x_prime, _ = proposal.rescale(x)
    back, _ = proposal.inverse_rescale(x_prime)
    for name in names:  # the points first, then any mirror copies
        np.testing.assert_allclose(back[name][:len(x)], x[name], rtol=1e-8, atol=1e-10)


def test_cogwheel_spins_need_theta_jn():
    without = [n for n in PRECESSING_PARAMETERS if n != "theta_jn"]
    with pytest.raises(ValueError, match="theta_jn"):
        triangular_group_reparameterisations(
            without, REFERENCE_TIME, precessing_spin=True
        )
    triangular_group_reparameterisations(
        without, REFERENCE_TIME, precessing_spin="cartesian"
    )
    with pytest.raises(ValueError, match="precessing_spin"):
        triangular_group_reparameterisations(
            PRECESSING_PARAMETERS, REFERENCE_TIME, precessing_spin="lvk"
        )


@pytest.mark.parametrize(
    "option, spins",
    [(True, {"chi_eff_prime", "chi_diff_prime", "r1_prime", "r2_prime",
             "phi_jl_angle", "phi_12_angle"}),
     ("cartesian", {"chi_eff_prime", "chi_diff_prime", "s1_x", "s1_y",
                    "s2_x", "s2_y"})],
)
def test_prime_parameter_names_precessing_spin(option, spins):
    prime = _prime_parameter_names(
        PRECESSING_PARAMETERS, REFERENCE_TIME, precessing_spin=option
    )
    assert spins <= set(prime)
    assert not any(n.startswith(("a_1", "tilt", "phi_jl_x", "phi_jl_y",
                                 "phi_jl_prime", "phi_12_x", "phi_12_prime"))
                   for n in prime)


def test_prime_space_action_leaves_cogwheel_spins_alone(prime_points):
    """In the cogwheel chart every element, the reflection included, leaves
    the spin coordinates unchanged, as the physical action (theta_jn -> pi -
    theta_jn with phi_jl -> phi_jl + pi) leaves the chart's points."""
    base = ETTriangleGroupAction(reference_time=REFERENCE_TIME)
    spins = ["r1_prime", "phi_jl_angle", "phi_12_angle"]
    action = PrimeSpaceTriangularGroupAction(base, PRIME_NAMES + spins)
    rng = np.random.default_rng(6)
    n = len(prime_points["t_det"])
    points = dict(prime_points)
    for name in spins:
        points[name] = torch.as_tensor(rng.uniform(-np.pi, np.pi, n))
    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        mapped = action(points, modes)
        for name in spins:
            assert torch.equal(mapped[name], points[name]), (g, name)


def test_physical_reflection_fixes_the_cogwheel_chart():
    """The physical group action on (theta_jn, phi_jl) maps a point to one
    with the same cogwheel coordinates."""
    from nessai_gw.reparameterisations import PrecessingSpinReparameterisation

    spin_names = ["a_1", "tilt_1", "a_2", "tilt_2", "phi_12", "phi_jl"]
    bounds = {"a_1": [0, 0.05], "a_2": [0, 0.05], "tilt_1": [0, np.pi],
              "tilt_2": [0, np.pi], "phi_12": [0, 2 * np.pi],
              "phi_jl": [0, 2 * np.pi]}
    chart = PrecessingSpinReparameterisation(
        parameters=spin_names, prior_bounds=bounds
    )
    base = ETTriangleGroupAction(reference_time=REFERENCE_TIME)
    rng = np.random.default_rng(7)
    n = 400
    cos_theta = rng.uniform(-1, 1, n)
    points = {
        "ra": torch.as_tensor(rng.uniform(0, 2 * np.pi, n)),
        "sin_dec": torch.as_tensor(rng.uniform(-1, 1, n)),
        "cos_theta_jn": torch.as_tensor(cos_theta),
        "psi": torch.as_tensor(rng.uniform(0, np.pi, n)),
        "phase": torch.as_tensor(rng.uniform(0, 2 * np.pi, n)),
        "geocent_time": torch.as_tensor(
            REFERENCE_TIME + rng.uniform(-0.1, 0.1, n)
        ),
        "phi_jl": torch.as_tensor(rng.uniform(0, 2 * np.pi, n)),
    }
    x = np.zeros(n, dtype=[(k, "f8") for k in spin_names
                           + ["mass_ratio", "theta_jn"]])
    x["a_1"] = rng.uniform(0, 0.05, n)
    x["a_2"] = rng.uniform(0, 0.05, n)
    x["tilt_1"] = np.arccos(rng.uniform(-1, 1, n))
    x["tilt_2"] = np.arccos(rng.uniform(-1, 1, n))
    x["phi_12"] = rng.uniform(0, 2 * np.pi, n)
    x["mass_ratio"] = rng.uniform(0.5, 1, n)

    def chart_of(d):
        y = x.copy()
        y["theta_jn"] = np.arccos(d["cos_theta_jn"].numpy())
        y["phi_jl"] = d["phi_jl"].numpy()
        x_prime = np.zeros(n, dtype=[(k, "f8") for k in chart.prime_parameters])
        return chart.reparameterise(y, x_prime, np.zeros(n))[1]

    before = chart_of(points)
    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        after = chart_of(base(points, modes))
        for name in chart.prime_parameters:
            d = np.angle(np.exp(1j * (after[name] - before[name])))
            np.testing.assert_allclose(d, 0, atol=1e-9, err_msg=f"{g} {name}")


@pytest.mark.parametrize(
    "phi_jl_names", [("s1_x", "s1_y"), ("phi_jl_x", "phi_jl_y"), ("phi_jl_prime",)]
)
def test_prime_space_action_shifts_phi_jl(prime_points, phi_jl_names):
    """The reflected elements send phi_jl -> phi_jl + pi; the rotations and
    the identity leave it alone, and the map is an involution on it."""
    base = ETTriangleGroupAction(reference_time=REFERENCE_TIME)
    names = PRIME_NAMES + list(phi_jl_names) + ["s2_x"]
    action = PrimeSpaceTriangularGroupAction(base, names)
    rng = np.random.default_rng(5)
    n = len(prime_points["t_det"])
    points = dict(prime_points)
    phi_jl = rng.uniform(0, 2 * np.pi, n)
    if len(phi_jl_names) == 2:
        radius = rng.uniform(0.1, 3, n)
        points[phi_jl_names[0]] = torch.as_tensor(radius * np.cos(phi_jl))
        points[phi_jl_names[1]] = torch.as_tensor(radius * np.sin(phi_jl))
    else:
        points[phi_jl_names[0]] = torch.as_tensor(phi_jl / np.pi - 1)
    points["s2_x"] = torch.as_tensor(rng.normal(size=n))

    def angle(d):
        if len(phi_jl_names) == 2:
            return np.arctan2(d[phi_jl_names[1]].numpy(), d[phi_jl_names[0]].numpy())
        return (d[phi_jl_names[0]].numpy() + 1) * np.pi

    for g in range(base.group_size):
        modes = torch.full((n,), g, dtype=torch.long)
        mapped = action(points, modes)
        _, reflected, _ = base.decode_modes(modes)
        shift = np.pi if bool(reflected[0]) else 0.0
        diff = np.remainder(angle(mapped) - angle(points) - shift + np.pi, 2 * np.pi) - np.pi
        assert np.abs(diff).max() < 1e-9, g
        if len(phi_jl_names) == 2:
            np.testing.assert_allclose(
                torch.hypot(mapped[phi_jl_names[0]], mapped[phi_jl_names[1]]),
                torch.hypot(points[phi_jl_names[0]], points[phi_jl_names[1]]),
            )
        else:
            assert torch.all(mapped[phi_jl_names[0]] >= -1)
            assert torch.all(mapped[phi_jl_names[0]] < 1)
        # the other in-plane spin is invariant
        assert torch.equal(mapped["s2_x"], points["s2_x"])
        back = action(mapped, modes, inverse=True)
        for name in phi_jl_names:
            assert torch.allclose(back[name], points[name], atol=1e-12)


def test_reference_epoch_fixed(tmp_path):
    """A fixed epoch starts where it is configured, frames included, and
    never moves; a resumed epoch is fixed where it was, not moved to the
    configured one."""
    from nessai_gw._geometry import gmst_hours_before

    proposal, live, *_ = _reference_epoch_proposal(
        tmp_path, {"hours": 2.0, "fixed": True})
    epoch = proposal.reference_epoch
    action = proposal.flow.model.prime_space_action
    target = gmst_hours_before(action.sky_frame_merger_gmst, 2.0)
    assert action._action.gmst == pytest.approx(target)
    cd = next(v for v in proposal._reparameterisation.values()
              if hasattr(v, "log_spread"))
    assert cd.gmst == pytest.approx(target)
    # the live points prefer 5 h, but the epoch stays
    proposal.check_state(live)
    assert epoch.hours == 2.0 and not proposal.structure_changed

    # a run resumed from before the epoch was fixed
    epoch.fixed = False
    epoch.hours = 1.0
    proposal.initialise()
    assert proposal.reference_epoch is epoch
    assert epoch.fixed and epoch.hours == 1.0
    assert action._action.gmst == pytest.approx(
        gmst_hours_before(action.sky_frame_merger_gmst, 1.0))
    proposal.check_state(live)
    assert epoch.hours == 1.0 and not proposal.structure_changed


def test_reference_epoch_hours_bounds():
    from nessai_gw.group_mixture import ReferenceEpoch

    assert ReferenceEpoch(0.3, 4.0, hours=1.5, fixed=True).choose(
        lambda g: np.zeros(len(g))) is False
    with pytest.raises(ValueError):
        ReferenceEpoch(0.3, 4.0, hours=5.0)


# -- a likelihood marginalised over the phase and the time ------------------

MARGINAL_PRIME_NAMES = ["sky_u", "sky_v", "psi_prime", "theta_jn_prime"]
MARGINAL_PARAMETERS = [p for p in BNS_PARAMETERS
                       if p not in ("phase", "geocent_time", "luminosity_distance")]


def _marginal_prime_points(prime_points):
    psi = (prime_points["psi_x"].numpy(), prime_points["psi_y"].numpy())
    angle = np.remainder(np.arctan2(psi[1], psi[0]), 2 * np.pi)  # 2 psi
    return {
        "sky_u": prime_points["sky_u"],
        "sky_v": prime_points["sky_v"],
        "psi_prime": torch.as_tensor(angle / np.pi - 1.0),
        "theta_jn_prime": prime_points["theta_jn_prime"],
    }


def _phase_free_action():
    base = ETTriangleGroupAction(reference_time=REFERENCE_TIME, polarisation_quarter=True,
                                 polarisation_offset=0.3, phase=False)
    return PrimeSpaceTriangularGroupAction(base, MARGINAL_PRIME_NAMES, time=False)


def test_phase_free_group_is_sixteen_elements():
    base = ETTriangleGroupAction(reference_time=REFERENCE_TIME, polarisation_quarter=True,
                                 phase=False)
    assert base.group_size == 16
    assert base.mode_factor_sizes == [8, 2]
    assert not base.phase_reflection
    # every element is its inverse's inverse, and step 1 is its own inverse
    modes = torch.arange(16)
    assert torch.equal(base.invert_modes(base.invert_modes(modes)), modes)
    assert torch.equal(base.invert_modes(torch.tensor([8])), torch.tensor([8]))
    # without the quarter turn the phase sector is gone
    assert ETTriangleGroupAction(reference_time=REFERENCE_TIME, phase_reflection=True,
                                 phase=False).group_size == 8


def test_phase_free_prime_action_round_trip(prime_points):
    a = _phase_free_action()
    points = _marginal_prime_points(prime_points)
    n = points["sky_u"].shape[0]
    for g in range(16):
        modes = torch.full((n,), g)
        back = a(a(points, modes), modes, inverse=True)
        assert set(back) == set(MARGINAL_PRIME_NAMES)
        for c in MARGINAL_PRIME_NAMES:
            d = torch.as_tensor(back[c]) - points[c]
            if c in ("psi_prime", "sky_u"):  # circular coordinates
                period = 2.0 if c == "psi_prime" else 1.0
                d = torch.remainder(d + period / 2, period) - period / 2
            assert d.abs().max() < 1e-6, (g, c)


def test_phase_free_fundamental_domain_partitions_orbit(prime_points):
    a = _phase_free_action()
    points = _marginal_prime_points(prime_points)
    n = points["sky_u"].shape[0]
    counts = torch.zeros(n)
    for g in range(16):
        img = a(points, torch.full((n,), g), inverse=True)
        counts += a.in_fundamental_domain(img).float()
    assert torch.all(counts == 1)


def test_phase_free_quarter_turn_is_psi_plus_half_pi(prime_points):
    a = _phase_free_action()
    points = _marginal_prime_points(prime_points)
    n = points["sky_u"].shape[0]
    m8 = a(points, torch.full((n,), 8))  # step 1, no sky element
    # psi -> psi + pi/2: psi_prime = 2 psi / pi - 1 moves by 1 (mod 2)
    d = torch.remainder(m8["psi_prime"] - points["psi_prime"] - 1.0 + 1.0, 2.0) - 1.0
    assert d.abs().max() < 1e-6
    for c in ("sky_u", "sky_v", "theta_jn_prime"):
        assert torch.allclose(m8[c], points[c], atol=1e-9)


def test_phase_free_action_rejects_a_phase_coordinate():
    base = ETTriangleGroupAction(reference_time=REFERENCE_TIME, polarisation_quarter=True,
                                 phase=False)
    with pytest.raises(RuntimeError):
        PrimeSpaceTriangularGroupAction(base, MARGINAL_PRIME_NAMES + ["delta_phase"],
                                        time=False)
    with pytest.raises(RuntimeError, match="t_det"):
        PrimeSpaceTriangularGroupAction(base, MARGINAL_PRIME_NAMES)


@requires_group_mixture
def test_make_et_group_flow_proposal_without_phase_time_distance():
    cls = make_et_group_flow_proposal(
        MARGINAL_PARAMETERS, REFERENCE_TIME, polarisation_quarter=True)
    assert cls._FlowModelClass.group_size == 16
    # psi alone on the circle: its fundamental interval's ends glued by
    # the quarter turn
    circular = make_et_group_flow_proposal(
        MARGINAL_PARAMETERS, REFERENCE_TIME, polarisation_quarter=True, psi_single=True,
        phase_reflection=True, circular_psi_phase=True)
    assert circular._FlowModelClass.group_size == 16
