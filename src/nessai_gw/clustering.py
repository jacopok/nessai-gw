"""The ET-Delta triangle's plateau/clump split, plugged into nessai's
clustered group-mixture flow.

:func:`make_diagonal_split_cluster_flow` is a ``flow_model_factory`` callable for
:func:`nessai_gw.group_mixture.make_et_group_flow_proposal` (with
``n_clusters_max=2``), e.g.::

    make_et_group_flow_proposal(
        names, reference_time, n_clusters_max=2,
        flow_model_factory=functools.partial(
            make_diagonal_split_cluster_flow, activate_min_round=3))

It replaces the free-GMM clustering in ``nessai.flowmodel.group_mixture``
with a fixed split, the diagonal ``|cos theta_jn| = |cos theta|`` (``theta``
the sky's angle from the plane normal), switched on/off by how much a
two-expert representation improves on one (:func:`gaussian_split_gain`).

Background
----------
A single co-sited triangle is exactly degenerate over the whole sky for the
dominant (2, 2) mode; the folded posterior is a thin sheet whose local scale
in sky latitude and inclination differs sharply between the plateau regime
(broad sky, tight inclination, ``|cos theta_jn| < |cos theta|``) and the
clump regime near the eight circularly-polarised directions (compact sky,
broad inclination, ``|cos theta_jn| > |cos theta|``).  The ideal triangle's
likelihood is invariant under the exchange ``|cos theta| <-> |cos theta_jn|``
(with a shift of the azimuth and phase), which maps one side of the diagonal
onto the other and preserves the prior: the diagonal is where the two regimes
meet, and each side holds half of the prior.  On the finished ET-Delta
runs replicate_Delta_v73-78, stages_AS_HF_Delta_d005 and
pop250_AS_HFLF_Delta_i07 it labels 95-99.6 % of the live points as the
straight line then fitted to them did, once the split pays (gain above
~0.3), with an equal or larger gain; on replicate_Delta_v72_legacy and
pop250_AS_HFLF_Delta_i05 it splits better (1.3-1.4 nat/pt against 0.5-0.7
mid-run).  The fitted line is kept on the branch
``archive/fitted-diagonal-split``.

``nessai.flowmodel.group_mixture.ClusteredGroupMixtureFlowWrapper`` already
implements everything a mixture-of-experts base flow needs -- per-expert
neural flows, per-expert canonical standardisation, closed-form mixture
weights, importance-weight-correct ``log_prob``/``sample_and_log_prob``,
warm-starting, hysteresis across training rounds -- driven by two overridable
hooks, ``_k_want`` (how many clusters this round) and ``_labels_for_k``
(which cluster each point belongs to).  The default hooks fit a GMM; the
split here replaces them with the diagonal.

Both experts see the same coordinates (the clustered mixture shares one
``param_names``/reparameterisation set across experts; only the per-expert
flow weights and canonical standardisation differ), although the plateau and
clump branches would want different phase coordinates.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from scipy.special import ndtri
from nessai.flowmodel.group_mixture import (
    ClusteredGroupMixtureFlowWrapper,
    make_clustered_group_mixture_flow,
)
from nessai.flows import reset_permutations, reset_weights

# A nessai child logger, so these lines land in the run's BNS.log.
logger = logging.getLogger("nessai.nessai_gw.clustering")

__all__ = [
    "DiagonalSplitClusterWrapper",
    "diagonal_split_labels",
    "gaussian_split_gain",
    "rank_gaussianise",
    "gaussian_frame",
    "make_diagonal_split_cluster_flow",
]

#: Default minimum fraction of the training points on each side of the
#: diagonal for the split to activate.
MIN_BRANCH_FRACTION = 0.05


def split_coordinates(canon, param_names):
    """``(cos theta_jn, z)`` from canonical prime coordinates with the
    ``angle-sine`` ``theta_jn_prime`` (the fixed-bounds ``[0, pi] -> [-1, 1]``
    rescaling, so ``cos theta_jn = -sin(pi * theta_jn_prime / 2)``) and
    ``z = 1 - 2 sky_v`` along the sky frame's pole.  The fallback of
    :meth:`DiagonalSplitClusterWrapper._split_coords` for an expert without
    a prime-space action; with one (and with the polarisation ellipse, whose
    ``theta_jn_prime`` is a residual) the action decodes ``cos theta_jn``
    (:meth:`nessai_gw.group_mixture.PrimeSpaceTriangularGroupAction.split_coordinates`).
    """
    canon = np.asarray(canon, dtype=float)
    p = canon[:, param_names.index("theta_jn_prime")]
    v = canon[:, param_names.index("sky_v")]
    return -np.sin(0.5 * np.pi * p), 1.0 - 2.0 * v


def diagonal_split_labels(cos_theta_jn, z):
    """1 on the clump side of the diagonal, ``|cos theta_jn| > |z|``
    (``z`` the cosine of the sky's angle from the plane normal), else 0."""
    return (np.abs(cos_theta_jn) > np.abs(z)).astype(int)


def _half_logdet(cov):
    sign, ld = np.linalg.slogdet(cov)
    return 0.5 * ld if sign > 0 else np.inf


def rank_gaussianise(x):
    """Each column of ``x`` mapped to standard-normal scores by rank,
    ``ndtri(rank / (n + 1))``: the same ordering with an exactly Gaussian
    marginal, so a heavy tail no longer dominates a covariance."""
    x = np.asarray(x, dtype=float)
    ranks = np.argsort(np.argsort(x, axis=0, kind="stable"), axis=0) + 1
    return ndtri(ranks / (x.shape[0] + 1.0))


def gaussian_frame(t, param_names, circular_idx=None, rank_params=()):
    """The base-flow frame ``t`` the split gain is measured in: without the
    circular columns (zeroed by the routing frame) and any other constant
    column, with the ``rank_params`` columns rank-Gaussianised
    (:func:`rank_gaussianise`)."""
    t = np.asarray(t, dtype=float)
    keep = np.ones(t.shape[1], dtype=bool)
    if circular_idx is not None:
        idx = circular_idx
        if hasattr(idx, "cpu"):
            idx = idx.cpu().numpy()
        idx = np.asarray(idx, dtype=int).ravel()
        if idx.size:
            keep[idx] = False
    keep &= t.std(axis=0) > 0
    rank = [
        i
        for i, name in enumerate(param_names)
        if name in rank_params and keep[i]
    ]
    if rank:
        t = t.copy()
        t[:, rank] = rank_gaussianise(t[:, rank])
    return t[:, keep]


def gaussian_split_gain(t, labels, min_count=2):
    """Per-point log-likelihood gain (nats) of fitting each side of a binary
    split with its own Gaussian, over one Gaussian for everything.

    ``0.5 logdet(S) - sum_j w_j [0.5 logdet(S_j) - log w_j]`` with ML
    covariances in the base-flow frame ``t``.  A closed-form proxy for how
    much two separately-standardised experts beat a single flow: it is large
    exactly when the two sides have very different scales/orientations
    (heteroscedasticity), not merely different means.  Returns ``-inf`` if
    either side has fewer than ``min_count`` points.
    """
    t = np.asarray(t, dtype=float)
    labels = np.asarray(labels).astype(bool)
    n = t.shape[0]
    out = _half_logdet(np.cov(t, rowvar=False, bias=True))
    for m in (labels, ~labels):
        nj = int(m.sum())
        if nj < max(min_count, t.shape[1] + 1):
            return -np.inf
        w = nj / n
        out -= w * (
            _half_logdet(np.cov(t[m], rowvar=False, bias=True)) - np.log(w)
        )
    return float(out)


class DiagonalSplitClusterWrapper(ClusteredGroupMixtureFlowWrapper):
    """:class:`ClusteredGroupMixtureFlowWrapper` split at the diagonal
    ``|cos theta_jn| = |cos theta|`` instead of by a GMM.

    The diagonal is fixed (:func:`diagonal_split_labels`); every clustering
    round (:meth:`_k_want`) only decides whether it is used, from
    :func:`gaussian_split_gain` on the current training points.  The split
    activates once the gain reaches :attr:`gain_on` with at least
    :attr:`activate_fraction` of the points on each side -- and, when the
    wrapper's ``freeze_min_size`` is set, at least
    :attr:`activate_min_size_factor` times that many unique live points on
    the smaller side, so a split is never born with a side the freeze would
    catch before its expert was ever trained -- and collapses once the gain
    drops below :attr:`gain_off` or a side falls below
    :attr:`min_branch_fraction_floor` -- unless the wrapper's
    ``freeze_min_size`` is set: then a side below it keeps its frozen expert
    until it has no points left.  The base class's
    ``k_grow_patience``/``k_shrink_patience`` add the round-to-round
    persistence.  Before the data break the prior's symmetry each side holds
    about half the points and the gain is negative (about -0.4 nat/pt), so the
    split stays off until the two branches differ in shape.

    Tunables are class attributes, set by :func:`make_diagonal_split_cluster_flow`.
    """

    #: Gain (nats per training point) needed to activate the split.
    gain_on = 0.6
    #: Once active, the split collapses when the gain falls below this.
    gain_off = 0.4
    #: Base-frame coordinates rank-Gaussianised (:func:`rank_gaussianise`)
    #: before the gain: the chirp distance diverges where the reference
    #: detector is blind (a band in ``sky_v``), and that tail alone is worth
    #: ~1 nat/pt to a split crossing it.
    rank_gaussian_params = ("chirp_distance",)
    #: Minimum fraction of points on each side to activate.
    activate_fraction = MIN_BRANCH_FRACTION
    #: Once active, the split collapses when either side falls below this.
    min_branch_fraction_floor = 0.01
    #: With ``freeze_min_size`` set, the smaller side needs at least this
    #: many times ``freeze_min_size`` unique live points to activate.  2
    #: matches the thaw threshold of ``_update_frozen``, so a split cannot
    #: turn on and freeze a side in quick succession.  Stated in points (not
    #: ``-ln X`` or a fraction), so it holds for any ``nlive``.
    activate_min_size_factor = 2.0
    #: Minimum number of clustering rounds before the split may activate
    #: (a coarse config-time guard; 0 disables it).
    activate_min_round = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer(
            "_split_gain",
            torch.full((), -np.inf, dtype=torch.get_default_dtype()),
        )

    def _carry_over_group_state(self, old):
        super()._carry_over_group_state(old)
        if isinstance(old, DiagonalSplitClusterWrapper):
            with torch.no_grad():
                self._split_gain.copy_(old._split_gain)

    #: How far an expert's live population may shrink (relative to the
    #: largest it has been since its flow weights were last (re)initialised)
    #: before those weights get reset. ``None`` disables this entirely
    #: (the old behaviour: warm-start forever, never reset).
    #:
    #: MLE flow training only ever pulls density *towards* the current
    #: training points -- nothing in the objective pushes density *away*
    #: from a region once no data lands there. Every expert starts from a
    #: shared, broad ancestor (at a *first* split, ``experts[1]`` is a
    #: literal copy of the pre-split single flow, which was itself trained
    #: on the *entire*, much wider, live population up to that point -- see
    #: :meth:`_cluster`'s warm-start block, unchanged here). Continued
    #: per-round fine-tuning on an ever-shrinking, ever-narrower routed
    #: subset (as the branch localises) never gets a training signal to
    #: unlearn that inherited breadth, so it can persist for tens of
    #: thousands of iterations as free-standing, catastrophically-low-
    #: likelihood density that ``populate()`` keeps sampling and rejecting
    #: (see the ET-Delta v40split investigation: expert 0 shrank from
    #: ~5000 live points at first activation to ~200, and a from-scratch
    #: (non-warm-started) flow trained on just its current ~200 points
    #: showed none of the stale-density lobe the live, warm-started
    #: version did).
    #:
    #: Checked every clustering round, per active expert, against a
    #: running high-water mark of that expert's own share of the training
    #: rows since its last reset (:meth:`_maybe_reset_shrunk_experts`); tripping the
    #: factor reinitialises that expert's flow weights (and its canonical
    #: standardisation) so its next few training rounds rebuild density
    #: from only the live points it actually owns now, instead of carrying
    #: forward a wide ancestor. A *growing* population never triggers this
    #: -- growth just means more data for the flow to (correctly) spread
    #: over, not stale unmatched density.
    reset_shrink_factor = 2.0

    #: Set by the sampler before a training (or by hand) to keep the number
    #: of experts and their weights as they are for one clustering round:
    #: no switch on/off, no shrink reset.  Used to retry a training whose
    #: result was discarded (nessai's training guard) without repeating the
    #: change that made it worse.  Cleared by :meth:`_cluster`.
    hold_structure = False
    #: Whether the last clustering round reset an expert or changed the
    #: number of experts (read by the sampler's guard).
    structure_changed = False

    def _cluster(self, x):
        k_before = int(self._n_active.item())
        self._expert_was_reset = False
        try:
            labels = super()._cluster(x)
            self._maybe_reset_shrunk_experts(labels)
        finally:
            self.hold_structure = False
        k = int(self._n_active.item())
        self.structure_changed = bool(self._expert_was_reset or k != k_before)
        return labels

    def _maybe_reset_shrunk_experts(self, labels):
        """Reset any active expert whose share of the training rows has
        shrunk more than :attr:`reset_shrink_factor` since its own high-water
        mark (see that attribute's docstring for why). ``labels`` is this
        round's per-row expert assignment, as returned by :meth:`_cluster`.

        Shares, not counts: the rows sometimes carry mirror copies of the
        live points (boundary inversion with duplication) and sometimes not,
        which halves every count at once.  The marks restart when the number
        of active experts changes, so switching the split on (the single
        expert going from all the rows to its side of the diagonal) is not a
        shrink.
        """
        if self.reset_shrink_factor is None:
            return
        k = int(self._n_active.item())
        if k < 1:
            return
        ref = getattr(self, "_expert_ref_size", None)
        if (
            ref is None
            or len(ref) != self.n_experts
            or getattr(self, "_expert_ref_k", None) != k
        ):
            # Not a buffer: a resume restarts high-water tracking, which
            # only delays detecting a shrink that happened within the gap.
            ref = np.zeros(self.n_experts)
            self._expert_ref_size = ref
            self._expert_ref_k = k

        counts = np.bincount(
            labels.detach().cpu().numpy(), minlength=self.n_experts
        )
        total = max(float(counts.sum()), 1.0)
        for j in range(k):
            n_j = float(counts[j]) / total
            keeps_warm = getattr(self, "keeps_warm", None)
            if (
                n_j <= 0
                or self.is_frozen(j)
                or (keeps_warm is not None and keeps_warm(j))
            ):
                # never rebuild a flow from the few points of a dying mode:
                # a small expert (``warm_max_share``) is only warm-started
                continue
            if ref[j] <= 0:
                ref[j] = n_j
                continue
            ref[j] = max(ref[j], n_j)
            if self.hold_structure:
                continue
            if n_j * self.reset_shrink_factor < ref[j]:
                expert = self.experts[j]
                expert.apply(reset_weights)
                expert.apply(reset_permutations)
                expert._canon_seen.zero_()
                expert._domain_mass_seen = False
                trained = getattr(self, "_trained", None)
                if trained is not None:
                    # a fresh flow: it must train before it may freeze
                    trained[j] = False
                self._expert_was_reset = True
                logger.info(
                    "DiagonalSplitClusterWrapper: expert %d share of the "
                    "training rows shrank %.3f -> %.3f (>%gx since its last "
                    "reset) -- resetting its flow weights so it rebuilds "
                    "density from its current live points instead of "
                    "carrying forward a wider ancestor",
                    j,
                    ref[j],
                    n_j,
                    self.reset_shrink_factor,
                )
                ref[j] = n_j

    def _split_coords(self, t):
        """Base-flow-frame ``t`` -> ``(cos theta_jn, z)`` numpy arrays
        (``z`` the cosine of the sky's angle from the plane normal)."""
        e = self.experts[0]
        t = torch.as_tensor(np.asarray(t), dtype=self._base_mu.dtype)
        with torch.no_grad():
            canon, _ = e._from_base(t)
            action = getattr(e, "prime_space_action", None)
            if action is not None and hasattr(action, "split_coordinates"):
                names = list(e.param_names)
                c, z = action.split_coordinates(
                    {n: canon[:, i] for i, n in enumerate(names)}
                )
                return c.cpu().numpy(), z.cpu().numpy()
        return split_coordinates(canon.cpu().numpy(), list(e.param_names))

    def _gaussian_frame(self, t):
        """``t`` without the columns the routing frame zeroes.

        :meth:`_fold_to_base` sets circular dims (e.g. ``circular-psi-phase``)
        to zero for nearest-centroid routing; left in, those constant columns
        make every covariance singular, the gain ``-inf`` and the split
        impossible.  Any other zero-variance column is dropped too.  The
        :attr:`rank_gaussian_params` columns are rank-Gaussianised.
        """
        experts = getattr(self, "experts", None)
        idx = getattr(experts[0], "_circular_idx", None) if experts else None
        names = list(experts[0].param_names) if experts else []
        return gaussian_frame(t, names, idx, self.rank_gaussian_params)

    def _split_labels(self, c, z):
        """1 on the clump side of the diagonal, else 0."""
        return diagonal_split_labels(c, z)

    def _n_unique_small_side(self, c, z):
        """Unique live points on the smaller side of the diagonal -- the
        count ``_update_frozen`` compares with ``freeze_min_size`` (the
        leading ``n_unique_rows`` rows; the rest duplicate them)."""
        lab = self._split_labels(c, z)
        n_u = getattr(self, "n_unique_rows", None)
        if n_u is not None and 0 < n_u < len(lab):
            lab = lab[:n_u]
        n1 = int(lab.sum())
        return min(n1, len(lab) - n1)

    def _k_want(self, t, ts, mu, sd):
        """2 while the split pays for itself, else 1 (see the class
        docstring)."""
        if self.n_experts < 2:
            return 1
        self._retrain_note = None
        self._cluster_round_count = (
            getattr(self, "_cluster_round_count", 0) + 1
        )
        active = (
            bool(self._clustering_seen) and int(self._n_active.item()) >= 2
        )
        if self.hold_structure:
            return 2 if active else 1

        c, z = self._split_coords(t)
        lab = self._split_labels(c, z)
        gain = gaussian_split_gain(self._gaussian_frame(t), lab)
        frac = float(lab.mean())
        self._split_gain.fill_(gain)
        # the summary's header gives k, i.e. whether the split is on
        self._retrain_note = (
            f"diagonal split gain {gain:.2f} nat/pt, clump side {frac:.2f}"
        )
        logger.debug(
            "Diagonal split |cos theta_jn| > |cos theta|: gain %.3f nat/pt "
            "(on %.2f / off %.2f), clump-side fraction %.3f, %s",
            gain,
            self.gain_on,
            self.gain_off,
            frac,
            "active" if active else "inactive",
        )
        f_min = min(frac, 1.0 - frac)
        n_small = int(round(f_min * len(c)))
        if active and self.freeze_min_size is not None and (
            n_small < self.freeze_min_size
        ):
            # A side sinking below the likelihood threshold: its (frozen)
            # expert keeps proposing until the last of its points is gone,
            # so the peak of that mode is sampled to the end.  The gain test
            # is meaningless on a handful of points.
            if n_small == 0:
                self._k_now = True
                return 1
            return 2
        if active:
            keep = gain >= self.gain_off and f_min >= self.min_branch_fraction_floor
            return 2 if keep else 1
        if self._cluster_round_count < self.activate_min_round:
            return 1
        if not (gain >= self.gain_on and f_min >= self.activate_fraction):
            return 1
        if self.freeze_min_size is not None:
            n_min = self.activate_min_size_factor * self.freeze_min_size
            n_u = self._n_unique_small_side(c, z)
            if n_u < n_min:
                logger.debug(
                    "Diagonal split: not activating -- smaller side has %d "
                    "unique live points (< %.0f = %g x freeze_min_size), its "
                    "expert would be frozen before it was trained",
                    n_u,
                    n_min,
                    self.activate_min_size_factor,
                )
                return 1
        return 2

    def _labels_for_k(self, t, ts, mu, sd, k, k_cur, prev_raw):
        if k < 2:
            labels = np.zeros(ts.shape[0], dtype=int)
            return labels, ts.mean(0, keepdims=True)
        labels = self._split_labels(*self._split_coords(t))
        centroids = np.stack(
            [
                ts[labels == j].mean(axis=0)
                if np.any(labels == j)
                else ts.mean(axis=0)
                for j in range(2)
            ]
        )
        return labels, centroids

    @torch.no_grad()
    def _route(self, x):
        """Route by the diagonal (not nearest-centroid), so training,
        clustering and ``populate()`` all agree on which expert owns a
        point."""
        act = int(self._n_active.item())
        if act <= 1 or not bool(self._clustering_seen):
            return torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        t = self._fold_to_base(x).detach().cpu().numpy()
        labels = self._split_labels(*self._split_coords(t))
        return torch.as_tensor(labels, dtype=torch.long, device=x.device)


def make_diagonal_split_cluster_flow(
    gain_on=None,
    gain_off=None,
    activate_fraction=None,
    activate_min_round=0,
    reset_shrink_factor=None,
    **kwargs,
):
    """:func:`~nessai.flowmodel.group_mixture.make_clustered_group_mixture_flow`
    with :class:`DiagonalSplitClusterWrapper` as the clustering strategy.

    Parameters
    ----------
    gain_on, gain_off : float, optional
        Activation / collapse thresholds on :func:`gaussian_split_gain`
        (nats per point).  ``None`` keeps the class defaults (0.6 / 0.4).
    activate_fraction : float, optional
        Minimum fraction of points on each side to activate.  ``None`` keeps :data:`MIN_BRANCH_FRACTION`.
    activate_min_round : int, optional
        Clustering rounds before the split may activate at all (0: off).
    reset_shrink_factor : float or "off", optional
        See :attr:`DiagonalSplitClusterWrapper.reset_shrink_factor`.
    **kwargs
        Forwarded to
        :func:`~nessai.flowmodel.group_mixture.make_clustered_group_mixture_flow`.
    """
    kwargs.setdefault("n_clusters_max", 2)
    base_cls = make_clustered_group_mixture_flow(**kwargs)

    class DiagonalSplitCustom(base_cls):
        pass

    attrs = {"activate_min_round": int(activate_min_round)}
    if gain_on is not None:
        attrs["gain_on"] = float(gain_on)
    if gain_off is not None:
        attrs["gain_off"] = float(gain_off)
    if activate_fraction is not None:
        attrs["activate_fraction"] = float(activate_fraction)
    if reset_shrink_factor is not None:
        attrs["reset_shrink_factor"] = (
            None
            if reset_shrink_factor == "off"
            else float(reset_shrink_factor)
        )
    DiagonalSplitCustom.wrapper_cls = type(
        "BoundDiagonalSplitClusterWrapper",
        (DiagonalSplitClusterWrapper,),
        attrs,
    )
    return DiagonalSplitCustom
