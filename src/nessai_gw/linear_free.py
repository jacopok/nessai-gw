"""The waveform's own linear-free time and phase, a variant of cogwheel's
linear-free coordinates (Roulet et al. 2022, arXiv:2207.03508; Islam et
al. 2022), extended from the time to the phase as well.

cogwheel fixes the time so that, against a reference waveform, the
intrinsic parameters do not move the (2, 2) mode's phase on average over
the band (a weighted linear fit of the relative phase, its slope removed).
Here both coefficients of that fit are removed: with ``h_c(f; theta)``
the waveform's dominant circular polarisation at ``psi = phase = 0`` and
``h_c,ref`` the reference's,

    s arg(h_c / h_c,ref) ~ c0(theta) + c1(theta) f     (weights |h_ref|^2 / S)

over a band of the detectors' sensitivity, ``s`` the sign with which
``phase`` enters ``h_c``; the time and phase are then measured as

    t -> t - c1 / 2 pi,    phase -> phase + c0 / 2

(each minus a constant).  ``theta`` is the intrinsic parameters and
``theta_jn``: the maps read neither the time nor the phase nor ``psi``, so
they are triangular shifts with unit Jacobian, invariant under the
polarisation / phase group.  Unlike a tangent at one frequency (the
IMRPhenomXAS phase of :class:`PolarisationPhaseReparameterisation`, or
2PN's time to merger) the fit is the model's own, precession and higher
modes included: on GW150914's late live set (IMRPhenomXPHM) it moves the
conditional peak of ``(t, phase)`` by 0.2-0.4 of its width across the
intrinsic parameters, against 40-60 for those.

With ``mode="exact"`` the user function is evaluated at every point the
maps see, flow draws included (it should be cheap: e.g. the waveform on a
few hundred frequency nodes); only the constants and the clipping range
come from :meth:`LinearFreeModel.fit`.  With ``mode="emulate"`` the exact
``(c0, c1)`` are computed only at :meth:`LinearFreeModel.fit` (each
training, on the training points), and emulated in between by a
polynomial in the standardised intrinsic parameters (in-plane spins as
Cartesian components in the J frame, and ``cos theta_jn``).  Any smooth
function keeps the maps exactly invertible; the emulator only sets how
well they decorrelate.  The phase is emulated through ``exp(2 i D)``, so
its wraps (it is defined modulo pi) do not spoil the fit.
"""
import hashlib
import importlib
from itertools import combinations_with_replacement

import numpy as np

from . import nessai_logger

logger = nessai_logger.getChild("linear_free")

#: the precessing spins, read as (a_i, tilt_i, phi_12, phi_jl)
PRECESSING = ("a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl")


class LinearFreeModel:
    """Emulated linear-free time and phase offsets, shared by the time and
    phase reparameterisations (``linear_free=``).

    Parameters
    ----------
    function : callable or str
        ``f(params) -> (dt, dphase)``, arrays of shape ``(N,)``: the exact
        offsets, ``dt = c1 / 2 pi`` (s) and ``dphase = c0 / 2`` (rad, modulo
        pi), NaN where the waveform fails; ``params`` a dict of arrays of
        ``parameters``.  A ``"module:function"`` string is imported when
        first needed, and is what is pickled.
    parameters : sequence of str
        The x-space parameters ``function`` and the emulator read: the
        masses, spins (aligned ``chi_1``, ``chi_2`` or precessing
        :data:`PRECESSING`), tides and ``theta_jn``.
    degree : int, optional
        Degree of the emulating polynomial (default 3).
    max_points : int, optional
        At most this many training points (a fixed-seed subset) are
        evaluated exactly at each fit (default 3000).
    ridge : float, optional
        Relative ridge penalty of the least-squares fit (default 1e-8).
    mode : {"emulate", "exact"}, optional
        Emulate the offsets between fits (default), or evaluate ``function``
        at every point (the last result is cached, so the time and phase
        reparameterisations share one evaluation of the same points).
    margin : float, optional
        In exact mode, the time offsets are clipped to the range of the last
        fit's widened by this fraction of it on each side (default 0.5).
    """

    def __init__(self, function, parameters, degree=3, max_points=3000, ridge=1e-8,
                 mode="emulate", margin=0.5):
        if mode not in ("emulate", "exact"):
            raise ValueError(f"mode must be 'emulate' or 'exact', not {mode!r}")
        self.mode = mode
        self.margin = float(margin)
        self._cache = None
        self.function = function
        self._fn = None
        self.parameters = list(parameters)
        if "chirp_mass" not in self.parameters or "mass_ratio" not in self.parameters:
            raise ValueError("LinearFreeModel needs chirp_mass and mass_ratio")
        self.degree = int(degree)
        self.max_points = int(max_points)
        self.ridge = float(ridge)
        self.state = None
        self._fingerprint = None
        self.n_fits = 0

    # -- the exact function ------------------------------------------------
    def _function(self):
        if self._fn is None:
            spec = self.function
            if callable(spec):
                self._fn = spec
            else:
                module, _, name = str(spec).partition(":")
                self._fn = getattr(importlib.import_module(module), name)
        return self._fn

    def exact(self, x):
        """The exact ``(dt, dphase)`` at ``x``."""
        params = {n: np.asarray(x[n], dtype=float) for n in self.parameters}
        dt, dphase = self._function()(params)
        return np.asarray(dt, dtype=float), np.asarray(dphase, dtype=float)

    def _exact_cached(self, x):
        """:meth:`exact`, reusing the last result if ``x`` is the same points."""
        fp = self._hash(x, self.parameters)
        if self._cache is None or self._cache[0] != fp:
            self._cache = (fp,) + self.exact(x)
        return self._cache[1], self._cache[2]

    # -- features ----------------------------------------------------------
    def _raw_features(self, x):
        g = lambda n: np.asarray(x[n], dtype=float)  # noqa: E731
        cols = [g("chirp_mass"), g("mass_ratio")]
        names = set(self.parameters)
        if set(PRECESSING) <= names:
            a1, a2, t1, t2 = g("a_1"), g("a_2"), g("tilt_1"), g("tilt_2")
            p12, pjl = g("phi_12"), g("phi_jl")
            p1, p2 = a1 * np.sin(t1), a2 * np.sin(t2)
            cols += [a1 * np.cos(t1), a2 * np.cos(t2), p1 * np.cos(pjl), p1 * np.sin(pjl),
                     p2 * np.cos(pjl + p12), p2 * np.sin(pjl + p12)]
        else:
            cols += [g(n) for n in ("chi_1", "chi_2") if n in names]
        if "theta_jn" in names:
            cols.append(np.cos(g("theta_jn")))
        cols += [g(n) for n in ("lambda_1", "lambda_2", "lambda_tilde", "delta_lambda_tilde")
                 if n in names]
        return np.stack(cols, axis=-1)

    def _design(self, x):
        s = self.state
        u = (self._raw_features(x) - s["mean"]) / s["std"]
        u = np.clip(u[:, s["keep"]], -8.0, 8.0)
        columns = [np.ones(len(u))]
        for d in range(1, self.degree + 1):
            for combo in combinations_with_replacement(range(u.shape[1]), d):
                columns.append(np.prod(u[:, list(combo)], axis=1))
        return np.stack(columns, axis=1)

    def _lstsq(self, A, y):
        scale = np.sqrt(np.mean(A ** 2, axis=0)) + 1e-300
        As = A / scale
        G = As.T @ As
        G[np.diag_indices_from(G)] += self.ridge * np.trace(G) / len(G)
        return np.linalg.solve(G, As.T @ y) / scale

    # -- the fit -----------------------------------------------------------
    @staticmethod
    def _hash(x, names):
        h = hashlib.sha1()
        h.update(str(len(x)).encode())
        for n in names:
            h.update(np.ascontiguousarray(np.asarray(x[n], dtype=float)).tobytes())
        return h.hexdigest()

    def fit(self, x):
        """Evaluate the exact offsets on (a subset of) ``x`` and refit the
        emulator; a no-op if ``x`` is the set of the last fit (the time and
        phase reparameterisations both call it at each update)."""
        if len(x) < 2:
            return
        fp = self._hash(x, self.parameters)
        if fp == self._fingerprint:
            return
        self._fingerprint = fp
        if self.mode == "exact":
            return self._fit_exact(x)
        rng = np.random.default_rng(len(x))
        idx = (np.arange(len(x)) if len(x) <= self.max_points
               else np.sort(rng.choice(len(x), self.max_points, replace=False)))
        y = x[idx]
        dt, dphase = self.exact(y)
        ok = np.isfinite(dt) & np.isfinite(dphase)
        raw = self._raw_features(y)
        ok &= np.all(np.isfinite(raw), axis=1)
        n_terms = len(list(combinations_with_replacement(range(raw.shape[1] + 1), self.degree)))
        if ok.sum() < 3 * n_terms:
            logger.warning("Linear-free fit: %d finite points for %d terms; offsets "
                           "left out", ok.sum(), n_terms)
            self.state = None
            return
        mean, std = raw[ok].mean(axis=0), raw[ok].std(axis=0)
        keep = std > 0
        self.state = dict(mean=mean, std=np.where(keep, std, 1.0), keep=keep)
        # time: outliers (a failed unwrap) out of the fit, predictions clipped
        t0 = float(np.median(dt[ok]))
        mad = 1.4826 * float(np.median(np.abs(dt[ok] - t0))) + 1e-12
        fit_t = ok & (np.abs(dt - t0) < 10 * mad)
        A = self._design(y)
        beta_t = self._lstsq(A[fit_t], dt[fit_t] - t0)
        # phase (mod pi) through exp(2 i D)
        z = np.exp(2j * dphase[ok])
        d0 = float(np.angle(np.mean(z)) / 2)
        r = np.angle(np.exp(2j * (dphase - d0)))      # 2 (D - d0) in (-pi, pi]
        beta_c = self._lstsq(A[ok], np.cos(r[ok]))
        beta_s = self._lstsq(A[ok], np.sin(r[ok]))
        lo, hi = np.min(dt[fit_t] - t0), np.max(dt[fit_t] - t0)
        self.state.update(beta_t=beta_t, beta_c=beta_c, beta_s=beta_s, t_lo=float(lo),
                          t_hi=float(hi), t0=t0, d0=d0)
        self.n_fits += 1
        # residuals in the units the reparameterisations see
        et = dt[fit_t] - t0 - np.clip(A[fit_t] @ beta_t, lo, hi)
        ep = np.angle(np.exp(2j * (dphase[ok] - d0)) / np.exp(1j * np.angle(
            A[ok] @ beta_c + 1j * A[ok] @ beta_s))) / 2
        self.state.update(sd_t=float(np.std(dt[fit_t])), resid_t=float(np.std(et)),
                          sd_phase=float(np.sqrt(-2 * np.log(max(abs(np.mean(z)), 1e-300))) / 2),
                          resid_phase=float(np.std(ep)), n_points=int(ok.sum()),
                          n_terms=len(beta_t))
        logger.info(
            "Linear-free fit %d on %d points (%d terms): time spread %.3g ms, emulator "
            "residual %.3g ms; phase spread %.3g rad, residual %.3g rad", self.n_fits,
            ok.sum(), len(beta_t), 1e3 * self.state["sd_t"], 1e3 * self.state["resid_t"],
            self.state["sd_phase"], self.state["resid_phase"])

    def _fit_exact(self, x):
        """Exact mode: the constants and the clipping range from ``x``."""
        dt, dphase = self._exact_cached(x)
        ok = np.isfinite(dt) & np.isfinite(dphase)
        if ok.sum() < 2:
            logger.warning("Linear-free fit: %d finite points; offsets left out", ok.sum())
            self.state = None
            return
        t0 = float(np.median(dt[ok]))
        mad = 1.4826 * float(np.median(np.abs(dt[ok] - t0))) + 1e-12
        inl = ok & (np.abs(dt - t0) < 10 * mad)
        lo, hi = np.min(dt[inl] - t0), np.max(dt[inl] - t0)
        pad = self.margin * (hi - lo)
        z = np.exp(2j * dphase[ok])
        self.state = dict(t0=t0, d0=float(np.angle(np.mean(z)) / 2), t_lo=float(lo - pad),
                          t_hi=float(hi + pad), sd_t=float(np.std(dt[inl])),
                          sd_phase=float(np.sqrt(-2 * np.log(max(abs(np.mean(z)), 1e-300))) / 2),
                          n_points=int(ok.sum()), n_outliers=int(ok.sum() - inl.sum()))
        self.n_fits += 1
        logger.info("Linear-free fit %d (exact) on %d points (%d failed, %d time outliers): "
                    "time spread %.3g ms, phase spread %.3g rad", self.n_fits, ok.sum(),
                    len(x) - ok.sum(), self.state["n_outliers"], 1e3 * self.state["sd_t"],
                    self.state["sd_phase"])

    # -- the offsets ----------------------------------------------------------
    def time_shift(self, x):
        """``c1 / 2 pi`` minus a constant (s), emulated or exact; 0 before a fit."""
        if self.state is None or not len(x):
            return np.zeros(len(x))
        s = self.state
        if self.mode == "exact":
            dt, _ = self._exact_cached(x)
            out = np.clip(dt - s["t0"], s["t_lo"], s["t_hi"])
            return np.where(np.isfinite(out), out, 0.0)
        with np.errstate(invalid="ignore", over="ignore"):
            out = np.clip(self._design(x) @ s["beta_t"], s["t_lo"], s["t_hi"])
        return np.where(np.isfinite(out), out, 0.0)

    def phase_shift(self, x):
        """``c0 / 2`` minus a constant (rad, modulo pi), emulated or exact; 0
        before a fit."""
        if self.state is None or not len(x):
            return np.zeros(len(x))
        s = self.state
        if self.mode == "exact":
            _, dphase = self._exact_cached(x)
            out = np.angle(np.exp(2j * (dphase - s["d0"]))) / 2
            return np.where(np.isfinite(out), out, 0.0)
        with np.errstate(invalid="ignore", over="ignore"):
            A = self._design(x)
            out = np.angle(A @ s["beta_c"] + 1j * (A @ s["beta_s"])) / 2
        return np.where(np.isfinite(out), out, 0.0)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fn"] = None
        state["_cache"] = None
        if callable(state.get("function")):
            fn = state["function"]
            state["function"] = f"{fn.__module__}:{fn.__qualname__}"
        return state

    def __setstate__(self, state):
        state.setdefault("mode", "emulate")
        state.setdefault("margin", 0.5)
        state.setdefault("_cache", None)
        self.__dict__.update(state)
