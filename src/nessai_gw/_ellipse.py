"""The sky -> polarisation-ellipse map of a single triangular detector.

Why this exists
---------------
In the frozen long-wavelength limit the three nested interferometers of a
triangle have detector tensors that sum to zero, so the null stream
``sum_k h_k = 0`` is exact and the data span two complex dimensions at each
frequency -- the same dimension as ``(h_+, h_x)``.  Writing
``Z_k = F_+,k + i F_x,k`` at ``psi = 0``, the dominant-mode response is

    h_k = [ alpha Z_k + beta conj(Z_k) ] A(f),

    alpha = c_+ e^{-2i psi} e^{2i phi_c} / d_L,   c_+ = (1 + cos iota)^2 / 4,
    beta  = c_- e^{+2i psi} e^{2i phi_c} / d_L,   c_- = (1 - cos iota)^2 / 4,

and ``span{Z(n), conj(Z(n))}`` is that whole two-dimensional space for *every*
sky direction ``n``.  The sky is therefore exactly degenerate: any ``n`` fits
the data, with ``(psi, iota, phi_c, d_L)`` solved for.  The discrete group
folded by :mod:`nessai_gw.group_mixture` is a subgroup of that continuous
degeneracy, not the whole of it.

What survives is that the *inclination is determined by the assumed sky
position*.  Solving ``alpha Z(n) + beta conj(Z(n)) = a_0`` in the least-squares
sense for a fiducial response pattern ``a_0`` gives

    cos iota*(n) = (sqrt|alpha| - sqrt|beta|) / (sqrt|alpha| + sqrt|beta|),

a smooth function of ``n`` alone.  The posterior samples track it closely,
and subtracting it turns a strongly bimodal ``cos theta_jn`` marginal into a
single unimodal bump.  That is what
:class:`nessai_gw.reparameterisations.PolarisationEllipseReparameterisation`
does with it.

Equivariance
------------
The map is built on the *idealised* planar triangle implied by the group
action's ``plane_normal`` -- three 60-degree V interferometers sharing one
plane and one vertex -- rather than on the real, slightly non-planar geometry.
That is deliberate: with the idealised tensors

* a quarter turn of the source azimuth about the plane normal sends
  ``Z -> -Z``, hence ``(alpha, beta) -> (-alpha, -beta)`` and leaves
  ``cos iota*`` unchanged;
* reflection through the detector plane sends ``Z -> conj(Z)``, which exchanges
  ``alpha`` and ``beta`` and sends ``cos iota* -> -cos iota*``,

both to machine precision, so the residual coordinate
``cos theta_jn - cos iota*(n)`` transforms under the group exactly as
``cos theta_jn`` itself does and the fold needs no modification.  With the real
ET-EMR tensors those identities hold only to ~1e-3, and the map fits the
samples no better.

The module also holds the ``(psi, phase)`` predictions of the residual phase
coordinates (:class:`SheetPhase`, :class:`ObservedPhase`,
:class:`ResponseFit`) and the sharing of these fitted objects between a
proposal's reparameterisations and its group action across deep copies
(:func:`shared_deepcopy`, :func:`shared_state`).
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from ._geometry import greenwich_mean_sidereal_time

_TWO_PI = 2.0 * np.pi
#: Floor on ``1 - |g12/g11|^2``, the conditioning of the 2x2 solve.  It goes to
#: zero on the great circle in the detector plane, where ``F_x`` vanishes for
#: all three interferometers, ``Z`` is real and the model span collapses to one
#: complex dimension.  ``cos iota*`` tends to zero there continuously, so the
#: floor only stops the division blowing up on that measure-zero circle.
_MIN_CONDITION = 1e-9


#: Key of a deep-copy ``memo`` that asks the shared instances (the classes in
#: :data:`SHARED` and the group actions) for copies of their own.  Plain deep
#: copies share them -- one fit per proposal, read by its reparameterisations
#: and its group action -- but a proposal built as a copy of another (each
#: level of nessai's i-nessai ``LevelFlowProposal``) needs its own fits: a
#: shared fit refitted by a later level would change the density of every
#: earlier level.  The memo keeps the sharing among the copies.
INDEPENDENT_COPY = "nessai.independent_copy"


def shared_deepcopy(obj, memo):
    """``obj`` itself, or with :data:`INDEPENDENT_COPY` in ``memo`` a deep
    copy of it (registered in ``memo``, so the objects that share ``obj``
    share its copy)."""
    if not memo.get(INDEPENDENT_COPY):
        return obj
    new = obj.__class__.__new__(obj.__class__)
    memo[id(obj)] = new
    new.__dict__.update(deepcopy(obj.__dict__, memo))
    return new


def detector_frame_basis(plane_normal, azimuth_offset: float = 0.0):
    """Orthonormal Earth-fixed basis ``[e1, e2, e3]`` with ``e3`` the normal.

    Identical to :func:`nessai_gw.group_mixture._detector_frame_basis`;
    duplicated here to keep this a dependency-light leaf module.
    """
    e3 = np.asarray(plane_normal, dtype=float)
    e3 = e3 / np.linalg.norm(e3)
    e1 = np.array([0.0, 0.0, 1.0]) - e3[2] * e3
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    if azimuth_offset:
        c, s = np.cos(azimuth_offset), np.sin(azimuth_offset)
        e1, e2 = c * e1 + s * e2, -s * e1 + c * e2
    return np.stack([e1, e2, e3])


def ideal_triangle_tensors(plane_normal, azimuth_offset: float = 0.0):
    """Detector tensors of a perfect triangle with the given plane normal.

    Three arms at 0, 120 and 240 degrees in the plane; nested interferometer
    ``k`` uses arms ``k`` and ``k + 1``.  The three tensors sum to zero
    identically, which is what makes the null stream -- and hence the
    equivariance described in the module docstring -- exact.
    """
    e1, e2, _ = detector_frame_basis(plane_normal, azimuth_offset)
    arms = [np.cos(g) * e1 + np.sin(g) * e2 for g in np.radians([0.0, 120.0, 240.0])]
    return np.array([
        0.5 * (np.outer(arms[k], arms[k])
               - np.outer(arms[(k + 1) % 3], arms[(k + 1) % 3]))
        for k in range(3)
    ])


def _complex_response(tensors, ra, dec, gmst):
    """``Z = F_+ + i F_x`` at ``psi = 0``, shape ``(..., n_det)``.

    bilby's (Nishizawa et al. 2009) convention, in which the general-``psi``
    response is ``Z(psi) = exp(-2i psi) Z(0)``.
    """
    theta = 0.5 * np.pi - np.asarray(dec, dtype=float)
    phi = np.asarray(ra, dtype=float) - gmst
    theta, phi = np.broadcast_arrays(theta, phi)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    u = np.stack([cp * ct, ct * sp, -st], axis=-1)
    v = np.stack([-sp, cp, np.zeros_like(cp)], axis=-1)
    # psi = 0: m = -v, n = -u
    m, n = -v, -u
    ep = m[..., :, None] * m[..., None, :] - n[..., :, None] * n[..., None, :]
    ec = m[..., :, None] * n[..., None, :] + n[..., :, None] * m[..., None, :]
    fp = np.einsum('dij,...ij->...d', tensors, ep)
    fc = np.einsum('dij,...ij->...d', tensors, ec)
    return fp + 1j * fc


class PolarisationEllipse:
    """The inclination a sky position forces, given a fiducial signal.

    Parameters
    ----------
    plane_normal : array_like
        Unit normal to the detector plane in the Earth-fixed frame (e.g.
        :data:`nessai_gw.group_mixture.ET_EMR_PLANE_NORMAL`).
    reference_time : float
        Geocentric GPS time of the event.  Its GMST rotates between the
        equatorial and Earth-fixed frames.  The map is evaluated at this single
        instant -- the frozen limit -- which is also what the group action
        assumes.
    fiducial : mapping
        ``ra``, ``dec``, ``psi`` and ``theta_jn`` of a reference signal,
        typically the injection or the maximum-likelihood point.  Only the
        *direction* of the resulting response pattern matters, so no distance
        or amplitude calibration is needed.
    azimuth_offset : float, optional
        In-plane rotation of the detector frame, matching the group action's
        ``azimuth_offset``.  It cancels out of ``cos iota*`` (it only shifts
        ``psi``), and is accepted so the two can be configured identically.
    """

    def __deepcopy__(self, memo):
        # The fitted state (fiducial, lock slope, residual width) is shared:
        # the reparameterisation fits it and the group action reads it, and
        # nessai deep-copies reparameterisation specs
        # (nessai.reparameterisations.utils).  So a deep copy returns self,
        # unless it asks for independent copies (see INDEPENDENT_COPY).
        return shared_deepcopy(self, memo)

    def __init__(self, plane_normal, reference_time, fiducial,
                 azimuth_offset: float = 0.0):
        self.plane_normal = np.asarray(plane_normal, dtype=float)
        self.reference_time = float(reference_time)
        self.gmst = greenwich_mean_sidereal_time(self.reference_time)
        self.azimuth_offset = float(azimuth_offset)
        self.tensors = ideal_triangle_tensors(self.plane_normal, self.azimuth_offset)

        self.set_fiducial(fiducial)

    def set_fiducial(self, fiducial):
        """Rebuild the reference response :attr:`pattern` from ``fiducial``
        (``ra``, ``dec``, ``psi``, ``theta_jn``)."""
        missing = {"ra", "dec", "psi", "theta_jn"} - set(fiducial)
        if missing:
            raise ValueError(
                f"`fiducial` is missing {sorted(missing)}; it must give the sky "
                "position, polarisation angle and inclination of a reference signal."
            )
        self.fiducial = {k: float(fiducial[k]) for k in
                         ("ra", "dec", "psi", "theta_jn")}

        c = np.cos(self.fiducial["theta_jn"])
        z0 = _complex_response(
            self.tensors,
            np.array([self.fiducial["ra"]]),
            np.array([self.fiducial["dec"]]),
            self.gmst,
        )[0]
        e = np.exp(-2j * self.fiducial["psi"])
        #: The fiducial response pattern, up to an irrelevant complex scale.
        self.pattern = (1 + c) ** 2 / 4 * e * z0 + (1 - c) ** 2 / 4 * np.conj(e * z0)
        norm = np.abs(self.pattern).max()
        if norm == 0.0:
            raise ValueError("the fiducial signal has an identically zero response")
        self.pattern = self.pattern / norm

    # ------------------------------------------------------------------
    def coefficients(self, ra, dec):
        """The ``(alpha, beta)`` that best reproduce the fiducial pattern."""
        z = _complex_response(self.tensors, ra, dec, self.gmst)
        g11 = np.sum(np.abs(z) ** 2, axis=-1)
        g12 = np.sum(np.conj(z) ** 2, axis=-1)
        p1 = np.sum(np.conj(z) * self.pattern, axis=-1)
        p2 = np.sum(z * self.pattern, axis=-1)
        cond = np.maximum(1.0 - np.abs(g12 / g11) ** 2, _MIN_CONDITION)
        det = cond * g11 ** 2
        return (g11 * p1 - g12 * p2) / det, (-np.conj(g12) * p1 + g11 * p2) / det

    def cos_iota(self, ra, dec):
        """``cos iota*(n)``: the inclination the sky position forces."""
        alpha, beta = self.coefficients(ra, dec)
        ra_, rb = np.sqrt(np.abs(alpha)), np.sqrt(np.abs(beta))
        return (ra_ - rb) / (ra_ + rb)

    __call__ = cos_iota

    # ------------------------------------------------------------------
    # Heteroskedastic residual width.
    #
    # The residual ``cos theta_jn - cos iota*(n)`` is centred on zero but its
    # spread is tight where ``|cos iota*|`` is small (the plateau) and fans
    # out towards the eight face-on points, where ``cos iota*`` is a steep
    # function of ``n`` and a given sky spread maps to a wide
    # ``cos theta_jn`` spread.
    #
    # PolarisationEllipseReparameterisation with ``adaptive_width=True``
    # divides the residual by ``s(a)``, ``a = |cos iota*(n)|``, refitted from
    # the live points in its ``update`` as ``s(a) = sqrt(w0**2 + (w1 a)**2)``
    # and sampled onto the knots below.  The knots live on the shared
    # ellipse, so PrimeSpaceTriangularGroupAction, handed the same instance,
    # reads the current width when it reconstructs ``sign(cos theta_jn)`` for
    # ``delta_phase`` (hence :meth:`__deepcopy__`).
    #: Knots of the piecewise-linear width ``s(a)`` in ``a = |cos iota*(n)|``,
    #: linearly interpolated and clamped to the end knots outside the range.
    #: The default -- two knots at height 1 -- is a constant unit width, i.e.
    #: exactly the un-rescaled residual.
    width_knots_a = np.array([0.0, 1.0])
    width_knots_s = np.array([1.0, 1.0])

    #: Lock slope ``b``: the residual is taken about ``b cos iota*(n)``, so
    #: ``b = 1`` is the full lock and ``b = 0`` plain ``cos theta_jn``.  Fitted
    #: from the live points when ``fit_lock`` (see
    #: :meth:`PolarisationEllipseReparameterisation.update`), else 1.
    lock_slope = 1.0
    fit_lock = False

    def set_lock_slope(self, b):
        """Set :attr:`lock_slope`, clipped to ``[0, 1]``."""
        self.lock_slope = float(np.clip(b, 0.0, 1.0))

    def lock_centre(self, cos_iota):
        """``b cos iota*``: the centre the residual is taken about."""
        return self.lock_slope * cos_iota

    def set_width(self, knots_a, knots_s):
        """Set the knots of the width ``s(a)``.  ``knots_a`` must be sorted
        ascending; ``knots_s`` is floored at ``1e-4``."""
        a = np.asarray(knots_a, dtype=float)
        sv = np.maximum(np.asarray(knots_s, dtype=float), 1e-4)
        if a.ndim != 1 or a.shape != sv.shape or a.size < 2:
            raise ValueError("width knots must be two 1-D arrays of equal size")
        self.width_knots_a = a
        self.width_knots_s = sv

    def residual_width(self, abs_cos_iota):
        """``s(a)`` for numpy input (``np.interp``, so clamped past the knots)."""
        return np.interp(
            np.asarray(abs_cos_iota, dtype=float),
            self.width_knots_a, self.width_knots_s,
        )

    def residual_width_torch(self, abs_cos_iota):
        """:meth:`residual_width` for a torch tensor (linear interp + clamp)."""
        import torch

        ka = torch.as_tensor(
            self.width_knots_a, dtype=abs_cos_iota.dtype,
            device=abs_cos_iota.device,
        )
        ks = torch.as_tensor(
            self.width_knots_s, dtype=abs_cos_iota.dtype,
            device=abs_cos_iota.device,
        )
        a = torch.clamp(abs_cos_iota, float(ka[0]), float(ka[-1]))
        j = torch.clamp(torch.searchsorted(ka, a, right=True), 1, ka.numel() - 1)
        a0, a1 = ka[j - 1], ka[j]
        s0, s1 = ks[j - 1], ks[j]
        t = torch.where(a1 > a0, (a - a0) / (a1 - a0), torch.zeros_like(a))
        return s0 + t * (s1 - s0)

    # ------------------------------------------------------------------
    def cos_iota_torch(self, ra, sin_dec):
        """:meth:`cos_iota` for torch tensors, from ``ra`` and ``sin(dec)``.

        Used by :class:`nessai_gw.group_mixture.PrimeSpaceTriangularGroupAction`
        to recover ``sign(cos theta_jn)`` from the residual prime coordinate.
        """
        import torch

        alr, ali, ber, bei = self.coefficients_torch(ra, sin_dec)
        ma = torch.sqrt(torch.sqrt(alr * alr + ali * ali))
        mb = torch.sqrt(torch.sqrt(ber * ber + bei * bei))
        return (ma - mb) / (ma + mb)

    def coefficients_torch(self, ra, sin_dec):
        """:meth:`coefficients` for torch tensors, from ``ra`` and
        ``sin(dec)``, as real pairs ``(Re alpha, Im alpha, Re beta, Im beta)``."""
        import torch

        dtype = ra.dtype
        tensors = torch.as_tensor(self.tensors, dtype=dtype, device=ra.device)
        pattern = torch.as_tensor(
            np.stack([self.pattern.real, self.pattern.imag]),
            dtype=dtype, device=ra.device,
        )
        sd = torch.clamp(sin_dec, -1.0, 1.0)
        cd = torch.sqrt(torch.clamp(1.0 - sd * sd, min=0.0))
        phi = ra - self.gmst
        sp, cp = torch.sin(phi), torch.cos(phi)
        # theta = pi/2 - dec  =>  sin(theta) = cos(dec), cos(theta) = sin(dec)
        u = torch.stack([cp * sd, sd * sp, -cd], dim=-1)
        v = torch.stack([-sp, cp, torch.zeros_like(cp)], dim=-1)
        m, n = -v, -u
        ep = m[..., :, None] * m[..., None, :] - n[..., :, None] * n[..., None, :]
        ec = m[..., :, None] * n[..., None, :] + n[..., :, None] * m[..., None, :]
        fp = torch.einsum('dij,...ij->...d', tensors, ep)
        fc = torch.einsum('dij,...ij->...d', tensors, ec)

        # complex arithmetic written out in real pairs (torch.complex support in
        # older builds is patchy under autograd; nothing here needs gradients).
        zr, zi = fp, fc
        ar, ai = pattern[0], pattern[1]
        g11 = torch.sum(zr * zr + zi * zi, dim=-1)
        g12r = torch.sum(zr * zr - zi * zi, dim=-1)
        g12i = torch.sum(-2.0 * zr * zi, dim=-1)
        p1r = torch.sum(zr * ar + zi * ai, dim=-1)
        p1i = torch.sum(zr * ai - zi * ar, dim=-1)
        p2r = torch.sum(zr * ar - zi * ai, dim=-1)
        p2i = torch.sum(zr * ai + zi * ar, dim=-1)
        cond = torch.clamp(
            1.0 - (g12r * g12r + g12i * g12i) / (g11 * g11), min=_MIN_CONDITION
        )
        det = cond * g11 * g11
        alr = (g11 * p1r - (g12r * p2r - g12i * p2i)) / det
        ali = (g11 * p1i - (g12r * p2i + g12i * p2r)) / det
        ber = (-(g12r * p1r + g12i * p1i) + g11 * p2r) / det
        bei = (-(g12r * p1i - g12i * p1r) + g11 * p2i) / det
        return alr, ali, ber, bei


class SheetPhase:
    """The ``(psi, phase)`` a sky position predicts, for a residual coordinate.

    On the continuous sheet the polarisation and phase are functions of the
    sky (bilby's phase sign, ``s = -1``)::

        4 psi*(n)              = arg(beta*/alpha*),
        2 (psi*(n) + phase*(n)) = -arg(alpha*),

    with ``(alpha*, beta*)`` from :meth:`PolarisationEllipse.coefficients`.
    Both are defined only modulo the lattice generated by
    ``(psi, phase) -> (psi + pi/2, phase - pi/2)`` -- the polarisation/phase
    quarter turn of the triangle group -- and wind by one of its steps about
    each face-on sky point.  :meth:`predict` returns the principal values;
    they jump by a lattice step on a line from each vortex, so
    ``(psi - psi*, phase - phase*)`` jumps there by a group element, and the
    group's fundamental-domain cut on the residual picks an image that
    varies continuously with the point.

    ``offset_psi`` / ``offset_sum`` shift the prediction so the live
    points' residual sits in the middle of the canonical cell
    ``psi in [0, pi/2), psi + phase in [0, pi)`` rather than on its edge.
    :meth:`refit` sets them and the fiducial from the live points.

    One instance is shared by the reparameterisation and the prime-space
    group action (hence :meth:`__deepcopy__`).
    """

    def __init__(self, ellipse):
        self.ellipse = ellipse
        self.offset_psi = 0.0
        self.offset_sum = 0.0

    def __deepcopy__(self, memo):
        return shared_deepcopy(self, memo)

    @staticmethod
    def _angles(arg_alpha, arg_ratio):
        """``(psi*, psi* + phase*)`` from ``arg alpha*`` and ``arg beta*/alpha*``."""
        return 0.25 * arg_ratio, -0.5 * arg_alpha

    def predict(self, ra, dec):
        """``(psi*, phase*)`` at ``(ra, dec)``, offsets included (numpy)."""
        a, b = self.ellipse.coefficients(ra, dec)
        psi, total = self._angles(np.angle(a), np.angle(b / a))
        psi = psi + self.offset_psi
        return psi, total + self.offset_sum - psi

    def predict_torch(self, ra, sin_dec):
        """:meth:`predict` for torch tensors, from ``ra`` and ``sin(dec)``."""
        import torch

        alr, ali, ber, bei = self.ellipse.coefficients_torch(ra, sin_dec)
        arg_a = torch.atan2(ali, alr)
        # arg(beta / alpha) = arg(beta conj(alpha))
        arg_r = torch.atan2(bei * alr - ber * ali, ber * alr + bei * ali)
        psi, total = self._angles(arg_a, arg_r)
        psi = psi + self.offset_psi
        return psi, total + self.offset_sum - psi

    def refit(self, x):
        """Fiducial: the highest-likelihood point of ``x``; offsets: the
        residual's circular means (in the group-invariant ``4 psi`` and
        ``2 (psi + phase)``) moved to the canonical cell's centre
        ``psi = pi/4``, ``psi + phase = pi/2``."""
        if len(x) == 0:
            return
        names = x.dtype.names
        if "logL" in names and np.any(np.isfinite(x["logL"])):
            best = x[int(np.nanargmax(np.where(
                np.isfinite(x["logL"]), x["logL"], np.nan)))]
            self.ellipse.set_fiducial(
                {k: best[k] for k in ("ra", "dec", "psi", "theta_jn")})
        self.offset_psi = self.offset_sum = 0.0
        psi_s, phase_s = self.predict(x["ra"], x["dec"])
        r_psi = x["psi"] - psi_s
        r_sum = r_psi + x["phase"] - phase_s
        m_psi = np.angle(np.mean(np.exp(4j * r_psi)))
        m_sum = np.angle(np.mean(np.exp(2j * r_sum)))
        # the cell psi in [0, pi/2), psi + phase in [0, pi): its centre has
        # 4 psi = pi and 2 (psi + phase) = pi
        self.offset_psi = float((m_psi - np.pi) / 4.0)
        self.offset_sum = float((m_sum - np.pi) / 2.0)


def _complex_response_torch(tensors, ra, sin_dec, gmst):
    """:func:`_complex_response` for torch tensors, from ``ra`` and
    ``sin(dec)``: real and imaginary parts, each of shape ``(..., n_det)``."""
    import torch

    t = torch.as_tensor(tensors, dtype=ra.dtype)
    ct = torch.clamp(sin_dec, -1.0, 1.0)  # cos(theta) = sin(dec)
    st = torch.sqrt(torch.clamp(1.0 - ct * ct, min=0.0))
    phi = ra - gmst
    sp, cp = torch.sin(phi), torch.cos(phi)
    u = torch.stack([cp * ct, ct * sp, -st], dim=-1)
    v = torch.stack([-sp, cp, torch.zeros_like(cp)], dim=-1)
    m, n = -v, -u
    ep = m[..., :, None] * m[..., None, :] - n[..., :, None] * n[..., None, :]
    ec = m[..., :, None] * n[..., None, :] + n[..., :, None] * m[..., None, :]
    return (torch.einsum('dij,...ij->...d', t, ep),
            torch.einsum('dij,...ij->...d', t, ec))


class ObservedPhase:
    """The phase the detectors observe, for a residual coordinate.

    With ``a_k = F_+,k + i F_x,k`` of detector ``k`` at the point's ``psi``
    and ``c = cos theta_jn``, the (2, 2) response is (up to the waveform's
    own phase and ``e^{2i phase}``)

        Z_k = conj(a_k) (1 + c)^2 / 4 + a_k (1 - c)^2 / 4,

    and the data fix ``2 phase + arg Z_k`` at each detector.  The phase the
    network observes is

        h(n, theta_jn, psi) = 1/2 arg sum_k |Z_k| Z_k e^{-2 i s psi} e^{i delta_k},

    ``s = sign(c)``: ``e^{-2 i s psi}`` takes out the ``psi`` of the
    dominant helicity, so ``h`` is unchanged by the polarisation/phase quarter
    turn, and ``delta_k`` is a constant phase between sites (zero within a
    site).  As a :class:`SheetPhase` stand-in for
    :class:`~nessai_gw.reparameterisations.phase.SheetResidualReparameterisation`
    the prediction is

        psi* = offset_psi,
        phase* = (1 - s) psi - sign h + offset_sum - offset_psi,

    so the residual of ``psi + phase`` is ``phase + s psi + sign h`` minus a
    constant: ``delta_phase`` with the sky's (and the inclination's) share of
    the observed phase taken out, from the standard parameters alone.
    ``sign`` (the phase convention), whether it flips with ``s``
    (``hemisphere``: ``sign s h``) and ``delta_k`` are fitted by :meth:`refit`,
    which also moves the principal-value cut of ``h`` away from the points
    (``branch``).  Either way ``sign h`` is unchanged by the quarter turn.

    Parameters
    ----------
    tensors : array_like
        ``(n_det, 3, 3)`` Earth-fixed detector tensors.
    gmst : float
        Greenwich mean sidereal time (rad) the responses are evaluated at.
    sites : array_like of int, optional
        The site of each detector (default: one site).
    """

    #: the prediction depends on ``theta_jn`` and ``psi`` (:meth:`phase`)
    orientation_dependent = True

    def __init__(self, tensors, gmst, sites=None):
        self.tensors = np.asarray(tensors, dtype=float)
        self.gmst = float(gmst)
        n_det = len(self.tensors)
        self.sites = (np.zeros(n_det, dtype=int) if sites is None
                      else np.asarray(sites, dtype=int))
        self.site_phase = np.zeros(self.sites.max() + 1)
        self.sign = 1.0
        self.hemisphere = False
        self.branch = 0.0
        self.offset_psi = 0.0
        self.offset_sum = 0.0

    def __deepcopy__(self, memo):
        return shared_deepcopy(self, memo)

    def predict(self, ra, dec):
        """``(psi*, phase*)`` without the orientation-dependent part."""
        ra = np.asarray(ra, dtype=float)
        psi = np.full_like(ra, self.offset_psi)
        return psi, np.full_like(ra, self.offset_sum) - psi

    def predict_torch(self, ra, sin_dec):
        """:meth:`predict` for torch tensors."""
        import torch

        psi = torch.full_like(ra, self.offset_psi)
        return psi, torch.full_like(ra, self.offset_sum) - psi

    def _combined(self, w, cos_theta_jn, psi):
        """``sum_k |Z_k| Z_k e^{-2 i s psi} e^{i delta_k}`` (numpy)."""
        c = np.asarray(cos_theta_jn, dtype=float)[..., None]
        s = np.where(c >= 0, 1.0, -1.0)
        a = w * np.exp(-2j * np.asarray(psi, dtype=float))[..., None]
        z = np.conj(a) * (1 + c) ** 2 / 4 + a * (1 - c) ** 2 / 4
        g = np.abs(z) * z * np.exp(-2j * s * np.asarray(psi)[..., None])
        return np.sum(g * np.exp(1j * self.site_phase[self.sites]), axis=-1)

    def observed(self, ra, dec, cos_theta_jn, psi):
        """``h``, its principal-value cut at ``branch + pi`` (numpy)."""
        g = self._combined(_complex_response(self.tensors, ra, dec, self.gmst),
                           cos_theta_jn, psi)
        return 0.5 * np.angle(g * np.exp(-1j * self.branch)) + 0.5 * self.branch

    def term(self, ra, dec, cos_theta_jn, psi):
        """``sign h`` (``sign s h`` with ``hemisphere``): what
        :class:`~nessai_gw.reparameterisations.PolarisationPhaseReparameterisation`
        adds to ``delta_phase`` with ``observed`` (numpy)."""
        s = np.where(np.asarray(cos_theta_jn) >= 0, 1.0, -1.0)
        sign = self.sign * (s if getattr(self, "hemisphere", False) else 1.0)
        return sign * self.observed(ra, dec, cos_theta_jn, psi)

    def phase(self, ra, dec, cos_theta_jn, psi):
        """``phase*`` at the point (numpy)."""
        s = np.where(np.asarray(cos_theta_jn) >= 0, 1.0, -1.0)
        h = self.observed(ra, dec, cos_theta_jn, psi)
        sign = self.sign * (s if getattr(self, "hemisphere", False) else 1.0)
        return (1 - s) * psi - sign * h + self.offset_sum - self.offset_psi

    def phase_torch(self, ra, sin_dec, cos_theta_jn, psi):
        """:meth:`phase` for torch tensors, from ``ra`` and ``sin(dec)``."""
        import torch

        wr, wi = _complex_response_torch(self.tensors, ra, sin_dec, self.gmst)
        c = cos_theta_jn[..., None]
        s = torch.where(c >= 0, torch.ones_like(c), -torch.ones_like(c))
        p = psi[..., None]
        # a = w e^{-2 i psi}
        cr, ci = torch.cos(2 * p), torch.sin(2 * p)
        ar, ai = wr * cr + wi * ci, wi * cr - wr * ci
        kp, km = (1 + c) ** 2 / 4, (1 - c) ** 2 / 4
        zr, zi = (kp + km) * ar, (km - kp) * ai
        mod = torch.sqrt(zr * zr + zi * zi)
        # times e^{-2 i s psi + i delta_k - i branch}
        ang = (-2 * s * p + torch.as_tensor(self.site_phase[self.sites], dtype=ra.dtype)
               - self.branch)
        er, ei = torch.cos(ang), torch.sin(ang)
        gr = torch.sum(mod * (zr * er - zi * ei), dim=-1)
        gi = torch.sum(mod * (zr * ei + zi * er), dim=-1)
        h = 0.5 * torch.atan2(gi, gr) + 0.5 * self.branch
        s1 = s[..., 0]
        sign = self.sign * (s1 if getattr(self, "hemisphere", False) else 1.0)
        return (1 - s1) * psi - sign * h + self.offset_sum - self.offset_psi

    def refit(self, x, n_site_phase=72):
        """Fit ``sign``, the site phases and the cut of ``h`` to concentrate
        ``phase + s psi + sign h`` on ``x``, then centre the residuals in the
        canonical cell (``4 psi = pi``, ``2 (psi + phase) = pi``)."""
        if len(x) == 0:
            return
        c = np.cos(x["theta_jn"])
        s = np.where(c >= 0, 1.0, -1.0)
        w = _complex_response(self.tensors, x["ra"], x["dec"], self.gmst)
        self.site_phase = np.zeros_like(self.site_phase)
        self.branch = 0.0
        base = x["phase"] + s * x["psi"]
        n_sites = len(self.site_phase)
        grid = (np.linspace(0, 2 * np.pi, n_site_phase, endpoint=False)
                if n_sites > 1 else [0.0])
        best = None
        for d in grid:
            self.site_phase = np.zeros(n_sites)
            self.site_phase[1:] = d
            g = self._combined(w, c, x["psi"])
            h = 0.5 * np.angle(g)
            for hemisphere in (False, True):
                for sign in (1.0, -1.0):
                    k = sign * (s if hemisphere else 1.0)
                    r = np.abs(np.mean(np.exp(2j * (base + k * h))))
                    if best is None or r > best[0]:
                        best = (r, sign, hemisphere, d, g)
        _, self.sign, self.hemisphere, d, g = best
        self.site_phase = np.zeros(n_sites)
        self.site_phase[1:] = d
        self.branch = float(np.angle(np.mean(g / np.maximum(np.abs(g), 1e-300))))
        self.offset_psi = self.offset_sum = 0.0
        r_psi = x["psi"]
        r_sum = r_psi + x["phase"] - self.phase(x["ra"], x["dec"], c, x["psi"])
        m_psi = np.angle(np.mean(np.exp(4j * r_psi)))
        m_sum = np.angle(np.mean(np.exp(2j * r_sum)))
        self.offset_psi = float((m_psi - np.pi) / 4.0)
        self.offset_sum = float((m_sum - np.pi) / 2.0)


#: relative floor of the helicity fit's normal matrix (its trace times this
#: on the diagonal): finite where the two helicities' responses are parallel
_GRAM_FLOOR = 1e-6


class ResponseFit:
    """Residual (psi, phase) predictions from the network's helicity fit.

    In the dominant mode, at frozen detectors, detector ``k`` sees

        D_k = conj(a_k(n)) alpha_R + a_k(n) alpha_L,
        alpha_R = c_+ e^{2i(phase + psi)} / d,  alpha_L = c_- e^{2i(phase - psi)} / d,

    ``a_k = F_+,k + i F_x,k`` at ``psi = 0`` and ``c_+- = (1 +- cos theta_jn)^2 / 4``:
    the orientation is the pair of helicity amplitudes ``v = (alpha_R,
    alpha_L)`` and ``A(n) = [conj a(n), a(n)]`` the network's response to
    them.  For a reference data vector ``D`` (the response at the fiducial
    point, the best live point at the last :meth:`refit`) the profile fit at
    a sky is

        v*(n) = (A^H A)^{-1} A^H D,

    whose angles predict ``4 psi*(n) = arg alpha_R* - arg alpha_L*``,
    ``2 (phase + psi)* = arg alpha_R*``, ``2 (phase - psi)* = arg alpha_L*``;
    at the point's own ``(n, theta_jn, psi)`` the phase alone is best fitted
    by ``2 phase* = arg sum_k conj(Z_k) D_k`` (``Z_k`` the response without
    the phase).  The residual coordinates subtract, in the order
    ``n -> psi -> phase``,

    * ``psi_mode = "sky"``: ``psi*(n)``; ``"none"``: a constant;
    * ``phase_mode = "sky"``: ``m = 1/2 arg alpha_s*(n)`` from ``delta_phase =
      phase + s psi`` (``s = sign(cos theta_jn)``, ``alpha_+ = alpha_R``,
      ``alpha_- = alpha_L``); ``"conditional"``: ``m = 1/2 arg(G e^{2 i s
      psi})``, ``G = sum_k conj(Z_k) D_k``, the conditional fit given the
      point's ``theta_jn`` and ``psi``.

    Both ``m`` are unchanged by the polarisation/phase quarter turn and
    ``psi*`` depends on the sky alone, so on a network whose group acts on
    ``(psi, phase)`` alone the residuals are shifts of ``psi`` and
    ``delta_phase`` (:meth:`psi_star`, :meth:`term`); as a :class:`SheetPhase`
    stand-in (:meth:`predict`, :meth:`phase`, their torch versions) they go
    through the triangle's residual path.  The principal-value cuts of
    ``psi*`` and ``m`` are moved away from the points by :meth:`refit`.
    :class:`ObservedPhase` is the same construction with ``D`` replaced by a
    surrogate built from the point itself (``|Z_k| e^{i delta_k}``) and no
    ``psi`` shift.  The fit is unweighted (detectors of one noise curve).

    Parameters
    ----------
    tensors : array_like
        ``(n_det, 3, 3)`` Earth-fixed detector tensors.
    gmst : float
        Greenwich mean sidereal time (rad) the responses are evaluated at.
    psi_mode : {"sky", "none"}
    phase_mode : {"sky", "conditional"}
    """

    orientation_dependent = True

    def __init__(self, tensors, gmst, psi_mode="sky", phase_mode="sky"):
        if psi_mode not in ("sky", "none") or phase_mode not in ("sky", "conditional"):
            raise ValueError(f"psi_mode {psi_mode!r} / phase_mode {phase_mode!r}")
        self.tensors = np.asarray(tensors, dtype=float)
        self.gmst = float(gmst)
        self.psi_mode, self.phase_mode = psi_mode, phase_mode
        #: the reference data vector D (n_det,), complex; None before refit
        self.data = None
        self.branch_psi = 0.0
        self.branch = 0.0
        self.offset_psi = 0.0
        self.offset_sum = 0.0

    def __deepcopy__(self, memo):
        return shared_deepcopy(self, memo)

    # -- the fit (numpy) --------------------------------------------------
    def _w(self, ra, dec):
        return _complex_response(self.tensors, ra, dec, self.gmst)

    @staticmethod
    def _z(w, cos_theta_jn, psi):
        """``Z_k``: the response without the phase, ``(..., n_det)``."""
        c = np.asarray(cos_theta_jn, dtype=float)[..., None]
        a = w * np.exp(-2j * np.asarray(psi, dtype=float))[..., None]
        return np.conj(a) * (1 + c) ** 2 / 4 + a * (1 - c) ** 2 / 4

    def _helicities(self, w):
        """``(alpha_R*, alpha_L*)`` of the profile fit at each sky."""
        a = np.stack([np.conj(w), w], axis=-1)                   # (N, K, 2)
        gram = np.einsum("nki,nkj->nij", np.conj(a), a)
        # singular where the two helicities' responses are parallel (the
        # triangle's plane, the 2L sky where Z_1 conj(Z_2) is real): floored,
        # as the determinant in PolarisationEllipse.coefficients
        gram = gram + _GRAM_FLOOR * np.trace(gram, axis1=-2, axis2=-1).real[:, None, None] * np.eye(2)
        rhs = np.einsum("nki,k->ni", np.conj(a), self.data)
        v = np.linalg.solve(gram, rhs[..., None])[..., 0]
        return v[:, 0], v[:, 1]

    def _psi_raw(self, ar, al):
        return 0.25 * np.angle(ar * np.conj(al) * np.exp(-1j * self.branch_psi)) \
            + 0.25 * self.branch_psi

    def _m_raw(self, w, cos_theta_jn, psi):
        """``2 m`` as a complex phase factor (before the cut)."""
        s = np.where(np.asarray(cos_theta_jn) >= 0, 1.0, -1.0)
        if self.phase_mode == "sky":
            ar, al = self._helicities(w)
            return np.where(s > 0, ar, al)
        g = np.sum(np.conj(self._z(w, cos_theta_jn, psi)) * self.data, axis=-1)
        return g * np.exp(2j * s * np.asarray(psi))

    def psi_star(self, ra, dec):
        """``psi*(n)`` (0 with ``psi_mode = "none"``), numpy."""
        if self.psi_mode == "none" or self.data is None:
            return np.zeros(np.shape(ra))
        return self._psi_raw(*self._helicities(self._w(ra, dec)))

    def m(self, ra, dec, cos_theta_jn, psi):
        """The prediction ``m`` of ``delta_phase`` (numpy)."""
        if self.data is None:
            return np.zeros(np.shape(ra))
        z = self._m_raw(self._w(ra, dec), cos_theta_jn, psi)
        return 0.5 * np.angle(z * np.exp(-1j * self.branch)) + 0.5 * self.branch

    def term(self, ra, dec, cos_theta_jn, psi):
        """What the network's ``delta_phase`` adds: ``-m``."""
        return -self.m(ra, dec, cos_theta_jn, psi)

    # -- the triangle's residual path ---------------------------------------
    def predict(self, ra, dec):
        """``(psi*, phase*)`` without the orientation-dependent part."""
        psi = self.psi_star(ra, dec) + self.offset_psi
        return psi, self.offset_sum - psi

    def phase(self, ra, dec, cos_theta_jn, psi):
        """``phase*`` with the residual of ``psi + phase`` equal to
        ``delta_phase - m`` minus a constant (numpy)."""
        s = np.where(np.asarray(cos_theta_jn) >= 0, 1.0, -1.0)
        return ((1 - s) * psi - self.psi_star(ra, dec)
                + self.m(ra, dec, cos_theta_jn, psi)
                + self.offset_sum - self.offset_psi)

    def _torch_parts(self, ra, sin_dec):
        import torch

        wr, wi = _complex_response_torch(self.tensors, ra, sin_dec, self.gmst)
        return torch.complex(wr, wi)

    def _helicities_torch(self, w):
        import torch

        # in double precision: in single the floor is below the rounding
        dtype = w.dtype
        w = w.to(torch.complex128)
        a = torch.stack([torch.conj(w), w], dim=-1)
        data = torch.as_tensor(self.data, dtype=a.dtype)
        gram = torch.einsum("nki,nkj->nij", torch.conj(a), a)
        trace = torch.diagonal(gram, dim1=-2, dim2=-1).sum(-1).real
        gram = gram + _GRAM_FLOOR * trace[:, None, None] * torch.eye(2, dtype=gram.dtype)
        rhs = torch.einsum("nki,k->ni", torch.conj(a), data)
        # the 2 x 2 systems in closed form (batched LAPACK solves of 2 x 2
        # systems cost many times more)
        g00, g01 = gram[:, 0, 0], gram[:, 0, 1]
        g10, g11 = gram[:, 1, 0], gram[:, 1, 1]
        det = g00 * g11 - g01 * g10
        v0 = (g11 * rhs[:, 0] - g01 * rhs[:, 1]) / det
        v1 = (g00 * rhs[:, 1] - g10 * rhs[:, 0]) / det
        return v0.to(dtype), v1.to(dtype)

    def _psi_star_from(self, ar, al):
        import torch

        z = ar * torch.conj(al) * np.exp(-1j * self.branch_psi)
        return 0.25 * torch.angle(z) + 0.25 * self.branch_psi

    def _psi_star_torch(self, w):
        import torch

        if self.psi_mode == "none" or self.data is None:
            return torch.zeros(w.shape[0], dtype=w.real.dtype)
        return self._psi_star_from(*self._helicities_torch(w))

    def sky_state_torch(self, ra, sin_dec):
        """What :meth:`predict_torch` and :meth:`phase_torch` share at a
        sky, computed once: the responses, the helicity fit (if used) and
        ``psi*`` (pass it to both as ``state``)."""
        import torch

        w = self._torch_parts(ra, sin_dec)
        hel = None
        if self.data is not None and (self.phase_mode == "sky" or self.psi_mode != "none"):
            hel = self._helicities_torch(w)
        if self.psi_mode == "none" or self.data is None:
            psi_star = torch.zeros(w.shape[0], dtype=w.real.dtype)
        else:
            psi_star = self._psi_star_from(*hel)
        return w, hel, psi_star

    def predict_torch(self, ra, sin_dec, state=None):
        """:meth:`predict` for torch tensors (``state``: see :meth:`phase_torch`)."""
        if state is None:
            psi = self._psi_star_torch(self._torch_parts(ra, sin_dec))
        else:
            psi = state[2]
        psi = psi + self.offset_psi
        return psi, self.offset_sum - psi

    def phase_torch(self, ra, sin_dec, cos_theta_jn, psi, state=None):
        """:meth:`phase` for torch tensors, from ``ra`` and ``sin(dec)``
        (``state``: :meth:`sky_state_torch` at that sky; else computed)."""
        import torch

        w, hel, psi_star = state if state is not None else self.sky_state_torch(ra, sin_dec)
        s = torch.where(cos_theta_jn >= 0, torch.ones_like(psi), -torch.ones_like(psi))
        if self.data is None:
            m = torch.zeros_like(psi)
        else:
            if self.phase_mode == "sky":
                ar, al = hel
                z = torch.where(s > 0, ar, al)
            else:
                c = cos_theta_jn[..., None]
                a = w * torch.exp(-2j * psi.to(w.dtype))[..., None]
                zk = torch.conj(a) * (1 + c) ** 2 / 4 + a * (1 - c) ** 2 / 4
                data = torch.as_tensor(self.data, dtype=zk.dtype)
                g = torch.sum(torch.conj(zk) * data, dim=-1)
                z = g * torch.exp(2j * (s * psi).to(g.dtype))
            m = 0.5 * torch.angle(z * np.exp(-1j * self.branch)) + 0.5 * self.branch
        return ((1 - s) * psi - psi_star + m
                + self.offset_sum - self.offset_psi)

    # -- refit ------------------------------------------------------------
    def set_fiducial(self, point):
        """The reference data vector: the response at ``point`` (a mapping
        with ra, dec, theta_jn, psi, phase)."""
        w = self._w(np.atleast_1d(point["ra"]), np.atleast_1d(point["dec"]))
        z = self._z(w, np.atleast_1d(np.cos(point["theta_jn"])),
                    np.atleast_1d(point["psi"]))[0]
        self.data = z * np.exp(2j * float(point["phase"]))

    def refit(self, x):
        """Fiducial: the highest-likelihood point of ``x``; cuts: the circular
        means of ``4 psi*`` and ``2 m`` over ``x``; offsets: the residuals'
        circular means moved to the canonical cell's centre."""
        if len(x) == 0:
            return
        names = x.dtype.names
        logl = x["logL"] if "logL" in names else np.zeros(len(x))
        i = int(np.nanargmax(np.where(np.isfinite(logl), logl, -np.inf))) \
            if np.any(np.isfinite(logl)) else 0
        self.set_fiducial({k: x[k][i] for k in ("ra", "dec", "theta_jn", "psi", "phase")})
        w = self._w(x["ra"], x["dec"])
        c = np.cos(x["theta_jn"])
        self.branch_psi = self.branch = 0.0
        if self.psi_mode == "sky":
            ar, al = self._helicities(w)
            z = ar * np.conj(al)
            self.branch_psi = float(np.angle(np.mean(z / np.maximum(np.abs(z), 1e-300))))
        z = self._m_raw(w, c, x["psi"])
        self.branch = float(np.angle(np.mean(z / np.maximum(np.abs(z), 1e-300))))
        self.offset_psi = self.offset_sum = 0.0
        psi_s, _ = self.predict(x["ra"], x["dec"])
        r_psi = x["psi"] - psi_s
        r_sum = r_psi + x["phase"] - self.phase(x["ra"], x["dec"], c, x["psi"])
        self.offset_psi = float((np.angle(np.mean(np.exp(4j * r_psi))) - np.pi) / 4.0)
        self.offset_sum = float((np.angle(np.mean(np.exp(2j * r_sum))) - np.pi) / 2.0)


#: The classes whose instances are shared (a deep copy is the instance).
SHARED = (PolarisationEllipse, SheetPhase, ObservedPhase, ResponseFit)


def shared_state(holders):
    """Snapshot of the shared instances reachable from the attributes of
    ``holders``: a list of ``(instance, deep copy of its attributes)``.

    A deep copy of a holder returns the shared instances themselves, so it
    does not keep their state against a later refit; this does, for
    :func:`restore_shared_state`."""
    found, stack = {}, list(holders)
    while stack:
        for v in vars(stack.pop()).values():
            if isinstance(v, SHARED) and id(v) not in found:
                found[id(v)] = (v, {k: deepcopy(a) for k, a in vars(v).items()})
                stack.append(v)
    return list(found.values())


def restore_shared_state(state):
    """Put back the attributes kept by :func:`shared_state`."""
    for obj, attrs in state:
        obj.__dict__.clear()
        obj.__dict__.update(attrs)
