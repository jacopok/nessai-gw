"""The arrival time at a frequency, for any frequency-domain waveform.

A waveform's time parameter is usually its merger's (or whatever its own
``t = 0`` is): the worst-determined time of a signal, which moves with the
masses, spins and tides.  The time at which the 22 mode passes a frequency
:math:`f_0` in the sensitive band is the best-determined one.  This module
moves any frequency-domain waveform's time origin there, as mlgw_bns'
``time_reference_frequency_hz`` does for its surrogate:

.. math::
    t_{22}(f) = -\\frac{1}{2\\pi}\\frac{\\mathrm{d}\\phi_{22}}{\\mathrm{d}f},

the time at which the 22 mode emits :math:`f`, from the tangent to its
phase at :math:`f_0`, slope :math:`s = \\phi_{22}'(f_0)`.  Multiplying the
waveform by :math:`e^{-i s f}` moves it in time so that the 22 mode passes
:math:`f_0` at ``t = 0``; with an ``offset`` (s), at ``t = -offset``, so that
the time parameter stays near the merger's (``offset`` the fiducial's time
from :math:`f_0` to its merger) and segments and priors need not move.

This is a time translation, the same for every mode, so it is exact for
waveforms with higher modes and precession given as polarisations alone.
The phase parameter keeps the waveform's own meaning: for the LALSuite
approximants the orbital phase at their ``reference_frequency``, which can
be set to :math:`f_0` as well.  mlgw_bns also rotates the orbital phase so
that :math:`\\phi_{22}(f_0) = 0` (every mode by :math:`m/2` times the 22's
rotation); that needs the modes one by one (:func:`apply_tangent` with
``m``).  From the 22 mode's phase alone the orbital phase is known only up
to :math:`\\pi`, which flips the odd-:math:`m` modes: such a rotation is
continuous in the parameters only for a source whose own phase is (as
mlgw_bns', whose surrogate phase is unwrapped).

Use with the ``pn_reference_frequency`` of
:class:`~nessai_gw.reparameterisations.time.DetectorCenterTimeReparameterisation`
(``time_pn_reference_frequency`` of the group proposals): the sampled time is
then exact at :math:`f_0`, and only the step to the adaptive frequency is
post-Newtonian.

Pure numpy; :func:`time_referenced_source_model` wraps a bilby source model,
and :func:`lal_h22_model` evaluates the 22 mode of a LALSuite approximant
with bilby (both imported only when used).
"""
import inspect
from collections import namedtuple

import numpy as np

from .reparameterisations.time import pn_time_to_merger

#: ``slope`` (rad / Hz) and ``phase`` (rad, modulo 2 pi) of the 22 mode's
#: phase at the reference frequency
Tangent = namedtuple("Tangent", ["slope", "phase"])

#: rad: the 22 mode's phase step between neighbouring stencil points,
#: from the 2PN time (a factor ~10 to spare before a step wraps)
STEP_PHASE = 0.25
#: the stencil's points on either side of the reference frequency
HALF_POINTS = 4
#: the stencil's largest step relative to the reference frequency
MAX_RELATIVE_STEP = 2.5e-4
#: s: the shortest time the stencil is made for
MIN_TIME_SCALE = 1e-3
#: the waveform arguments of :func:`time_referenced_source_model` (bilby_xG's
#: mlgw_bns sources' names)
TIME_REFERENCE_ARGUMENTS = ("time_reference_frequency", "time_reference_offset")


def stencil(reference_frequency, time_scale, half_points=HALF_POINTS,
            step_phase=STEP_PHASE, max_relative_step=MAX_RELATIVE_STEP):
    """Frequencies (Hz) about ``reference_frequency``, ``2 half_points + 1``
    of them, the centre one ``reference_frequency`` itself, spaced so that
    the 22 mode's phase moves by about ``step_phase`` between neighbours if
    it passes them ``time_scale`` (s) before its ``t = 0``.  Broadcasts:
    shape ``(..., 2 half_points + 1)``."""
    f0 = np.asarray(reference_frequency, dtype=float)
    tau = np.maximum(np.abs(np.asarray(time_scale, dtype=float)), MIN_TIME_SCALE)
    step = np.minimum(step_phase / (2 * np.pi * tau), max_relative_step * f0)
    k = np.arange(-half_points, half_points + 1)
    return f0[..., None] + step[..., None] * k


def tangent_22(h22, reference_frequency, time_scale, half_points=HALF_POINTS,
               step_phase=STEP_PHASE, max_relative_step=MAX_RELATIVE_STEP):
    """The tangent to the 22 mode's phase at ``reference_frequency`` (Hz).

    ``h22(frequencies)`` gives the 22 mode, or anything whose phase is its
    phase plus a constant (the plus polarisation of a waveform with the 22
    mode alone: the inclination's factor ``(1 + cos^2 iota) / 2`` never
    vanishes), complex, the shape of ``frequencies`` (``(..., n)``: a batch
    if the leading shape of ``reference_frequency`` and ``time_scale`` is
    one).  ``time_scale`` (s): about the time from the 22 mode passing
    ``reference_frequency`` to the waveform's ``t = 0``, for the stencil
    (:func:`stencil`; the 2PN time to merger is close enough, see
    :func:`pn_time_scale`).

    A quartic fit to the unwrapped phase on the stencil (which the step
    keeps from wrapping), its derivative at the centre: the slope to
    ~1e-10 of itself for a smooth phase.  Returns a :data:`Tangent`; the
    time at which the 22 mode passes ``reference_frequency`` is
    ``-slope / 2 pi`` (:func:`time_at`).  The Fourier convention is the
    waveform's own: :func:`apply_tangent` undoes the slope in it.
    """
    f = stencil(reference_frequency, time_scale, half_points, step_phase,
                max_relative_step)
    h = np.asarray(h22(f))
    if h.shape != f.shape:
        raise ValueError(f"h22 gave shape {h.shape} on frequencies of shape {f.shape}")
    if not np.all(np.isfinite(h)) or np.any(h == 0):
        raise ValueError("the 22 mode vanishes or is not finite about the "
                         "reference frequency")
    phase = np.unwrap(np.angle(h), axis=-1)
    centre = phase[..., half_points]
    x = np.arange(-half_points, half_points + 1) / half_points
    # rows as columns: polyfit fits every column at once
    y = (phase - centre[..., None]).reshape(-1, x.size).T
    c = np.polynomial.polynomial.polyfit(x, y, min(4, x.size - 1))
    step = (f[..., 1] - f[..., 0]).reshape(-1)
    slope = (c[1] / (half_points * step)).reshape(centre.shape)
    at_f0 = centre + c[0].reshape(centre.shape)
    return Tangent(slope, np.angle(np.exp(1j * at_f0)))


def time_at(tangent):
    """s: when the 22 mode passes the tangent's frequency, relative to the
    waveform's ``t = 0`` (negative before it)."""
    return -np.asarray(tangent.slope) / (2 * np.pi)


def apply_tangent(h, frequencies, tangent, offset=0.0, reference_frequency=None,
                  m=None):
    """``h`` (complex, the frequencies on its last axis) with its time origin
    where the 22 mode passes the tangent's frequency, plus ``offset`` (s):
    there it then passes at ``t = -offset``.

    ``m=None``: a time translation alone, ``h e^{-i s f + 2 pi i f offset}``,
    for polarisations (all modes alike).  ``m``: ``h`` is the mode of that
    azimuthal number, and the orbital phase is also rotated so that the 22
    mode's phase is zero at ``reference_frequency`` with ``offset = 0``,
    every mode by ``m / 2`` times the 22's rotation (mlgw_bns'
    ``time_reference_frequency_hz``): ``h e^{-i(s f + (m/2) c)}``, ``c =
    phi_22(f_0) - s f_0``.  The tangent's phase is modulo 2 pi: see the
    module's note on odd ``m``.
    """
    f = np.asarray(frequencies, dtype=float)
    slope = np.asarray(tangent.slope, dtype=float)[..., None]
    phase = -slope * f + 2 * np.pi * offset * f
    if m is not None:
        if reference_frequency is None:
            raise ValueError("m needs reference_frequency")
        f0 = np.asarray(reference_frequency, dtype=float)[..., None]
        intercept = np.asarray(tangent.phase, dtype=float)[..., None] - slope * f0
        phase = phase - m / 2 * intercept
    return np.asarray(h) * np.exp(1j * phase)


def pn_time_scale(mass_1, mass_2, chi_1=0.0, chi_2=0.0, reference_frequency=100.0):
    """s: the 2PN time to merger (:func:`pn_time_to_merger`) from
    ``reference_frequency``, the masses (solar, the observed frame's, any
    order) and aligned spins, for :func:`tangent_22`'s ``time_scale``."""
    m1, m2 = np.maximum(mass_1, mass_2), np.minimum(mass_1, mass_2)
    swap = np.asarray(mass_2) > np.asarray(mass_1)
    chi_1, chi_2 = np.where(swap, chi_2, chi_1), np.where(swap, chi_1, chi_2)
    q = m2 / m1
    chirp_mass = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    return pn_time_to_merger(chirp_mass, q, chi_1, chi_2, reference_frequency)


def _aligned_spins(parameters):
    """(chi_1, chi_2): the aligned spins, or the components along L."""
    out = []
    for i in (1, 2):
        if f"chi{i}z" in parameters:  # bilby_xG's mlgw_bns arguments
            out.append(float(parameters[f"chi{i}z"]))
        elif f"chi_{i}" in parameters:
            out.append(float(parameters[f"chi_{i}"]))
        elif f"a_{i}" in parameters:
            out.append(float(parameters[f"a_{i}"]) * np.cos(float(parameters.get(f"tilt_{i}", 0.0))))
        else:
            out.append(0.0)
    return out


def lal_h22_model(frequencies, **parameters):
    """The 22 mode of a LALSuite approximant on ``frequencies``, through
    bilby: the plus polarisation of its frequency-sequence source
    (``binary_neutron_star_frequency_sequence`` with tides,
    ``binary_black_hole_frequency_sequence`` without) with ``mode_array =
    [[2, 2]]``, ``parameters`` bilby's (the source model's arguments and
    waveform arguments).  An approximant with the 22 mode alone ignores
    ``mode_array``.  For precessing approximants the 22 modes in the
    co-precessing frame, twisted up: the tangent then includes the
    precession's modulation of the phase, smooth in the parameters."""
    from bilby.gw import source

    kwargs = dict(parameters)
    for key in ("frequency_bin_edges", "minimum_frequency", "maximum_frequency",
                "fiducial", "time_to_merger", *TIME_REFERENCE_ARGUMENTS):
        kwargs.pop(key, None)
    kwargs["frequencies"] = np.asarray(frequencies, dtype=float)
    kwargs["mode_array"] = [[2, 2]]
    for key in ("a_1", "tilt_1", "phi_12", "a_2", "tilt_2", "phi_jl"):
        kwargs.setdefault(key, 0.0)
    if "lambda_1" in kwargs or "lambda_2" in kwargs:
        kwargs.setdefault("lambda_1", 0.0)
        kwargs.setdefault("lambda_2", 0.0)
        model = source.binary_neutron_star_frequency_sequence
    else:
        model = source.binary_black_hole_frequency_sequence
    out = model(kwargs["frequencies"], **kwargs)
    if out is None:
        raise ValueError("the 22 mode could not be generated (waveform error)")
    return np.asarray(out["plus"])


def time_referenced_source_model(source_model, h22_model=lal_h22_model, module=None,
                                 name=None):
    """``source_model`` (a bilby frequency-domain source model) with the
    waveform arguments ``time_reference_frequency`` (Hz) and
    ``time_reference_offset`` (s, default 0), as bilby_xG's mlgw_bns
    sources: ``geocent_time`` is then the time at which the 22 mode passes
    ``time_reference_frequency``, plus ``time_reference_offset``.  Without
    ``time_reference_frequency``, ``source_model`` unchanged.

    ``h22_model(frequencies, **parameters)``: the 22 mode at the source
    model's ``parameters`` (its arguments and waveform arguments), on any
    ``frequencies`` (:func:`lal_h22_model`: the LALSuite approximants).  It
    is called on 9 frequencies about ``time_reference_frequency`` at every
    evaluation, the stencil from the 2PN time (:func:`pn_time_scale`).

    The output, polarisations ``{"plus", "cross"}`` or per mode ``{"l,m":
    {"plus", "cross"}}``, is moved in time (:func:`apply_tangent`, ``m =
    None``: a translation; the phase parameter keeps the source's meaning).
    For an injection to stay the same signal, give the run
    ``time_reference_offset = time_reference_offset_at(...)`` of the
    injection: its shift is then zero.  A ``"time_to_merger"`` entry (s
    before ``geocent_time``, bilby_xG's) moves with the time.  The returned
    function has ``source_model``'s signature (bilby infers the parameters
    from it).

    The frequencies of the output are those of ``frequency_bin_edges`` (a
    waveform argument) if the output has their length (bilby_xG's sources,
    and the relative-binning ones away from their fiducial), else the first
    argument's.

    ``module``, ``name``: where the returned function is assigned (``name``
    in the module ``module``), for it to pickle by reference, as a
    likelihood holding its waveform generator does.
    """
    signature = inspect.signature(source_model)

    def model(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        parameters = dict(bound.arguments)
        extra = parameters.pop(
            next((n for n, p in signature.parameters.items()
                  if p.kind is inspect.Parameter.VAR_KEYWORD), "kwargs"), {})
        # the time reference is this wrapper's: not passed on (a source with
        # its own, as bilby_xG's mlgw_bns, would apply it again)
        frequency = extra.pop("time_reference_frequency", None)
        offset = float(extra.pop("time_reference_offset", None) or 0.0)
        kwargs = {k: v for k, v in kwargs.items() if k not in TIME_REFERENCE_ARGUMENTS}
        out = source_model(*args, **kwargs)
        if frequency is None:
            if offset:
                raise ValueError("time_reference_offset needs time_reference_frequency")
            return out
        if out is None:
            return out
        frequencies = _output_frequencies(
            out, parameters.pop(next(iter(signature.parameters))),
            extra.get("frequency_bin_edges"))
        tangent = _tangent(h22_model, float(frequency), parameters | extra)
        return _shift(out, frequencies, tangent, offset)

    model.__signature__ = signature
    model.__name__ = name or getattr(source_model, "__name__", "model") + "_time_referenced"
    model.__qualname__ = model.__name__
    if module is not None:
        model.__module__ = module
    model.__doc__ = (f"{model.__name__}: time_referenced_source_model of "
                     f"{getattr(source_model, '__name__', source_model)}.")
    model.__wrapped_source_model__ = source_model
    return model


def _component_masses(parameters):
    """(mass_1, mass_2), solar: bilby's, or from chirp_mass and mass_ratio,
    or from bilby_xG's mlgw_bns arguments (M, q)"""
    if "mass_1" in parameters and "mass_2" in parameters:
        return float(parameters["mass_1"]), float(parameters["mass_2"])
    if "chirp_mass" in parameters and "mass_ratio" in parameters:
        q = float(parameters["mass_ratio"])
        total = float(parameters["chirp_mass"]) * (q / (1 + q) ** 2) ** -0.6
    elif "M" in parameters and "q" in parameters:
        total, q = float(parameters["M"]), float(parameters["q"])
    else:
        raise KeyError("the masses: mass_1 and mass_2, chirp_mass and mass_ratio, or M and q")
    q = min(q, 1 / q)
    return total / (1 + q), total * q / (1 + q)


def _tangent(h22_model, frequency, parameters):
    spins = _aligned_spins(parameters)
    tau = pn_time_scale(*_component_masses(parameters), *spins,
                        reference_frequency=frequency)
    return tangent_22(lambda f: h22_model(f, **parameters), frequency, tau)


def _polarisation(out):
    """one polarisation array of ``out`` (polarisations or per mode)"""
    if "plus" in out:
        return out["plus"]
    return _polarisation(next(v for v in out.values() if isinstance(v, dict)))


def _output_frequencies(out, frequency_array, bin_edges):
    n = np.shape(_polarisation(out))[-1]
    for candidate in (bin_edges, frequency_array):
        if candidate is not None and np.shape(candidate)[-1] == n:
            return np.asarray(candidate, dtype=float)
    raise ValueError(f"the source gave {n} frequencies, neither frequency_array's "
                     "nor frequency_bin_edges' number")


def _shift(out, frequencies, tangent, offset):
    if "plus" in out:
        moved = {}
        for key, value in out.items():
            if key in ("plus", "cross"):
                moved[key] = apply_tangent(value, frequencies, tangent, offset)
            elif key == "time_to_merger":
                # t(f) -> t(f) + dt, dt = -offset - t22(f0): the 22 then
                # passes f0 at -offset (time_to_merger = -t)
                moved[key] = np.asarray(value) + offset + time_at(tangent)
            else:
                moved[key] = value
        return moved
    return {mode: (_shift(v, frequencies, tangent, offset) if isinstance(v, dict) else v)
            for mode, v in out.items()}


def time_reference_offset_at(h22_model, frequency, parameters):
    """s: the time from the 22 mode passing ``frequency`` to the waveform's
    ``t = 0`` at ``parameters`` (bilby's, with ``mass_1``, ``mass_2``):
    ``time_reference_offset`` of :func:`time_referenced_source_model` for
    which the waveform at ``parameters`` (the injection) is unchanged."""
    return float(-time_at(_tangent(h22_model, float(frequency), dict(parameters))))
