"""Detector geometries in which the folds are exact.

Real sites break some folds even in the long-wavelength limit with a fixed
Earth: the three channels of a triangle on the curved Earth have slightly
different planes and vertices (``b1`` and ``E`` then hold to ~1e-3), and two
separated L-shaped detectors are not coplanar (``b2`` fails at O(1)).  These
helpers return the parameters of bilby ``Interferometer`` s (``latitude``,
``longitude``, ``elevation``, ``xarm_azimuth``, ``yarm_azimuth`` in degrees
and metres, ``xarm_tilt``, ``yarm_tilt`` in radians) for the idealised
versions:

* :func:`ideal_triangle`: three channels at one vertex, in its tangent plane,
  with arms at 60 degrees and the channels turned by 120 degrees;
* :func:`coplanar_sites`: the same sites with every arm rotated into one
  plane that contains the baselines (each by the smallest rotation that takes
  its local vertical to the common normal), which keeps the sites, the
  baselines and the arms' azimuths about the normal.

bilby's arm convention (``calculate_arm``): ``arm = cos(tilt) cos(az) e_lon +
cos(tilt) sin(az) e_lat + sin(tilt) e_up`` with ``e_up`` the geodetic
vertical.
"""

from __future__ import annotations

import numpy as np

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563


def _local_basis(lat, lon):
    """``(e_lon, e_lat, e_up)`` at geodetic ``lat``, ``lon`` (radians)."""
    e_lon = np.array([-np.sin(lon), np.cos(lon), 0.0])
    e_lat = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon),
                      np.cos(lat)])
    e_up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)])
    return e_lon, e_lat, e_up


def vertex(lat, lon, elevation=0.0):
    """Earth-fixed position (m) of geodetic ``lat``, ``lon`` (radians)."""
    e2 = _WGS84_F * (2.0 - _WGS84_F)
    n = _WGS84_A / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    return np.array([(n + elevation) * np.cos(lat) * np.cos(lon),
                     (n + elevation) * np.cos(lat) * np.sin(lon),
                     (n * (1.0 - e2) + elevation) * np.sin(lat)])


def arm(tilt, azimuth, lat, lon):
    """bilby's arm unit vector (all angles in radians)."""
    e_lon, e_lat, e_up = _local_basis(lat, lon)
    return (np.cos(tilt) * (np.cos(azimuth) * e_lon + np.sin(azimuth) * e_lat)
            + np.sin(tilt) * e_up)


def arm_angles(direction, lat, lon):
    """``(tilt, azimuth)`` in radians of the unit vector ``direction``:
    the inverse of :func:`arm`."""
    e_lon, e_lat, e_up = _local_basis(lat, lon)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    tilt = np.arcsin(np.clip(d @ e_up, -1.0, 1.0))
    return tilt, np.arctan2(d @ e_lat, d @ e_lon)


def _site(params):
    """``(lat, lon, elevation, x, y)`` of interferometer parameters."""
    lat = np.radians(params["latitude"])
    lon = np.radians(params["longitude"])
    x = arm(params.get("xarm_tilt", 0.0), np.radians(params["xarm_azimuth"]),
            lat, lon)
    y = arm(params.get("yarm_tilt", 0.0), np.radians(params["yarm_azimuth"]),
            lat, lon)
    return lat, lon, params.get("elevation", 0.0), x, y


def _params(lat, lon, elevation, x, y):
    xt, xa = arm_angles(x, lat, lon)
    yt, ya = arm_angles(y, lat, lon)
    return dict(latitude=np.degrees(lat), longitude=np.degrees(lon),
                elevation=elevation, xarm_azimuth=np.degrees(xa),
                yarm_azimuth=np.degrees(ya), xarm_tilt=xt, yarm_tilt=yt)


def ideal_triangle(latitude, longitude, xarm_azimuth, elevation=0.0):
    """The parameters of the three channels of an ideal triangle at one
    vertex (degrees, metres): channel ``k`` has arms at ``xarm_azimuth +
    120 k`` and 60 degrees further, both horizontal.  A triangle's channel
    has arms along two sides, whose directions (as detector tensors, mod 180
    degrees) are these."""
    return [dict(latitude=latitude, longitude=longitude, elevation=elevation,
                 xarm_azimuth=(xarm_azimuth + 120.0 * k) % 360.0,
                 yarm_azimuth=(xarm_azimuth + 120.0 * k + 60.0) % 360.0,
                 xarm_tilt=0.0, yarm_tilt=0.0) for k in range(3)]


def _rotation(a, b):
    """The smallest rotation taking the unit vector ``a`` to ``b``."""
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-15:
        return np.eye(3)
    k = v / s
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * kx + (1.0 - c) * kx @ kx


def common_normal(sites):
    """The unit normal of the plane of the coplanar versions of ``sites``
    (parameter dicts): the mean of the local verticals, made orthogonal to
    every baseline."""
    geo = [_site(p) for p in sites]
    n = np.mean([_local_basis(lat, lon)[2] for lat, lon, *_ in geo], axis=0)
    r0 = vertex(*geo[0][:3])
    baselines = np.array([vertex(lat, lon, elev) - r0
                          for lat, lon, elev, _, _ in geo[1:]])
    if len(baselines):
        # project out the baselines' span (orthonormal basis by QR)
        q, r = np.linalg.qr(baselines.T)
        q = q[:, np.abs(np.diag(r)) > 1e-9 * np.abs(r).max()]
        if q.shape[1] > 2:
            raise ValueError("the sites do not lie in one plane")
        n = n - q @ (q.T @ n)
    return n / np.linalg.norm(n)


def coplanar_sites(sites):
    """The parameters of ``sites`` (bilby interferometer parameter dicts)
    with their arms rotated into the plane of :func:`common_normal`: at each
    site by the smallest rotation that takes the local vertical to the
    normal (then projected onto the plane, exact if the arms were not
    horizontal), so the arms keep their azimuths about it."""
    n = common_normal(sites)
    out = []
    for p in sites:
        lat, lon, elev, x, y = _site(p)
        r = _rotation(_local_basis(lat, lon)[2], n)
        new = []
        for a in (r @ x, r @ y):
            a = a - (a @ n) * n
            new.append(a / np.linalg.norm(a))
        q = dict(p)
        q.update(_params(lat, lon, elev, *new))
        out.append(q)
    return out
