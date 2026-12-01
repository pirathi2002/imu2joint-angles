"""Small rotation toolbox (numpy, batched over leading axes).

Conventions: rotation matrices act on column vectors, ``v_world = R @ v_local``.
"""
from __future__ import annotations

import numpy as np


def rot_x(a):
    a = np.asarray(a, dtype=float)
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def rot_y(a):
    a = np.asarray(a, dtype=float)
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def rot_z(a):
    a = np.asarray(a, dtype=float)
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


_AXIS_FN = {"x": rot_x, "y": rot_y, "z": rot_z}


def euler_to_matrix(angles, order: str):
    """Intrinsic Euler angles -> matrix. ``order='zxy'`` gives R = Rz(a0) Rx(a1) Ry(a2)."""
    angles = np.asarray(angles, dtype=float)
    R = None
    for i, ax in enumerate(order.lower()):
        Ri = _AXIS_FN[ax](angles[..., i])
        R = Ri if R is None else R @ Ri
    return R


def euler_zxy_to_matrix(angles):
    """Closed form of R = Rz(a) Rx(b) Ry(c) (fast path of ``euler_to_matrix(., 'zxy')``)."""
    angles = np.asarray(angles, dtype=float)
    ca, sa = np.cos(angles[..., 0]), np.sin(angles[..., 0])
    cb, sb = np.cos(angles[..., 1]), np.sin(angles[..., 1])
    cc, sc = np.cos(angles[..., 2]), np.sin(angles[..., 2])
    R = np.empty(angles.shape[:-1] + (3, 3))
    R[..., 0, 0] = ca * cc - sa * sb * sc
    R[..., 0, 1] = -sa * cb
    R[..., 0, 2] = ca * sc + sa * sb * cc
    R[..., 1, 0] = sa * cc + ca * sb * sc
    R[..., 1, 1] = ca * cb
    R[..., 1, 2] = sa * sc - ca * sb * cc
    R[..., 2, 0] = -cb * sc
    R[..., 2, 1] = sb
    R[..., 2, 2] = cb * cc
    return R


def matrix_to_euler_zxy(R):
    """Inverse of ``euler_to_matrix(., 'zxy')``; returns radians (..., 3) = (z, x, y).

    R = Rz(a) Rx(b) Ry(c):
      R[2,1] = sin b,  R[0,1] = -sin a cos b,  R[1,1] = cos a cos b,
      R[2,0] = -cos b sin c,  R[2,2] = cos b cos c.
    Singular (gimbal lock) at b = +-90 deg.
    """
    R = np.asarray(R, dtype=float)
    b = np.arcsin(np.clip(R[..., 2, 1], -1.0, 1.0))
    a = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    c = np.arctan2(-R[..., 2, 0], R[..., 2, 2])
    return np.stack([a, b, c], -1)


def skew(v):
    v = np.asarray(v, dtype=float)
    z = np.zeros(v.shape[:-1])
    return np.stack(
        [
            np.stack([z, -v[..., 2], v[..., 1]], -1),
            np.stack([v[..., 2], z, -v[..., 0]], -1),
            np.stack([-v[..., 1], v[..., 0], z], -1),
        ],
        -2,
    )


def so3_log(R):
    """Rotation matrix -> rotation vector (axis * angle), robust near 0 and pi."""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R, axis1=-2, axis2=-1)
    cos = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    sin = np.sin(theta)
    small = sin < 1e-6
    scale = np.where(small, 0.5 + theta**2 / 12.0, theta / (2.0 * np.where(small, 1.0, sin)))
    out = w * scale[..., None]
    # near pi: use the symmetric part
    near_pi = (theta > np.pi - 1e-3)
    if np.any(near_pi):
        Rp = R[near_pi]
        B = (Rp + np.swapaxes(Rp, -1, -2)) / 2.0 - np.eye(3) * 0.0
        axis = np.sqrt(np.clip((np.diagonal(B, axis1=-2, axis2=-1) + 1.0) / 2.0, 0, None))
        # fix signs using off-diagonals relative to the largest component
        k = np.argmax(axis, -1)
        for i in range(len(axis)):
            j = k[i]
            for m in range(3):
                if m != j:
                    axis[i, m] = np.copysign(axis[i, m], B[i, j, m])
        out[near_pi] = axis * theta[near_pi][:, None]
    return out


def so3_exp(w):
    w = np.asarray(w, dtype=float)
    theta = np.linalg.norm(w, axis=-1)
    K = skew(w)
    small = theta < 1e-8
    t = np.where(small, 1.0, theta)
    A = np.where(small, 1.0, np.sin(t) / t)
    B = np.where(small, 0.5, (1 - np.cos(t)) / t**2)
    I = np.broadcast_to(np.eye(3), K.shape)
    return I + A[..., None, None] * K + B[..., None, None] * (K @ K)


def matrix_to_quat(R):
    """Matrix -> unit quaternion (w, x, y, z), vectorised (Shepperd's method)."""
    R = np.asarray(R, dtype=float)
    shp = R.shape[:-2]
    m = R.reshape(-1, 3, 3)
    d = np.stack([np.trace(m, axis1=1, axis2=2), m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], 1)
    k = np.argmax(d, 1)
    q = np.empty((m.shape[0], 4))
    # case 0: w largest
    s0 = np.sqrt(np.clip(1.0 + d[:, 0], 1e-12, None)) * 2
    c0 = np.stack([0.25 * s0, (m[:, 2, 1] - m[:, 1, 2]) / s0, (m[:, 0, 2] - m[:, 2, 0]) / s0, (m[:, 1, 0] - m[:, 0, 1]) / s0], 1)
    s1 = np.sqrt(np.clip(1.0 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1e-12, None)) * 2
    c1 = np.stack([(m[:, 2, 1] - m[:, 1, 2]) / s1, 0.25 * s1, (m[:, 0, 1] + m[:, 1, 0]) / s1, (m[:, 0, 2] + m[:, 2, 0]) / s1], 1)
    s2 = np.sqrt(np.clip(1.0 + m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2], 1e-12, None)) * 2
    c2 = np.stack([(m[:, 0, 2] - m[:, 2, 0]) / s2, (m[:, 0, 1] + m[:, 1, 0]) / s2, 0.25 * s2, (m[:, 1, 2] + m[:, 2, 1]) / s2], 1)
    s3 = np.sqrt(np.clip(1.0 + m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1], 1e-12, None)) * 2
    c3 = np.stack([(m[:, 1, 0] - m[:, 0, 1]) / s3, (m[:, 0, 2] + m[:, 2, 0]) / s3, (m[:, 1, 2] + m[:, 2, 1]) / s3, 0.25 * s3], 1)
    q = np.choose(k[:, None], [c0, c1, c2, c3])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(shp + (4,))


def quat_to_matrix(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def quat_continuous(q):
    """Flip quaternion signs along time (axis 0) so consecutive samples are in the same hemisphere."""
    q = np.asarray(q, dtype=float)
    flips = np.sum(q[1:] * q[:-1], axis=-1) < 0
    sign = np.concatenate([[1.0], np.where(np.cumsum(flips) % 2 == 1, -1.0, 1.0)])
    return q * sign[:, None]


def random_rotation(rng: np.random.Generator, max_angle_rad: float, size=None):
    """Rotation about a uniformly random axis by an angle uniform in [0, max_angle]."""
    n = 1 if size is None else int(np.prod(size))
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    ang = rng.uniform(0, max_angle_rad, size=n)
    R = so3_exp(axis * ang[:, None])
    return R[0] if size is None else R.reshape(tuple(np.atleast_1d(size)) + (3, 3))
