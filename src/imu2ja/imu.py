"""Virtual IMU synthesis from segment kinematics.

Two steps:

1. ``segment_kinematics`` turns a segment orientation R(t) (segment->world) and the trajectory of a
   reference point p(t) on the segment into body-frame quantities at that point:
   angular velocity w_b = vee(R^T dR/dt), angular acceleration a_b = d(w_b)/dt and specific force
   f_b = R^T (d2p/dt2 - g), with g = (0, -9.81, 0) in the Y-up world frame.

2. ``synthesize`` places a sensor with mounting rotation Rm (sensor->segment) at lever arm r (segment
   frame, from the reference point) and adds noise/bias:
       gyro = Rm^T w_b + b_g + n_g
       acc  = Rm^T (f_b + a_b x r + w_b x (w_b x r)) + b_a + n_a
   The lever-arm term is the exact rigid-body relation, so placement variants can be generated
   cheaply on the fly without re-differentiating trajectories.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rotations import so3_log

GRAVITY = np.array([0.0, -9.81, 0.0])  # world, Y up


def segment_kinematics(R: np.ndarray, p: np.ndarray, fs: float):
    """R: (T,3,3) segment->world, p: (T,3) reference point [m], fs [Hz].

    Returns w_b (T,3) [rad/s], alpha_b (T,3) [rad/s^2], f_b (T,3) [m/s^2] in the segment frame.
    Central differences in the interior, one-sided at the ends.
    """
    T = R.shape[0]
    dt = 1.0 / fs
    w = np.zeros((T, 3))
    # body-frame angular velocity: R_{t-1}^T R_{t+1} = exp([w_b] 2dt) (to 2nd order)
    rel = np.einsum("tji,tjk->tik", R[:-2], R[2:])
    w[1:-1] = so3_log(rel) / (2 * dt)
    w[0] = so3_log(R[0].T @ R[1]) / dt
    w[-1] = so3_log(R[-2].T @ R[-1]) / dt
    alpha = np.gradient(w, dt, axis=0)
    acc_w = np.gradient(np.gradient(p, dt, axis=0), dt, axis=0)
    f = np.einsum("tji,tj->ti", R, acc_w - GRAVITY[None])
    return w, alpha, f


@dataclass
class NoiseModel:
    """Per-sample white noise and per-sequence constant bias (1 sigma), typical consumer MEMS order."""

    gyro_noise: float = np.deg2rad(0.6)   # rad/s
    gyro_bias: float = np.deg2rad(0.5)    # rad/s
    acc_noise: float = 0.05               # m/s^2
    acc_bias: float = 0.10                # m/s^2

    def scaled(self, k: float) -> "NoiseModel":
        return NoiseModel(self.gyro_noise * k, self.gyro_bias * k, self.acc_noise * k, self.acc_bias * k)


def lever_arm_force(w, alpha, f, r):
    """Specific force at a point offset by r (segment frame) from the reference point."""
    r = np.broadcast_to(r, w.shape)
    return f + np.cross(alpha, r) + np.cross(w, np.cross(w, r))


def synthesize(w, alpha, f, Rm=None, r=None, noise: NoiseModel | None = None, rng=None):
    """Return gyro (T,3) [rad/s] and acc (T,3) [m/s^2] in the sensor frame."""
    Rm = np.eye(3) if Rm is None else Rm
    r = np.zeros(3) if r is None else np.asarray(r, dtype=float)
    fr = lever_arm_force(w, alpha, f, r)
    gyro = w @ Rm  # (Rm^T w)^T = w^T Rm
    acc = fr @ Rm
    if noise is not None:
        rng = np.random.default_rng() if rng is None else rng
        gyro = gyro + rng.normal(0, noise.gyro_bias, 3) + rng.normal(0, noise.gyro_noise, gyro.shape)
        acc = acc + rng.normal(0, noise.acc_bias, 3) + rng.normal(0, noise.acc_noise, acc.shape)
    return gyro, acc


# ----------------------------------------------------------------------------- torch version
def synthesize_torch(kin, Rm, r, noise: NoiseModel | None, generator=None):
    """Batched synthesis for training-time augmentation.

    kin: (B, T, S, 9) = [w, alpha, f] per segment; Rm: (B, S, 3, 3); r: (B, S, 3).
    Returns (B, T, S, 6) = [gyro, acc] in each sensor frame.
    """
    import torch

    w, al, f = kin[..., 0:3], kin[..., 3:6], kin[..., 6:9]
    rr = r[:, None].expand_as(w)
    fr = f + torch.cross(al, rr, dim=-1) + torch.cross(w, torch.cross(w, rr, dim=-1), dim=-1)
    gyro = torch.einsum("btsi,bsij->btsj", w, Rm)
    acc = torch.einsum("btsi,bsij->btsj", fr, Rm)
    if noise is not None:
        B, T, S, _ = w.shape
        dev = kin.device
        kw = dict(device=dev, generator=generator)
        gyro = gyro + noise.gyro_bias * torch.randn(B, 1, S, 3, **kw) + noise.gyro_noise * torch.randn(B, T, S, 3, **kw)
        acc = acc + noise.acc_bias * torch.randn(B, 1, S, 3, **kw) + noise.acc_noise * torch.randn(B, T, S, 3, **kw)
    return torch.cat([gyro, acc], -1)
