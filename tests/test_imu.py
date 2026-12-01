import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from imu2ja.imu import GRAVITY, segment_kinematics, synthesize  # noqa: E402
from imu2ja.rotations import euler_to_matrix, matrix_to_euler_zxy, random_rotation, so3_exp, so3_log  # noqa: E402

FS = 120.0


def _constant_rotation(axis, omega, T=600, R0=None):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.arange(T) / FS
    R = so3_exp(axis[None] * (omega * t)[:, None])
    if R0 is not None:
        R = R0[None] @ R  # body-fixed axis
    return t, R


def test_static_sensor_measures_gravity_only():
    R0 = random_rotation(np.random.default_rng(0), np.pi)
    R = np.repeat(R0[None], 200, 0)
    p = np.zeros((200, 3))
    w, al, f = segment_kinematics(R, p, FS)
    assert np.allclose(w, 0, atol=1e-9)
    assert np.allclose(al, 0, atol=1e-9)
    assert np.allclose(f, (R0.T @ -GRAVITY)[None], atol=1e-9)
    assert np.allclose(np.linalg.norm(f, axis=1), 9.81)


def test_constant_rotation_gyro_and_rotating_gravity():
    axis = np.array([0.3, -0.5, 0.8])
    omega = 2.0  # rad/s
    R0 = random_rotation(np.random.default_rng(1), np.pi)
    t, R = _constant_rotation(axis, omega, R0=R0)
    w, al, f = segment_kinematics(R, np.zeros((len(t), 3)), FS)
    expected = axis / np.linalg.norm(axis) * omega  # body-frame axis is constant
    assert np.allclose(w, expected[None], atol=1e-6)
    assert np.allclose(al[2:-2], 0, atol=1e-5)
    # accelerometer of a sensor at the rotation centre sees gravity rotating in the sensor frame
    assert np.allclose(f, np.einsum("tji,j->ti", R, -GRAVITY), atol=1e-9)
    gyro, acc = synthesize(w, al, f)
    assert np.allclose(gyro, w) and np.allclose(acc, f)


def test_centripetal_lever_arm_matches_direct_differentiation():
    # segment spinning about the world vertical; sensor 0.3 m from the axis
    omega = 3.0
    t, R = _constant_rotation([0, 1, 0], omega, T=1200)
    r = np.array([0.3, 0.05, 0.0])
    p_sensor = np.einsum("tij,j->ti", R, r)
    w, al, f_direct = segment_kinematics(R, p_sensor, FS)
    w0, al0, f0 = segment_kinematics(R, np.zeros_like(p_sensor), FS)
    _, f_lever = synthesize(w0, al0, f0, r=r)
    sl = slice(5, -5)
    assert np.allclose(f_lever[sl], f_direct[sl], atol=2e-3)
    # centripetal magnitude omega^2 * radius, pointing to the axis (horizontal part)
    horiz = f_direct[sl][:, [0, 2]]
    assert np.allclose(np.linalg.norm(horiz, axis=1), omega**2 * 0.3, rtol=1e-3)


def test_lever_arm_general_motion():
    # time-varying angular velocity and translating segment
    T = 1500
    t = np.arange(T) / FS
    rv = np.stack([0.6 * np.sin(1.3 * t), 0.4 * np.cos(0.7 * t), 0.8 * np.sin(0.5 * t + 0.3)], 1)
    R = so3_exp(rv)
    origin = np.stack([0.2 * np.sin(t), 0.1 * t, 0.05 * np.cos(2 * t)], 1)
    r = np.array([0.02, -0.1, 0.04])
    w0, al0, f0 = segment_kinematics(R, origin, FS)
    w1, al1, f1 = segment_kinematics(R, origin + np.einsum("tij,j->ti", R, r), FS)
    _, f_lever = synthesize(w0, al0, f0, r=r)
    sl = slice(10, -10)
    assert np.abs(f_lever[sl] - f1[sl]).max() < 5e-3


def test_mounting_rotation_rotates_signals():
    rng = np.random.default_rng(3)
    Rm = random_rotation(rng, np.pi)
    w = rng.normal(size=(50, 3))
    f = rng.normal(size=(50, 3))
    g, a = synthesize(w, np.zeros_like(w), f, Rm=Rm)
    assert np.allclose(g, (Rm.T @ w.T).T)
    assert np.allclose(np.linalg.norm(a, axis=1), np.linalg.norm(f, axis=1))


def test_noise_statistics():
    from imu2ja.imu import NoiseModel

    nm = NoiseModel()
    w = np.zeros((20000, 3))
    g, a = synthesize(w, w, w, noise=nm, rng=np.random.default_rng(0))
    assert abs((g - g.mean(0)).std() - nm.gyro_noise) / nm.gyro_noise < 0.05


def test_euler_zxy_roundtrip_and_log_exp():
    rng = np.random.default_rng(4)
    ang = rng.uniform([-np.pi, -1.4, -np.pi], [np.pi, 1.4, np.pi], size=(500, 3))
    R = euler_to_matrix(ang, "zxy")
    assert np.allclose(matrix_to_euler_zxy(R), ang, atol=1e-9)
    v = rng.normal(size=(500, 3))
    v *= (rng.uniform(0, 3.1, 500) / np.linalg.norm(v, axis=1))[:, None]
    assert np.allclose(so3_log(so3_exp(v)), v, atol=1e-7)


def test_quaternion_roundtrip():
    from imu2ja.rotations import matrix_to_quat, quat_to_matrix

    R = random_rotation(np.random.default_rng(5), np.pi, size=1000)
    assert np.allclose(quat_to_matrix(matrix_to_quat(R)), R, atol=1e-9)


def test_fast_zxy_matches_composition():
    from imu2ja.rotations import euler_zxy_to_matrix

    ang = np.random.default_rng(6).uniform(-3, 3, size=(100, 3))
    assert np.allclose(euler_zxy_to_matrix(ang), euler_to_matrix(ang, "zxy"))
