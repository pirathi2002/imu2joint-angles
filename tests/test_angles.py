import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from imu2ja.processing import MIRROR, N_ARM, joint_angles  # noqa: E402
from imu2ja.rotations import rot_x, rot_y, rot_z  # noqa: E402

I = np.eye(3)[None]


def _pose(thorax=I, hum=I, rad=None, wri=None):
    rad = hum if rad is None else rad
    wri = rad if wri is None else wri
    return {"thorax": thorax, "rhumerus": hum, "rradius": rad, "rwrist": wri, "rhand": wri}


def test_tpose_is_90_deg_abduction():
    ang, beta = joint_angles(_pose())
    # T-pose sits exactly at the Z-X-Y gimbal lock (abduction 90 deg); only check abduction/elbow
    assert np.allclose(ang[0, [1, 3]], [90, 0], atol=1e-6)


def test_neutral_is_zero():
    N = N_ARM[None]
    ang, _ = joint_angles(_pose(hum=N))
    assert np.allclose(ang[0], 0, atol=1e-9)


def test_pure_flexion_elbow_and_pronation():
    N = N_ARM[None]
    # world frame: +X left, +Y up, +Z forward. Shoulder flexion 60 deg = rotate the hanging arm
    # forward about the subject's lateral (-X) axis.
    flex = rot_x(np.deg2rad(-60.0))[None]
    hum = flex @ N
    ang, _ = joint_angles(_pose(hum=hum))
    assert np.allclose(ang[0], [60, 0, 0, 0, 0], atol=1e-9)
    # elbow flexion 90 deg relative to the humerus, about the same (humerus-fixed) lateral axis
    rad = hum @ N.transpose(0, 2, 1) @ rot_x(np.deg2rad(-90.0))[None] @ N
    ang, _ = joint_angles(_pose(hum=hum, rad=rad))
    assert np.allclose(ang[0, 3], 90, atol=1e-9)
    # pronation: rotate the hand-side segment about the forearm long axis (+Y at neutral)
    wri = rad @ N.transpose(0, 2, 1) @ rot_y(np.deg2rad(40.0))[None] @ N
    ang, _ = joint_angles(_pose(hum=hum, rad=rad, wri=wri))
    assert np.allclose(ang[0, 4], 40, atol=1e-9)


def test_abduction_sign():
    N = N_ARM[None]
    # raise the right arm sideways by 30 deg: rotate about the forward axis (+Z) by -30 deg
    hum = rot_z(np.deg2rad(-30.0))[None] @ N
    ang, _ = joint_angles(_pose(hum=hum))
    assert np.allclose(ang[0, :3], [0, 30, 0], atol=1e-9)


def test_left_arm_via_mirroring():
    from imu2ja.processing import _side_view

    # left arm abducted 30 deg and flexed at the elbow; left-arm neutral is Rz(-90 deg)
    N_left = rot_z(np.deg2rad(-90.0))[None]
    hum_l = rot_z(np.deg2rad(30.0))[None] @ N_left
    rad_l = hum_l @ N_left.transpose(0, 2, 1) @ rot_x(np.deg2rad(-70.0))[None] @ N_left
    G = {"thorax": I, "root": I, "lhumerus": hum_l, "lradius": rad_l, "lwrist": rad_l, "lhand": rad_l}
    pos = {k: np.zeros((1, 3)) for k in G}
    G2, _, _ = _side_view(G, pos, pos, "left")
    ang, _ = joint_angles(G2)
    assert np.allclose(ang[0], [0, 30, 0, 70, 0], atol=1e-9)
