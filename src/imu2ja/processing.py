"""Turn one CMU trial into (virtual-IMU segment kinematics, joint angles) for the right arm.

The left arm is used as a second sample by mirroring the whole skeleton about the sagittal plane
(x -> -x in the CMU world frame) and relabelling left<->right. A mirrored rigid motion is still a
proper rigid motion (G' = M G M, p' = M p), so the same right-arm pipeline applies unchanged.

Joint-angle convention (stated, ISB-like but not ISB):
  * Segment frames are the mocap skeleton's bone frames, which coincide with the world axes in the
    ASF rest pose (T-pose). Neutral posture for the arm = arm hanging at the side, elbow extended,
    palm facing the thigh; it is the T-pose with the arm rotated 90 deg down about the forward axis
    (N = Rz(+90 deg) for the right arm).
  * Joint rotation R_j = A_p^T G_p^T G_c A_c, with A = I for the thorax and A = N^T for arm segments,
    expressed in ISB-style axes (X anterior, Y superior, Z right/lateral) and decomposed with an
    intrinsic Z-X-Y Euler sequence (flexion, then ab/adduction, then axial rotation).
  * Shoulder = thoracohumeral (thorax bone -> humerus; includes clavicle motion).
  * Elbow flexion: humerus -> radius, Z angle.
  * Forearm pronation/supination: radius -> CMU 'wrist' bone (which carries forearm twist), Y angle.
  * Z-X-Y is singular when the humerus points straight sideways (|abduction| = 90 deg); about 1%
    of frames have |abduction| > 75 deg. A convention-free shoulder orientation error (geodesic
    angle between predicted and true thoracohumeral rotations) is reported alongside.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from . import cmu
from .imu import segment_kinematics
from .rotations import matrix_to_euler_zxy, matrix_to_quat, quat_continuous, quat_to_matrix, rot_z

FS_OUT = 60.0
CUTOFF_HZ = 10.0

SENSORS = ["pelvis", "thorax", "upperarm", "forearm", "hand"]
SENSOR_SHORT = {"pelvis": "P", "thorax": "T", "upperarm": "U", "forearm": "F", "hand": "H"}

# sensor -> (orientation bone, position bone, fraction along position bone, nominal lever arm [m]
#            in segment frame (T-pose world axes: +X left, +Y up, +Z forward))
# In the T-pose with palms down the lateral upper arm and the dorsal forearm/hand face +Y.
PLACEMENT = {
    "pelvis": ("root", "root", 0.0, np.array([0.0, 0.0, -0.10])),       # sacrum
    "thorax": ("thorax", "thorax", 0.5, np.array([0.0, 0.0, 0.10])),    # sternum
    "upperarm": ("rhumerus", "rhumerus", 0.5, np.array([0.0, 0.04, 0.0])),  # lateral mid upper arm
    "forearm": ("rwrist", "rradius", 0.8, np.array([0.0, 0.03, 0.0])),  # dorsal distal forearm
    "hand": ("rhand", "rhand", 1.0, np.array([0.0, 0.02, 0.0])),        # back of the hand
}

DOFS = [
    "shoulder_flexion",
    "shoulder_abduction",
    "shoulder_int_rotation",
    "elbow_flexion",
    "forearm_pronation",
]

N_ARM = rot_z(np.pi / 2)  # T-pose -> neutral (arm down), right arm, CMU world axes
# columns = ISB axes (X anterior, Y superior, Z right) expressed in CMU world axes
P_ISB = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
MIRROR = np.diag([-1.0, 1.0, 1.0])

BONES_NEEDED = ["root", "thorax", "rhumerus", "rradius", "rwrist", "rhand", "lhumerus", "lradius", "lwrist", "lhand"]


def _lowpass(x, fs, fc=CUTOFF_HZ):
    b, a = butter(2, fc / (fs / 2.0))
    return filtfilt(b, a, x, axis=0)


def _smooth_rotations(R, fs):
    q = quat_continuous(matrix_to_quat(R))
    return quat_to_matrix(_lowpass(q, fs))


def _isb_euler(Rj):
    return np.rad2deg(matrix_to_euler_zxy(P_ISB.T @ Rj @ P_ISB))


def joint_angles(G: dict[str, np.ndarray]) -> np.ndarray:
    """Right-arm joint angles (T, len(DOFS)) in degrees from global segment rotations."""
    A = N_ARM.T
    sh = _isb_euler(np.swapaxes(G["thorax"], 1, 2) @ G["rhumerus"] @ A)
    el = _isb_euler(A.T @ np.swapaxes(G["rhumerus"], 1, 2) @ G["rradius"] @ A)
    fa = _isb_euler(A.T @ np.swapaxes(G["rradius"], 1, 2) @ G["rwrist"] @ A)
    # Wrap windows chosen so that physiological ranges are continuous: flexion in [-90, 270)
    # (overhead flexion does not wrap at 180), axial rotation in [-110, 250).
    flex = _wrap(sh[:, 0], -90.0)
    rot = _wrap(sh[:, 2], -110.0)
    return np.stack([flex, -sh[:, 1], rot, el[:, 0], fa[:, 2]], 1), sh[:, 1]


def _wrap(x, lo):
    return (x - lo) % 360.0 + lo


def shoulder_matrix(ang_deg: np.ndarray) -> np.ndarray:
    """Rebuild the thoracohumeral rotation (ISB axes) from (flexion, abduction, int. rotation)."""
    from .rotations import euler_zxy_to_matrix

    a = np.deg2rad(np.stack([ang_deg[..., 0], -ang_deg[..., 1], ang_deg[..., 2]], -1))
    return euler_zxy_to_matrix(a)


def _side_view(G, start, end, side: str):
    """Return right-arm-labelled dicts; for side='left' mirror the skeleton and swap labels."""
    if side == "right":
        return G, start, end
    sw = lambda n: ("r" + n[1:]) if n.startswith("l") else (("l" + n[1:]) if n.startswith("r") and n != "root" else n)
    G2 = {sw(k): MIRROR @ v @ MIRROR for k, v in G.items()}
    s2 = {sw(k): v @ MIRROR for k, v in start.items()}
    e2 = {sw(k): v @ MIRROR for k, v in end.items()}
    return G2, s2, e2


def process_trial(asf_path: str, amc_path: str, fs_in: float):
    """Return list of dicts (one per side) with 'kin' (T,S,9), 'angles' (T,D), 'sh_beta' (T,)."""
    skel = cmu.parse_asf(asf_path)
    motion = cmu.parse_amc(amc_path, skel)
    G, start, end = cmu.forward_kinematics(skel, motion, BONES_NEEDED)
    out = []
    step = int(round(fs_in / FS_OUT))
    for side in ("right", "left"):
        Gs, ss, es = _side_view(G, start, end, side)
        # low-pass orientations and positions at the native rate
        Gf = {k: _smooth_rotations(v, fs_in) for k, v in Gs.items() if k in ("root", "thorax", "rhumerus", "rradius", "rwrist", "rhand")}
        kin = []
        for s in SENSORS:
            ob, pb, frac, _ = PLACEMENT[s]
            p = ss[pb] + frac * (es[pb] - ss[pb])
            p = _lowpass(p, fs_in)
            w, al, f = segment_kinematics(Gf[ob], p, fs_in)
            kin.append(np.concatenate([w, al, f], 1))
        kin = np.stack(kin, 1)  # (T, S, 9)
        ang, beta = joint_angles(Gf)
        sl = slice(0, None, step)
        out.append(
            dict(side=side, kin=kin[sl].astype(np.float32), angles=ang[sl].astype(np.float32), sh_beta=beta[sl].astype(np.float32))
        )
    return out, cmu.bone_lengths(skel)
