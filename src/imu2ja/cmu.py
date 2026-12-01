"""CMU Graphics Lab Motion Capture Database: trial list, download, ASF/AMC parsing, forward kinematics.

Data source: http://mocap.cs.cmu.edu/ (no registration). The database was created with
funding from NSF EIA-0196217. Files are fetched individually as ASF (skeleton) + AMC (motion).
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from .rotations import rot_x, rot_y, rot_z

BASE_URL = "http://mocap.cs.cmu.edu/subjects"

# Hand-picked trials with substantial upper-limb motion (everyday actions, gestures, sports,
# manual work, dance). subject -> list of trial numbers. Descriptions are from the CMU index.
TRIALS: dict[int, list[int]] = {
    2: [5, 6, 7, 8, 10],        # punch/strike, bend+lift, swordplay, wash self
    5: [2, 3, 12],              # dance with expressive arms
    6: [2, 6, 13, 14],          # basketball dribbling
    13: [4, 7, 8, 10, 14],      # chin in hand, unscrew bottlecap/drink, reach, laugh
    14: [1, 4, 10, 11, 13],     # boxing, drink, wash windows, mop floor
    15: [4, 5, 6, 8, 11],       # wash windows/paint, reach, hand signals
    18: [5, 8, 9, 10, 11],      # pull by elbow, conversation gestures, quarrel
    19: [5, 8, 9, 10, 11],
    20: [1, 8, 9, 11],          # chicken dance, zombie march, ring-a-rosie, high-five
    21: [1, 8, 9, 11],
    22: [3, 4, 5, 9, 13],       # comfort, shoulder rub, pass soda
    23: [3, 4, 5, 9, 13],
    26: [2, 3, 5, 7, 10],       # basketball signals, nursery rhymes, bend+lift
    27: [2, 3, 4, 5, 6],
    40: [6, 10, 11, 12],        # stepstool, wait for bus, basketball signals
    49: [9, 10, 12],            # dance, arms high
    56: [2, 5, 6, 7, 8],        # vignettes: wipe window, drink, punches, stretch, open window
    62: [1, 3, 4, 7, 11, 14],   # wrench, saw, screwdriver, hammer, clean up, umbrella (60 Hz)
    64: [1, 2, 11],             # golf swing / putt
    79: [1, 4, 5, 9, 10, 12],   # chop wood, dig, sew, slice bread, chop onions, eat (60 Hz)
    80: [2, 5, 7, 9, 11, 13],   # chop onions, dig, hang picture, plant, sweater, drum (60 Hz)
    86: [4, 7, 12, 14],         # stretch/punch, swing arms, sweep, basketball
    111: [2, 4, 5, 14],         # bow, curtsey, dance, mope
    113: [2, 4, 12, 13, 14],    # bow, dance, peekaboo, punch, ring-a-rosie
    124: [1, 3, 4, 7, 9, 12],   # baseball pitch, basketball shots, bat swing, frisbee, toss
    141: [10, 11, 12, 13, 14],  # toss/catch, throw/catch, dance, stretch+yawn, punch
    143: [10, 11, 13],          # pick up toolbox / box / laundry basket
    144: [7, 13, 14],           # blocks, punch sequences
}

# Native frame rate of each subject's trials (from the CMU index); all are resampled to 60 Hz.
FRAME_RATE = {s: (60 if s in (62, 79, 80) else 120) for s in TRIALS}

# ASF length unit: 'length 0.45' means value/0.45 inches.
UNIT_TO_M = 2.54 / 100.0 / 0.45


# --------------------------------------------------------------------------- download
def _fetch(url: str, dst: str, retries: int = 4) -> int:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return os.path.getsize(dst)
    tmp = dst + ".part"
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "imu2joint-angles/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            os.replace(tmp, dst)
            return os.path.getsize(dst)
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise RuntimeError(f"failed to download {url}: {e}") from e
            time.sleep(2 * (k + 1))
    return 0


def download(raw_dir: str, workers: int = 10, verbose: bool = True, trials_dict: dict | None = None) -> list[tuple[int, int, str, str]]:
    """Download ASF + AMC files (skips files already present) and verify that each file really is
    ASF/AMC text. Returns (subject, trial, asf, amc)."""
    trials_dict = TRIALS if trials_dict is None else trials_dict
    os.makedirs(raw_dir, exist_ok=True)
    jobs = []
    for s, trials in trials_dict.items():
        sd = os.path.join(raw_dir, f"{s:02d}")
        os.makedirs(sd, exist_ok=True)
        jobs.append((f"{BASE_URL}/{s:02d}/{s:02d}.asf", os.path.join(sd, f"{s:02d}.asf")))
        for t in trials:
            jobs.append((f"{BASE_URL}/{s:02d}/{s:02d}_{t:02d}.amc", os.path.join(sd, f"{s:02d}_{t:02d}.amc")))
    total = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_fetch, u, d): (u, d) for u, d in jobs}
        for i, fu in enumerate(cf.as_completed(futs)):
            total += fu.result()
            if verbose and (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(jobs)} files, {total / 1e6:.1f} MB")
    out = []
    for s, trials in trials_dict.items():
        sd = os.path.join(raw_dir, f"{s:02d}")
        for t in trials:
            out.append((s, t, os.path.join(sd, f"{s:02d}.asf"), os.path.join(sd, f"{s:02d}_{t:02d}.amc")))
    bad = []
    for _, _, asf, amc in out:
        with open(amc, "r", errors="ignore") as f:
            if ":DEGREES" not in f.read(400):
                bad.append(amc)
    for asf in sorted({o[2] for o in out}):
        with open(asf, "r", errors="ignore") as f:
            if ":bonedata" not in f.read():
                bad.append(asf)
    if bad:
        raise RuntimeError(f"downloaded files are not valid ASF/AMC (server error page?): {bad[:5]}")
    if verbose:
        print(f"downloaded/verified {len(jobs)} files ({len(out)} trials), {total / 1e6:.1f} MB")
    return out


# --------------------------------------------------------------------------- ASF / AMC
@dataclass
class Bone:
    name: str
    direction: np.ndarray
    length: float
    axis_deg: np.ndarray
    dof: list[str] = field(default_factory=list)
    parent: str | None = None

    @property
    def C(self) -> np.ndarray:
        a = np.deg2rad(self.axis_deg)
        return rot_z(a[2]) @ rot_y(a[1]) @ rot_x(a[0])


@dataclass
class Skeleton:
    bones: dict[str, Bone]
    order: list[str]  # topological order (parents first), starting with 'root'


def parse_asf(path: str) -> Skeleton:
    with open(path, "r", errors="ignore") as f:
        lines = [l.strip() for l in f]
    bones: dict[str, Bone] = {"root": Bone("root", np.zeros(3), 0.0, np.zeros(3), ["tx", "ty", "tz", "rx", "ry", "rz"])}
    i = 0
    section = None
    cur: dict | None = None
    hierarchy: list[list[str]] = []
    while i < len(lines):
        l = lines[i]
        i += 1
        if not l or l.startswith("#"):
            continue
        if l.startswith(":"):
            section = l.split()[0][1:]
            if section == "root":
                pass
            continue
        if section == "root":
            tok = l.split()
            if tok[0] == "orientation":
                bones["root"].axis_deg = np.array([float(x) for x in tok[1:4]])
            if tok[0] == "axis" and tok[1].upper() != "XYZ":
                raise ValueError("unsupported root axis order")
        elif section == "bonedata":
            tok = l.split()
            if tok[0] == "begin":
                cur = {}
            elif tok[0] == "end":
                b = Bone(cur["name"], np.array(cur["direction"]), cur["length"], np.array(cur["axis"]), cur.get("dof", []))
                bones[b.name] = b
                cur = None
            elif cur is not None:
                if tok[0] == "name":
                    cur["name"] = tok[1]
                elif tok[0] == "direction":
                    cur["direction"] = [float(x) for x in tok[1:4]]
                elif tok[0] == "length":
                    cur["length"] = float(tok[1])
                elif tok[0] == "axis":
                    if tok[4].upper() != "XYZ":
                        raise ValueError("unsupported axis order")
                    cur["axis"] = [float(x) for x in tok[1:4]]
                elif tok[0] == "dof":
                    cur["dof"] = [d.lower() for d in tok[1:]]
        elif section == "hierarchy":
            tok = l.split()
            if tok[0] in ("begin", "end"):
                continue
            hierarchy.append(tok)
    for tok in hierarchy:
        for child in tok[1:]:
            bones[child].parent = tok[0]
    order = ["root"]
    k = 0
    while k < len(order):
        for b in bones.values():
            if b.parent == order[k]:
                order.append(b.name)
        k += 1
    return Skeleton(bones, order)


def parse_amc(path: str, skel: Skeleton) -> dict[str, np.ndarray]:
    """Return {bone: (T, ndof)} arrays of raw AMC values (degrees / ASF length units)."""
    frames: list[dict[str, list[float]]] = []
    cur = None
    with open(path, "r", errors="ignore") as f:
        for l in f:
            l = l.strip()
            if not l or l.startswith("#") or l.startswith(":"):
                continue
            tok = l.split()
            if len(tok) == 1 and tok[0].isdigit():
                cur = {}
                frames.append(cur)
                continue
            if cur is not None:
                cur[tok[0]] = [float(x) for x in tok[1:]]
    out = {}
    for name, b in skel.bones.items():
        n = len(b.dof)
        if n == 0:
            continue
        arr = np.zeros((len(frames), n))
        for t, fr in enumerate(frames):
            if name in fr:
                arr[t] = fr[name][:n]
        out[name] = arr
    return out


def forward_kinematics(skel: Skeleton, motion: dict[str, np.ndarray], bones_needed: list[str] | None = None):
    """Global rotation G_b (T,3,3) and start/end positions (T,3) [metres] for each bone.

    G_b = G_parent C_b M_b C_b^-1, with M_b = Rz Ry Rx built from the bone's dofs, so G_b = I in the
    ASF rest pose (T-pose) and bone-local vectors given in the rest/world frame map as v -> G_b v.
    World frame (CMU): +X = subject's left in rest pose, +Y = up, +Z = forward.
    """
    T = next(iter(motion.values())).shape[0]
    G: dict[str, np.ndarray] = {}
    start: dict[str, np.ndarray] = {}
    end: dict[str, np.ndarray] = {}
    for name in skel.order:
        b = skel.bones[name]
        vals = motion.get(name)
        ang = {"rx": np.zeros(T), "ry": np.zeros(T), "rz": np.zeros(T)}
        if vals is not None:
            for j, d in enumerate(b.dof):
                if d in ang:
                    ang[d] = np.deg2rad(vals[:, j])
        M = rot_z(ang["rz"]) @ rot_y(ang["ry"]) @ rot_x(ang["rx"])
        C = b.C
        local = C @ M @ C.T
        if name == "root":
            G[name] = local
            pos = vals[:, :3] * UNIT_TO_M
            start[name] = pos
            end[name] = pos
        else:
            G[name] = G[b.parent] @ local
            start[name] = end[b.parent]
            end[name] = start[name] + np.einsum("tij,j->ti", G[name], b.direction * b.length * UNIT_TO_M)
    if bones_needed is not None:
        G = {k: G[k] for k in bones_needed}
        start = {k: start[k] for k in bones_needed}
        end = {k: end[k] for k in bones_needed}
    return G, start, end


def bone_lengths(skel: Skeleton, names=("lhumerus", "rhumerus", "lradius", "rradius", "lfemur", "rfemur", "ltibia", "rtibia", "upperback", "thorax")) -> np.ndarray:
    return np.array([skel.bones[n].length * UNIT_TO_M for n in names])
