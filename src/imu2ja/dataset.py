"""Build / load the processed dataset and the subject-wise split."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import cmu
from .processing import DOFS, SENSORS, process_trial


def _job(args):
    s, t, asf, amc = args
    sides, bl = process_trial(asf, amc, cmu.FRAME_RATE[s])
    return s, t, sides, bl


def build(raw_dir: str, out_path: str, workers: int = 2, trials_dict: dict | None = None, max_frames: int | None = None) -> None:
    """Process every trial into virtual-IMU segment kinematics + joint angles (one .npz).
    max_frames truncates each processed sequence (smoke tests only)."""
    trials_dict = cmu.TRIALS if trials_dict is None else trials_dict
    jobs = []
    for s, trials in trials_dict.items():
        for t in trials:
            jobs.append((s, t, os.path.join(raw_dir, f"{s:02d}", f"{s:02d}.asf"), os.path.join(raw_dir, f"{s:02d}", f"{s:02d}_{t:02d}.amc")))
    kin, ang, beta, rows = [], [], [], []
    lengths = {}
    off = 0
    with ProcessPoolExecutor(workers) as ex:
        for s, t, sides, bl in ex.map(_job, jobs):
            lengths[s] = bl
            for d in sides:
                if max_frames:
                    d = {k: (v[:max_frames] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
                n = d["kin"].shape[0]
                kin.append(d["kin"])
                ang.append(d["angles"])
                beta.append(d["sh_beta"])
                rows.append((s, t, 0 if d["side"] == "right" else 1, off, n))
                off += n
    subj = sorted(lengths)
    np.savez_compressed(
        out_path,
        kin=np.concatenate(kin),
        angles=np.concatenate(ang),
        sh_beta=np.concatenate(beta),
        trials=np.array(rows, dtype=np.int64),
        subjects=np.array(subj),
        bone_lengths=np.stack([lengths[s] for s in subj]),
        sensors=np.array(SENSORS),
        dofs=np.array(DOFS),
    )


def identity_groups(subjects: np.ndarray, bone_lengths: np.ndarray, tol: float = 0.01) -> dict[int, int]:
    """Group CMU subject IDs whose skeletons have near-identical bone lengths (likely the same
    performer captured in several sessions). Max relative difference < tol -> same group."""
    n = len(subjects)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            rel = np.abs(bone_lengths[i] - bone_lengths[j]) / bone_lengths[i]
            if rel.max() < tol:
                parent[find(i)] = find(j)
    roots = {}
    return {int(subjects[i]): roots.setdefault(find(i), len(roots)) for i in range(n)}


@dataclass
class Trial:
    subject: int
    trial: int
    side: int
    kin: np.ndarray     # (T, S, 9)
    angles: np.ndarray  # (T, D)
    sh_beta: np.ndarray


def load(path: str):
    z = dict(np.load(path))  # decompress each array once
    trials = []
    kin, ang, beta = z["kin"], z["angles"], z["sh_beta"]
    for s, t, side, off, n in z["trials"]:
        trials.append(Trial(int(s), int(t), int(side), kin[off:off + n], ang[off:off + n], beta[off:off + n]))
    return trials, z


def make_split(subjects, bone_lengths, seed: int = 0, n_test: int = 6, n_val: int = 4):  # counts are identity groups
    """Subject-wise split over identity groups. Returns dict subject->'train'|'val'|'test'."""
    groups = identity_groups(subjects, bone_lengths)
    gids = sorted(set(groups.values()))
    rng = np.random.default_rng(seed)
    rng.shuffle(gids)
    test_g, val_g = set(gids[:n_test]), set(gids[n_test:n_test + n_val])
    split = {}
    for s, g in groups.items():
        split[s] = "test" if g in test_g else ("val" if g in val_g else "train")
    return split, groups


def save_split(path: str, split: dict, groups: dict) -> None:
    with open(path, "w") as f:
        json.dump({"split": {str(k): v for k, v in split.items()}, "identity_group": {str(k): v for k, v in groups.items()}}, f, indent=1)


def summarize(trials, split: dict, groups: dict, path: str, fs: float = 60.0) -> list[dict]:
    """Per-split dataset summary (written to CSV)."""
    import csv

    rows = []
    for part in ("train", "val", "test"):
        tr = [t for t in trials if split[t.subject] == part]
        if not tr:
            continue
        ang = np.concatenate([t.angles for t in tr])
        beta = np.concatenate([t.sh_beta for t in tr])
        rows.append(dict(
            split=part,
            subjects=" ".join(str(s) for s in sorted({t.subject for t in tr})),
            n_subjects=len({t.subject for t in tr}),
            n_identity_groups=len({groups[t.subject] for t in tr}),
            n_trials=len({(t.subject, t.trial) for t in tr}),
            n_arm_sequences=len(tr),
            minutes_per_arm=round(len(ang) / fs / 60 / 2, 2),
            frac_frames_abduction_gt_75deg=round(float(np.mean(np.abs(beta) > 75)), 4),
            **{f"{d}_mean": round(float(ang[:, i].mean()), 1) for i, d in enumerate(DOFS)},
            **{f"{d}_sd": round(float(ang[:, i].std()), 1) for i, d in enumerate(DOFS)},
        ))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows
