"""Training / evaluation engine shared by all experiments."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .imu import NoiseModel, synthesize, synthesize_torch
from .models import TCN, BiLSTM, Ridge, window_features
from .processing import PLACEMENT, SENSORS, shoulder_matrix
from .rotations import so3_exp, so3_log

R_NOM = np.stack([PLACEMENT[s][3] for s in SENSORS]).astype(np.float32)  # (S, 3) nominal lever arms
NOISE = NoiseModel()


# ----------------------------------------------------------------------------- data container
def quality_ok(t, limit_deg: float = 100.0, max_frac: float = 0.5) -> bool:
    """Exclude arm sequences whose forearm-rotation ground truth is implausible for more than half
    of the frames (|pronation| > 100 deg; typically a ~180 deg flip of the CMU wrist segment)."""
    return float(np.mean(np.abs(t.angles[:, 4]) > limit_deg)) <= max_frac


class Data:
    def __init__(self, trials, split: dict, min_len: int = 128):
        self.excluded = [(t.subject, t.trial, t.side) for t in trials if not quality_ok(t)]
        trials = [t for t in trials if quality_ok(t)]
        self.train = [t for t in trials if split[t.subject] == "train" and len(t.angles) >= min_len]
        self.val = [t for t in trials if split[t.subject] == "val"]
        self.test = [t for t in trials if split[t.subject] == "test"]
        # input normalisation from noise-free nominal synthesis on the training set
        sig = np.concatenate([synth_trial(t, None, 0.0, 0.0, None) for t in self.train])  # (N, S, 6)
        self.x_mu = sig.mean(0).astype(np.float32)
        self.x_sd = (sig.std(0) + 1e-6).astype(np.float32)
        y = np.concatenate([t.angles for t in self.train])
        self.y_mu = y.mean(0).astype(np.float32)
        self.y_sd = y.std(0).astype(np.float32)


def perturbation(rng: np.random.Generator, S: int, rot_deg: float, shift_m: float, exact: bool):
    """Per-sensor mounting rotation (S,3,3) and lever-arm shift (S,3).

    exact=True: magnitudes equal to rot_deg / shift_m with random directions (test-time sweep);
    exact=False: magnitudes uniform in [0, rot_deg] / [0, shift_m] (training augmentation).
    """
    ax = rng.normal(size=(S, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    ang = np.full(S, np.deg2rad(rot_deg)) if exact else rng.uniform(0, np.deg2rad(rot_deg), S)
    d = rng.normal(size=(S, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    mag = np.full(S, shift_m) if exact else rng.uniform(0, shift_m, S)
    return so3_exp(ax * ang[:, None]), d * mag[:, None]


def synth_trial(t, noise, rot_deg, shift_m, rng, exact=True):
    """Virtual IMU signals for all sensors of one trial: (T, S, 6) = [gyro(3), acc(3)]."""
    S = len(SENSORS)
    if rot_deg > 0 or shift_m > 0:
        Rm, dr = perturbation(rng, S, rot_deg, shift_m, exact)
    else:
        Rm, dr = np.repeat(np.eye(3)[None], S, 0), np.zeros((S, 3))
    out = []
    for s in range(S):
        k = t.kin[:, s].astype(np.float64)
        g, a = synthesize(k[:, 0:3], k[:, 3:6], k[:, 6:9], Rm[s], R_NOM[s] + dr[s], noise, rng)
        out.append(np.concatenate([g, a], 1))
    return np.stack(out, 1).astype(np.float32)


def eval_inputs(trials, seed, rot_deg=0.0, shift_m=0.0, noise=NOISE):
    rng = np.random.default_rng(seed)
    return [synth_trial(t, noise, rot_deg, shift_m, rng) for t in trials]


# ----------------------------------------------------------------------------- metrics
def metrics(preds, trues):
    """Pooled over all frames of all sequences: per-DOF RMSE (deg) and Pearson r, plus the RMS
    geodesic error (deg) of the thoracohumeral orientation rebuilt from the 3 shoulder angles."""
    P, Y = np.concatenate(preds), np.concatenate(trues)
    rmse = np.sqrt(((P - Y) ** 2).mean(0))
    r = np.array([np.corrcoef(P[:, d], Y[:, d])[0, 1] for d in range(Y.shape[1])])
    Rp, Rt = shoulder_matrix(P[:, :3]), shoulder_matrix(Y[:, :3])
    geo = np.rad2deg(np.linalg.norm(so3_log(np.swapaxes(Rp, 1, 2) @ Rt), axis=1))
    return rmse, r, float(np.sqrt((geo**2).mean()))


# ----------------------------------------------------------------------------- deep training
@dataclass
class Config:
    model: str = "tcn"
    sensors: tuple = tuple(SENSORS)
    sensor_dropout: float = 0.0     # per-sensor drop probability during training (>=1 sensor kept)
    place_rot_deg: float = 0.0      # training augmentation: max mounting rotation
    place_shift_m: float = 0.0      # training augmentation: max lever-arm shift
    steps: int = 2500
    batch: int = 64
    win: int = 128
    lr: float = 2e-3
    seed: int = 0
    eval_every: int = 250
    extra: dict = field(default_factory=dict)


def _build_input(sig, data: Data, sens_idx, mask):
    """sig: (B,T,S,6) tensor (all sensors); mask: (B, len(sens_idx)) of 0/1."""
    mu = torch.as_tensor(data.x_mu, device=sig.device)
    sd = torch.as_tensor(data.x_sd, device=sig.device)
    x = ((sig - mu) / sd)[:, :, sens_idx]  # (B,T,k,6)
    x = x * mask[:, None, :, None]
    B, T = x.shape[:2]
    return torch.cat([x.reshape(B, T, -1), mask[:, None, :].expand(B, T, -1)], -1)


def make_model(cfg: Config, n_dof: int):
    c_in = 7 * len(cfg.sensors)
    if cfg.model == "tcn":
        return TCN(c_in, n_dof)
    if cfg.model == "lstm":
        return BiLSTM(c_in, n_dof)
    raise ValueError(cfg.model)


@torch.no_grad()
def predict(model, data: Data, cfg: Config, inputs, present=None, device="cpu"):
    """Run a trained deep model on full trials. present: subset of cfg.sensors that are available."""
    model.eval()
    sens_idx = [SENSORS.index(s) for s in cfg.sensors]
    m = torch.tensor([[1.0 if (present is None or s in present) else 0.0 for s in cfg.sensors]], device=device)
    preds = []
    ymu, ysd = torch.as_tensor(data.y_mu, device=device), torch.as_tensor(data.y_sd, device=device)
    for sig in inputs:
        x = _build_input(torch.as_tensor(sig, device=device)[None], data, sens_idx, m)
        preds.append((model(x)[0] * ysd + ymu).cpu().numpy())
    return preds


def train_deep(cfg: Config, data: Data, device="cuda", val_inputs=None, log=print):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)
    S = len(SENSORS)
    sens_idx = [SENSORS.index(s) for s in cfg.sensors]
    n_dof = data.train[0].angles.shape[1]
    model = make_model(cfg, n_dof).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.1)

    kin = torch.as_tensor(np.concatenate([t.kin for t in data.train]), device=device)
    ang = torch.as_tensor(np.concatenate([t.angles for t in data.train]), device=device)
    lens = np.array([len(t.angles) for t in data.train])
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    nwin = lens - cfg.win + 1
    p_trial = nwin / nwin.sum()
    ymu, ysd = torch.as_tensor(data.y_mu, device=device), torch.as_tensor(data.y_sd, device=device)
    r_nom = torch.as_tensor(R_NOM, device=device)
    ar = torch.arange(cfg.win, device=device)

    if val_inputs is None:
        val_inputs = eval_inputs(data.val, seed=999)
    val_true = [t.angles for t in data.val]
    best, best_state, hist = np.inf, None, []
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        model.train()
        ti = rng.choice(len(lens), size=cfg.batch, p=p_trial)
        st = offs[ti] + (rng.random(cfg.batch) * nwin[ti]).astype(int)
        idx = torch.as_tensor(st, device=device)[:, None] + ar[None]
        k = kin[idx]  # (B,T,S,9)
        y = ang[idx]
        if cfg.place_rot_deg > 0 or cfg.place_shift_m > 0:
            Rm = np.empty((cfg.batch, S, 3, 3), np.float32)
            dr = np.empty((cfg.batch, S, 3), np.float32)
            for b in range(cfg.batch):
                Rm[b], dr[b] = perturbation(rng, S, cfg.place_rot_deg, cfg.place_shift_m, exact=False)
            Rm, dr = torch.as_tensor(Rm, device=device), torch.as_tensor(dr, device=device)
        else:
            Rm = torch.eye(3, device=device).expand(cfg.batch, S, 3, 3)
            dr = torch.zeros(cfg.batch, S, 3, device=device)
        sig = synthesize_torch(k, Rm, r_nom[None] + dr, NOISE, generator=gen)
        mask = torch.ones(cfg.batch, len(sens_idx), device=device)
        if cfg.sensor_dropout > 0 and len(sens_idx) > 1:
            mask = (torch.rand(cfg.batch, len(sens_idx), device=device, generator=gen) > cfg.sensor_dropout).float()
            empty = mask.sum(1) == 0
            if empty.any():
                keep = torch.randint(0, len(sens_idx), (int(empty.sum()),), device=device, generator=gen)
                mask[empty.nonzero()[:, 0], keep] = 1.0
        x = _build_input(sig, data, sens_idx, mask)
        loss = torch.nn.functional.mse_loss(model(x), (y - ymu) / ysd)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            rmse, _, _ = metrics(predict(model, data, cfg, val_inputs, device=device), val_true)
            hist.append((step, loss.item(), float(rmse.mean())))
            if rmse.mean() < best:
                best = rmse.mean()
                best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    log(f"  [{cfg.model} {''.join(s[0].upper() for s in cfg.sensors)} drop={cfg.sensor_dropout} rot={cfg.place_rot_deg} seed={cfg.seed}] "
        f"best val RMSE {best:.2f} deg, {time.time() - t0:.0f}s")
    return model, hist


# ----------------------------------------------------------------------------- ridge
def ridge_xy(inputs, trials, data: Data, sensors, present=None, every=1):
    sens_idx = [SENSORS.index(s) for s in sensors]
    X, Y = [], []
    for sig, t in zip(inputs, trials):
        x = ((sig - data.x_mu) / data.x_sd)[:, sens_idx]
        if present is not None:
            x = x * np.array([1.0 if s in present else 0.0 for s in sensors])[None, :, None]
        f = window_features(x.reshape(len(x), -1))
        X.append(f[::every])
        Y.append(t.angles[::every])
    return X, Y


def train_ridge(data: Data, sensors, seed, val_inputs, alphas=(0.01, 0.1, 1.0, 10.0, 100.0)):
    rng = np.random.default_rng(seed)
    tr_inputs = [synth_trial(t, NOISE, 0.0, 0.0, rng) for t in data.train]
    X, Y = ridge_xy(tr_inputs, data.train, data, sensors, every=3)
    X, Y = np.concatenate(X), np.concatenate(Y)
    Xv, Yv = ridge_xy(val_inputs, data.val, data, sensors)
    best = (np.inf, None)
    for a in alphas:
        m = Ridge(a).fit(X, Y)
        rmse, _, _ = metrics([m.predict(x) for x in Xv], Yv)
        if rmse.mean() < best[0]:
            best = (rmse.mean(), m)
    return best[1]
