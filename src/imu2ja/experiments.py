"""Experiment stages. Each writes CSV tables to the results directory.

  ridge   ridge regression for every sensor subset in ``ridge_subsets`` x seeds
  tcn     dedicated TCN per sensor subset in ``tcn_subsets`` x seeds
  robust  TCN on all five sensors trained (i) without augmentation, (ii) with sensor-dropout
          augmentation, (iii) with placement augmentation; evaluated under test-time sensor dropout
          (every non-empty subset of available sensors) and sensor misplacement; also writes an
          example predicted-vs-true trace
  lstm    bi-LSTM on all five sensors x seeds

Seeds change network initialisation, training-batch sampling and noise, and the test-set noise
realisation. The subject split is fixed (results/split.json).
"""
from __future__ import annotations

import csv
import itertools
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .processing import DOFS, SENSOR_SHORT, SENSORS
from .train import Config, Data, eval_inputs, make_model, metrics, predict, ridge_xy, train_deep, train_ridge

ALL_SUBSETS = [c for k in range(1, 6) for c in itertools.combinations(SENSORS, k)]


def parse_code(code: str) -> tuple:
    return tuple(s for s in SENSORS if SENSOR_SHORT[s] in code)


# A well-chosen set of configurations for the (expensive) dedicated-TCN study: every single
# sensor, the arm-only and arm+trunk pairs/triples, and the larger sets.
CORE_TCN = [parse_code(c) for c in (
    "T", "U", "F", "H",
    "UF", "UH", "FH", "TU", "TF",
    "TUF", "UFH", "TFH", "PUF",
    "TUFH", "PUFH",
    "PTUFH",
)]

DROP_P = 0.3                       # per-sensor drop probability for sensor-dropout augmentation
PLACE_ROT, PLACE_SHIFT = 30.0, 0.03  # placement augmentation: up to 30 deg and 3 cm
ROT_LEVELS = (0, 10, 20, 30, 45)   # test-time mounting rotation (deg)
SHIFT_LEVELS = (2, 4, 6)           # test-time position shift (cm)


def code(sensors) -> str:
    return "".join(SENSOR_SHORT[s] for s in sensors)


def row(base: dict, rmse, r, geo) -> dict:
    d = dict(base)
    for i, n in enumerate(DOFS):
        d[f"rmse_{n}"] = round(float(rmse[i]), 3)
    d["rmse_mean"] = round(float(np.mean(rmse)), 3)
    for i, n in enumerate(DOFS):
        d[f"r_{n}"] = round(float(r[i]), 4)
    d["r_mean"] = round(float(np.mean(r)), 4)
    d["shoulder_geodesic_rms"] = round(float(geo), 3)
    return d


class Writer:
    """Append rows and rewrite the CSV after each one (partial results survive interruption)."""

    def __init__(self, path):
        self.path = path
        self.rows = []

    def add(self, d):
        self.rows.append(d)
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)


@dataclass
class Ctx:
    data: Data
    results_dir: str
    models_dir: str
    device: str
    seeds: list
    steps: int
    ridge_subsets: list = field(default_factory=lambda: list(ALL_SUBSETS))
    tcn_subsets: list = field(default_factory=lambda: list(CORE_TCN))
    log: callable = print
    _te: dict = field(default_factory=dict)

    def res(self, name):
        return os.path.join(self.results_dir, name)

    def test_inputs(self, seed, **kw):
        if not kw:
            if seed not in self._te:
                self._te[seed] = eval_inputs(self.data.test, seed=10_000 + seed)
            return self._te[seed]
        return eval_inputs(self.data.test, seed=10_000 + seed, **kw)

    @property
    def truth(self):
        return [t.angles for t in self.data.test]


def stage_ridge(ctx: Ctx):
    w = Writer(ctx.res("ridge_subsets.csv"))
    val = eval_inputs(ctx.data.val, seed=999)
    for seed in ctx.seeds:
        te = ctx.test_inputs(seed)
        for sub in ctx.ridge_subsets:
            m = train_ridge(ctx.data, sub, seed, val)
            X, Y = ridge_xy(te, ctx.data.test, ctx.data, sub)
            rmse, r, geo = metrics([m.predict(x) for x in X], Y)
            w.add(row(dict(model="ridge", sensors=code(sub), n_sensors=len(sub), seed=seed, alpha=m.alpha), rmse, r, geo))
        ctx.log(f"ridge seed {seed}: {len(ctx.ridge_subsets)} subsets done")


def _fit_eval(ctx: Ctx, cfg: Config, writer: Writer, tag: str):
    model, _ = train_deep(cfg, ctx.data, device=ctx.device, log=ctx.log)
    os.makedirs(ctx.models_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ctx.models_dir, f"{tag}_{cfg.model}_{code(cfg.sensors)}_s{cfg.seed}.pt"))
    rmse, r, geo = metrics(predict(model, ctx.data, cfg, ctx.test_inputs(cfg.seed), device=ctx.device), ctx.truth)
    writer.add(row(dict(model=cfg.model, sensors=code(cfg.sensors), n_sensors=len(cfg.sensors), seed=cfg.seed, train_aug=tag), rmse, r, geo))
    return model


def stage_tcn(ctx: Ctx):
    w = Writer(ctx.res("tcn_subsets.csv"))
    for seed in ctx.seeds:
        for sub in ctx.tcn_subsets:
            _fit_eval(ctx, Config(model="tcn", sensors=sub, steps=ctx.steps, seed=seed), w, "nominal")


def stage_lstm(ctx: Ctx):
    w = Writer(ctx.res("lstm_full.csv"))
    for seed in ctx.seeds:
        _fit_eval(ctx, Config(model="lstm", steps=ctx.steps, seed=seed), w, "nominal")


def _load_or_train_nominal(ctx: Ctx, seed: int, writer: Writer):
    cfg = Config(model="tcn", steps=ctx.steps, seed=seed)
    p = os.path.join(ctx.models_dir, f"nominal_tcn_PTUFH_s{seed}.pt")
    if os.path.exists(p):
        m = make_model(cfg, len(DOFS)).to(ctx.device)
        m.load_state_dict(torch.load(p, map_location=ctx.device))
        return cfg, m
    return cfg, _fit_eval(ctx, cfg, writer, "nominal")


def stage_robust(ctx: Ctx):
    w_train = Writer(ctx.res("robust_models.csv"))
    w_drop = Writer(ctx.res("dropout_robustness.csv"))
    w_place = Writer(ctx.res("placement_robustness.csv"))
    for seed in ctx.seeds:
        models = {"nominal": _load_or_train_nominal(ctx, seed, w_train)}
        cfg = Config(model="tcn", steps=ctx.steps, seed=seed, sensor_dropout=DROP_P)
        models["sensor-dropout"] = (cfg, _fit_eval(ctx, cfg, w_train, "dropout"))
        cfg = Config(model="tcn", steps=ctx.steps, seed=seed, place_rot_deg=PLACE_ROT, place_shift_m=PLACE_SHIFT)
        models["placement-aug"] = (cfg, _fit_eval(ctx, cfg, w_train, "placement"))
        te = ctx.test_inputs(seed)

        # (a) test-time sensor dropout: every non-empty subset of the five sensors stays available
        for name, (cfg, m) in models.items():
            for present in ALL_SUBSETS:
                rmse, r, geo = metrics(predict(m, ctx.data, cfg, te, present=present, device=ctx.device), ctx.truth)
                w_drop.add(row(dict(train=name, seed=seed, available=code(present), n_available=len(present)), rmse, r, geo))

        # (b) test-time misplacement of all sensors: mounting rotation sweep, position-shift sweep
        sweeps = [("rotation_deg", v, dict(rot_deg=float(v))) for v in ROT_LEVELS]
        sweeps += [("shift_cm", v, dict(shift_m=v / 100.0)) for v in SHIFT_LEVELS]
        for kind, v, kw in sweeps:
            inp = te if v == 0 else ctx.test_inputs(seed, **kw)
            for name, (cfg, m) in models.items():
                rmse, r, geo = metrics(predict(m, ctx.data, cfg, inp, device=ctx.device), ctx.truth)
                w_place.add(row(dict(train=name, seed=seed, perturbation=kind, level=v), rmse, r, geo))

        if seed == ctx.seeds[0]:
            _example_trace(ctx, *models["nominal"], te)
        ctx.log(f"robust seed {seed} done")


def _example_trace(ctx: Ctx, cfg, model, te):
    preds = predict(model, ctx.data, cfg, te, device=ctx.device)
    lens = [len(t.angles) for t in ctx.data.test]
    k = int(np.argsort(lens)[len(lens) // 2])  # median-length test sequence (not cherry-picked)
    t = ctx.data.test[k]
    with open(ctx.res("example_trace.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["subject", "trial", "side", "time_s"] + [f"true_{d}" for d in DOFS] + [f"pred_{d}" for d in DOFS])
        for i in range(len(t.angles)):
            wr.writerow([t.subject, t.trial, "right" if t.side == 0 else "left", round(i / 60, 4)]
                        + [round(float(x), 3) for x in t.angles[i]] + [round(float(x), 3) for x in preds[k][i]])


STAGES = {"ridge": stage_ridge, "tcn": stage_tcn, "robust": stage_robust, "lstm": stage_lstm}


def run(ctx: Ctx, stages=("ridge", "tcn", "robust", "lstm")):
    for s in stages:
        t0 = time.time()
        ctx.log(f"=== stage {s}")
        STAGES[s](ctx)
        ctx.log(f"=== stage {s} finished in {time.time() - t0:.0f}s")
