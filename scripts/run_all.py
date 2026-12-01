"""One command for the whole study: download -> virtual-IMU synthesis -> training -> evaluation ->
CSV tables and figures in results/.

    python scripts/run_all.py                 # full run (GPU recommended, ~45-60 min on a Colab T4)
    python scripts/run_all.py --smoke         # tiny CPU smoke test on 6 trials (< 2 min)

Stages can be selected with --stages (download build ridge tcn robust lstm figures).
"""
import argparse
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

ALL_STAGES = ["download", "build", "ridge", "tcn", "robust", "lstm", "figures"]
# smoke test: one trial from each of six different performers, truncated to 400 frames (6.7 s)
SMOKE_TRIALS = {2: [5], 5: [2], 6: [2], 13: [7], 14: [4], 15: [6]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="default: data/ (smoke: data/smoke)")
    ap.add_argument("--raw-dir", default=None, help="default: <data-dir>/raw")
    ap.add_argument("--results-dir", default=None, help="default: results/ (smoke: results_smoke/)")
    ap.add_argument("--stages", nargs="+", default=ALL_STAGES, choices=ALL_STAGES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1500, help="training steps per deep model (batch 64, 128-sample windows)")
    ap.add_argument("--tcn-subsets", choices=["core", "all"], default="core",
                    help="dedicated-TCN study on 16 chosen subsets (core) or all 31 (all, ~2x longer)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    ap.add_argument("--workers", type=int, default=2, help="processes for dataset building")
    ap.add_argument("--download-workers", type=int, default=12)
    ap.add_argument("--delete-raw", action="store_true", help="delete raw ASF/AMC files after processing")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end check (6 trials, 5 steps, 1 seed, CPU)")
    a = ap.parse_args()

    import torch

    from imu2ja import cmu, dataset, experiments, figures
    from imu2ja.processing import SENSORS
    from imu2ja.train import Data

    torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    trials_dict, max_frames, n_test, n_val = cmu.TRIALS, None, 6, 4
    ridge_subsets = list(experiments.ALL_SUBSETS)
    tcn_subsets = list(experiments.ALL_SUBSETS if a.tcn_subsets == "all" else experiments.CORE_TCN)
    if a.smoke:
        trials_dict, max_frames, n_test, n_val = SMOKE_TRIALS, 400, 1, 1
        a.seeds, a.steps = [0], 5
        if a.device == "auto":
            device = "cpu"
        full = tuple(SENSORS)
        ridge_subsets = [("upperarm",), full]
        tcn_subsets = [("upperarm",), full]

    a.data_dir = a.data_dir or os.path.join(ROOT, "data", "smoke" if a.smoke else "")
    a.results_dir = a.results_dir or os.path.join(ROOT, "results_smoke" if a.smoke else "results")
    raw_dir = a.raw_dir or os.path.join(a.data_dir, "raw")
    npz = os.path.join(a.data_dir, "processed", "dataset.npz")
    models_dir = os.path.join(a.data_dir, "models")
    os.makedirs(a.results_dir, exist_ok=True)
    log_f = open(os.path.join(a.results_dir, "run_log.txt"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    t_start = time.time()
    log(f"device={device} torch={torch.__version__} seeds={a.seeds} steps={a.steps} smoke={a.smoke} "
        f"tcn_subsets={len(tcn_subsets)} ridge_subsets={len(ridge_subsets)}")

    if "download" in a.stages:
        log(f"downloading CMU mocap trials to {raw_dir}")
        cmu.download(raw_dir, workers=a.download_workers, trials_dict=trials_dict)
    if "build" in a.stages:
        log("synthesising virtual IMU kinematics and joint angles")
        os.makedirs(os.path.dirname(npz), exist_ok=True)
        dataset.build(raw_dir, npz, workers=a.workers, trials_dict=trials_dict, max_frames=max_frames)
        trials, z = dataset.load(npz)
        split, groups = dataset.make_split(z["subjects"], z["bone_lengths"], n_test=n_test, n_val=n_val)
        dataset.save_split(os.path.join(a.results_dir, "split.json"), split, groups)
        inv = {}
        for s, g in groups.items():
            inv.setdefault(g, []).append(s)
        log(f"{len(groups)} CMU subject IDs, {len(inv)} identity groups; merged (same skeleton): "
            f"{[v for v in inv.values() if len(v) > 1]}")
        for r in dataset.summarize(trials, split, groups, os.path.join(a.results_dir, "dataset_summary.csv")):
            log(f"  {r['split']}: {r['n_subjects']} subjects, {r['n_trials']} trials, {r['minutes_per_arm']} min per arm")
        if a.delete_raw:
            shutil.rmtree(raw_dir, ignore_errors=True)

    exp_stages = [s for s in ("ridge", "tcn", "robust", "lstm") if s in a.stages]
    if exp_stages:
        trials, _ = dataset.load(npz)
        with open(os.path.join(a.results_dir, "split.json")) as f:
            split = {int(k): v for k, v in json.load(f)["split"].items()}
        data = Data(trials, split)
        log(f"sequences train/val/test: {len(data.train)}/{len(data.val)}/{len(data.test)}; "
            f"excluded by quality rule: {data.excluded}")
        ctx = experiments.Ctx(data=data, results_dir=a.results_dir, models_dir=models_dir, device=device,
                              seeds=a.seeds, steps=a.steps, ridge_subsets=ridge_subsets, tcn_subsets=tcn_subsets, log=log)
        experiments.run(ctx, exp_stages)
    if "figures" in a.stages:
        figures.main(a.results_dir)
        log(f"figures written to {os.path.join(a.results_dir, 'figures')}")
    log(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
