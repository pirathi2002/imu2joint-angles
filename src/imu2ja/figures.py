"""Aggregate result CSVs (mean +- std over seeds) and draw the figures in results/figures/."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DOFS = ["shoulder_flexion", "shoulder_abduction", "shoulder_int_rotation", "elbow_flexion", "forearm_pronation"]
DOF_LABEL = ["Shoulder\nflexion", "Shoulder\nabduction", "Shoulder\nint. rotation", "Elbow\nflexion", "Forearm\npronation"]
METRICS = [f"rmse_{d}" for d in DOFS] + ["rmse_mean", "r_mean", "shoulder_geodesic_rms"]

# categorical slots (fixed order) and text inks
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
})


def agg(df, keys):
    g = df.groupby(keys)[METRICS]
    m, s = g.mean(), g.std(ddof=1)
    out = m.round(2).astype(str) + " ± " + s.round(2).astype(str)
    out["n_seeds"] = df.groupby(keys).size()
    return m, s, out.reset_index()


def main(RES: str):
    FIG = os.path.join(RES, "figures")
    os.makedirs(FIG, exist_ok=True)
    ridge = pd.read_csv(os.path.join(RES, "ridge_subsets.csv"))
    tcn = pd.read_csv(os.path.join(RES, "tcn_subsets.csv"))
    lstm = pd.read_csv(os.path.join(RES, "lstm_full.csv"))
    NS = tcn.seed.nunique()
    drop = pd.read_csv(os.path.join(RES, "dropout_robustness.csv"))
    place = pd.read_csv(os.path.join(RES, "placement_robustness.csv"))

    # ------------------------------------------------------------------ summary tables
    both = pd.concat([ridge.assign(model="ridge"), tcn.assign(model="tcn")])
    m_sub, s_sub, t_sub = agg(both, ["model", "n_sensors", "sensors"])
    t_sub.to_csv(os.path.join(RES, "summary_sensor_subsets.csv"), index=False)
    full = pd.concat([ridge[ridge.sensors == "PTUFH"], tcn[tcn.sensors == "PTUFH"], lstm])
    _, _, t_full = agg(full, ["model"])
    t_full.to_csv(os.path.join(RES, "summary_models_all_sensors.csv"), index=False)
    _, _, t_drop = agg(drop, ["train", "n_available"])
    t_drop.to_csv(os.path.join(RES, "summary_dropout.csv"), index=False)
    _, _, t_place = agg(place, ["train", "perturbation", "level"])
    t_place.to_csv(os.path.join(RES, "summary_placement.csv"), index=False)

    # ------------------------------------------------------------------ fig 1: RMSE vs number of sensors
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    rng = np.random.default_rng(0)
    for model, col, lab, dx in (("ridge", C2, "Ridge (lagged features)", -0.12), ("tcn", C1, "TCN", 0.12)):
        mm = m_sub.loc[model]["rmse_mean"].reset_index()
        ax.scatter(mm.n_sensors + dx + rng.uniform(-0.05, 0.05, len(mm)), mm.rmse_mean, s=16, color=col, alpha=0.55,
                   edgecolor="white", linewidth=0.5, label=f"{lab}: each subset")
        best = mm.loc[mm.groupby("n_sensors").rmse_mean.idxmin()]
        ax.plot(best.n_sensors + dx, best.rmse_mean, color=col, lw=2, marker="o", ms=5, label=f"{lab}: best subset")
        if model == "tcn":
            for _, r in best.iterrows():
                ax.annotate(r.sensors, (r.n_sensors + dx, r.rmse_mean), xytext=(6, -10), textcoords="offset points",
                            fontsize=7.5, color=INK)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Number of IMUs")
    ax.set_ylabel("RMSE, mean of 5 DOFs (deg)")
    ax.set_title(f"Accuracy vs. number of sensors (test subjects, mean of {NS} seeds)", fontsize=9.5, color=INK, loc="left")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.text(0.0, -0.2, "P pelvis, T thorax, U upper arm, F forearm, H hand", transform=ax.transAxes, fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rmse_vs_n_sensors.png"))
    plt.close(fig)

    # ------------------------------------------------------------------ fig 2: per-DOF heatmap (TCN, all subsets)
    mt = m_sub.loc["tcn"].reset_index().sort_values(["n_sensors", "rmse_mean"])
    vals = mt[[f"rmse_{d}" for d in DOFS] + ["rmse_mean"]].values
    fig, ax = plt.subplots(figsize=(5.6, 8.2))
    im = ax.imshow(vals, cmap="Blues", aspect="auto")
    ax.set_xticks(range(6), [l.replace("\n", " ") for l in DOF_LABEL] + ["Mean"], rotation=35, ha="right")
    ax.set_yticks(range(len(mt)), mt.sensors)
    ax.grid(False)
    vmax = vals.max()
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if vals[i, j] > 0.6 * vmax else INK)
    ax.set_ylabel("Sensor subset")
    ax.set_title("TCN test RMSE (deg) per DOF, each trained sensor subset", fontsize=9.5, color=INK, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("RMSE (deg)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "per_dof_rmse_heatmap.png"))
    plt.close(fig)

    # ------------------------------------------------------------------ fig 3: per-DOF bars, all-sensor models
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(DOFS))
    w = 0.26
    for k, (model, col, lab) in enumerate((("ridge", C2, "Ridge"), ("lstm", C3, "bi-LSTM"), ("tcn", C1, "TCN"))):
        d = full[full.model == model]
        mu = [d[f"rmse_{n}"].mean() for n in DOFS]
        sd = [d[f"rmse_{n}"].std(ddof=1) for n in DOFS]
        ax.bar(x + (k - 1) * w, mu, w - 0.03, yerr=sd, color=col, label=lab, error_kw=dict(lw=0.8, ecolor=INK2, capsize=2))
    ax.set_xticks(x, DOF_LABEL)
    ax.set_ylabel("RMSE (deg)")
    ax.set_title(f"Per-DOF error with all five IMUs (mean ± SD over {NS} seeds)", fontsize=9.5, color=INK, loc="left")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "per_dof_rmse_all_sensors.png"))
    plt.close(fig)

    # ------------------------------------------------------------------ fig 4: sensor dropout robustness
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ded = tcn.groupby(["seed", "n_sensors"]).rmse_mean.mean().reset_index().groupby("n_sensors").rmse_mean
    series = [
        ("TCN trained on all 5, no dropout aug.", C2, drop[drop.train == "nominal"].groupby(["seed", "n_available"]).rmse_mean.mean().reset_index().groupby("n_available").rmse_mean),
        ("TCN trained on all 5, sensor-dropout aug.", C1, drop[drop.train == "sensor-dropout"].groupby(["seed", "n_available"]).rmse_mean.mean().reset_index().groupby("n_available").rmse_mean),
        ("Dedicated TCN per subset (trained subsets only)", C3, ded),
    ]
    for lab, col, g in series:
        mu, sd = g.mean(), g.std(ddof=1)
        ax.errorbar(mu.index, mu.values, yerr=sd.values, color=col, lw=2, marker="o", ms=5, capsize=2, label=lab)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Number of IMUs still available at test time")
    ax.set_ylabel("RMSE, mean of 5 DOFs (deg)")
    ax.set_title("Test-time sensor dropout (averaged over all subsets of each size)", fontsize=9.5, color=INK, loc="left")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([10, 15, 20, 30, 50, 80])
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "dropout_robustness.png"))
    plt.close(fig)

    # ------------------------------------------------------------------ fig 5: placement robustness
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    labels = {"nominal": ("No placement aug.", C2), "sensor-dropout": ("Sensor-dropout aug.", C3), "placement-aug": ("Placement aug. (≤30°, ≤3 cm)", C1)}
    base = place[place.level == 0]
    for ax, kind, xl in ((axes[0], "rotation_deg", "Sensor mounting rotation at test (deg)"), (axes[1], "shift_cm", "Sensor position shift at test (cm)")):
        for tr, (lab, col) in labels.items():
            d = pd.concat([base[(base.train == tr) & (base.perturbation == "rotation_deg")].assign(perturbation=kind),
                           place[(place.train == tr) & (place.perturbation == kind) & (place.level > 0)]])
            g = d.groupby("level").rmse_mean
            ax.errorbar(g.mean().index, g.mean().values, yerr=g.std(ddof=1).values, color=col, lw=2, marker="o", ms=5, capsize=2, label=lab)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("RMSE, mean of 5 DOFs (deg)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(f"Robustness to sensor misplacement (all five IMUs, mean ± SD over {NS} seeds)", fontsize=9.5, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "placement_robustness.png"))
    plt.close(fig)

    # ------------------------------------------------------------------ fig 6: example trace
    tr = pd.read_csv(os.path.join(RES, "example_trace.csv"))
    fig, axes = plt.subplots(len(DOFS), 1, figsize=(7.0, 7.4), sharex=True)
    for ax, d, lab in zip(axes, DOFS, DOF_LABEL):
        ax.plot(tr.time_s, tr[f"true_{d}"], color=INK, lw=1.4, label="Ground truth (mocap)")
        ax.plot(tr.time_s, tr[f"pred_{d}"], color=C1, lw=1.4, label="TCN from 5 virtual IMUs")
        ax.set_ylabel(lab.replace("\n", " ") + "\n(deg)", fontsize=7.5)
        e = np.sqrt(np.mean((tr[f"true_{d}"] - tr[f"pred_{d}"]) ** 2))
        ax.text(0.995, 0.88, f"RMSE {e:.1f}°", transform=ax.transAxes, ha="right", fontsize=7.5, color=INK2)
    axes[0].legend(fontsize=7.5, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.45))
    axes[-1].set_xlabel("Time (s)")
    s0 = tr.iloc[0]
    fig.suptitle(f"Example test sequence: CMU subject {s0.subject}, trial {s0.trial}, {s0.side} arm (seed 0)", fontsize=9.5,
                 color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "example_trace.png"))
    plt.close(fig)
    print("figures and summary tables written")


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "results")
