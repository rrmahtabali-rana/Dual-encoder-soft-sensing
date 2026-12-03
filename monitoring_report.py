"""Generate the manuscript's monitoring tables and figures from model replay outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from monitoring import CHARTS, DELAY, warnings

BLUE, ORANGE, SHADE = "#246e98", "#b84e1a", "#faeab6"
PANEL_LEVELS = (0.010, 0.020, 0.025, 0.050)


def save_figure(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


def paper_tables(folder, noise, stream):
    shewhart = noise[noise.chart == "Shewhart"]
    errors = []
    counts = []

    def ratio(hits, total):
        return f"{int(hits)}/{int(total)} ({100 * hits / total:.1f}%)"

    for sigma in [None, *sorted(shewhart.sigma.unique())]:
        rows = shewhart[
            shewhart.sigma == (shewhart.sigma.min() if sigma is None else sigma)
        ].set_index("split")
        condition = "clean" if sigma is None else "noisy"
        row = {"noise_sigma": "Clean" if sigma is None else sigma}
        for split in ("calibration", "test"):
            row[f"{split}_MAE"] = rows.loc[split, f"{condition}_mae"]
            row[f"{split}_RMSE"] = np.sqrt(rows.loc[split, f"{condition}_mse"])
        errors.append(row)
        if sigma is not None:
            counts.append(
                {
                    "noise_sigma": sigma,
                    **{
                        f"{split}_timely_warning": ratio(
                            rows.loc[split, "timely_new"], rows.loc[split, "runs"]
                        )
                        for split in ("calibration", "test")
                    },
                    "test_timely_warning_with_quiet_clean_window": ratio(
                        rows.loc["test", "paired_quiet_hits"], rows.loc["test", "runs"]
                    ),
                }
            )
    pd.DataFrame(errors).to_csv(
        folder / "Table_V_prediction_errors.csv", index=False, float_format="%.5f"
    )
    pd.DataFrame(counts).to_csv(folder / "Table_VI_Shewhart.csv", index=False)
    clean = (
        stream[stream.within_horizon]
        .groupby(["split", "chart"])
        .agg(
            episodes=("new_alarm", "sum"),
            active=("warning", "sum"),
            updates=("warning", "size"),
        )
    )
    rows = []
    for chart in CHARTS:
        row = {"chart": chart}
        for split in ("calibration", "test"):
            record = clean.loc[split, chart]
            row[f"{split}_warning_episodes"] = int(record.episodes)
            row[f"{split}_updates_in_warning"] = ratio(record.active, record.updates)
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "Table_VII_clean_warnings.csv", index=False)


def detection_figure(folder, episodes):
    rates = (
        episodes.groupby(["chart", "split", "sigma", "offset"]).timely_new.mean() * 100
    )
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(8.3, 3.1))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.76, bottom=0.23, wspace=0.16)
    for ax, chart in zip(axes, CHARTS):
        for split, color, marker in [("calibration", BLUE, "o"), ("test", ORANGE, "s")]:
            group = rates.loc[chart, split].groupby("sigma").agg(["mean", "min", "max"])
            ax.fill_between(
                group.index, group["min"], group["max"], color=color, alpha=0.14, lw=0
            )
            ax.plot(
                group.index,
                group["mean"],
                color=color,
                marker=marker,
                ms=3.5,
                lw=1.2,
                label=split.capitalize(),
            )
        ax.axhline(90, color=".25", ls=":", lw=0.9, label="90% benchmark")
        ax.set(xscale="log", ylim=(-3, 104), title=chart, yticks=[0, 25, 50, 75, 100])
        ax.set_xticks([0.0025, 0.01, 0.05, 0.2], ["0.0025", "0.01", "0.05", "0.20"])
        ax.minorticks_off()
        ax.grid(axis="y", alpha=0.20)
    axes[0].set_ylabel("Timely detection (%)")
    fig.supxlabel("Input-noise standard deviation, σ (C4 units)", fontsize=10)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False
    )
    save_figure(fig, folder, "Fig_13_timely_detection")


def replay_figure(folder, clean, disturbed, limits):
    baseline = clean[clean.split == "test"].reset_index(drop=True)
    points = disturbed[
        (disturbed.split == "test")
        & (disturbed.offset == 300)
        & (disturbed.repetition == 1)
    ]
    x = np.arange(len(baseline))
    horizon = len(x) - DELAY
    review = x[:horizon] + DELAY
    actual = baseline.actual.to_numpy()
    forecast = baseline.point.to_numpy()
    error = np.abs(actual[:horizon] - forecast[:horizon])
    chart_args = (limits.center.iloc[0], limits.scale.iloc[0], limits.ucl.to_numpy())
    clean_scores, _, clean_starts = warnings(error, *chart_args)
    fig = plt.figure(figsize=(8.1, 9.2))
    outer = fig.add_gridspec(
        2, 2, left=0.09, right=0.985, top=0.91, bottom=0.055, wspace=0.17, hspace=0.24
    )
    shared = {}
    for panel, sigma in enumerate(PANEL_LEVELS):
        group = points[points.sigma == sigma].sort_values("prediction_origin")
        idx = group.prediction_origin.to_numpy() - baseline.origin.iloc[0]
        np.testing.assert_array_equal(idx, np.arange(303, horizon))
        pred = forecast[:horizon].copy()
        pred[idx] = group.perturbed_prediction
        err = np.abs(actual[:horizon] - pred)
        scores, _, starts = warnings(err, *chart_args)
        grid = outer[panel // 2, panel % 2].subgridspec(5, 1, hspace=0.18)
        axes = []
        for j, label in enumerate(["C4", "Abs. error", *CHARTS]):
            ax = fig.add_subplot(
                grid[j], sharex=axes[0] if axes else None, sharey=shared.get(j)
            )
            shared.setdefault(j, ax)
            axes.append(ax)
            ax.axvspan(299.5, 319.5, color=SHADE, alpha=0.78, lw=0)
            ax.grid(alpha=0.18, lw=0.5)
            ax.tick_params(labelsize=7, labelleft=panel % 2 == 0, labelbottom=j == 4)
            if panel % 2 == 0:
                ax.set_ylabel(label, fontsize=8)
        axes[0].set_title(
            f"({chr(97 + panel)})   σ = {sigma:.3f}",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        visible = slice(275, None)
        axes[0].plot(x[visible], actual[visible], color=".15", lw=1.1)
        axes[0].plot(x[visible], forecast[visible], color=BLUE, lw=0.9)
        axes[0].plot(x[:horizon][visible], pred[visible], color=ORANGE, ls="--", lw=0.9)
        axes[1].plot(x[:horizon][visible], error[visible], color=BLUE, lw=0.9)
        axes[1].plot(x[:horizon][visible], err[visible], color=ORANGE, ls="--", lw=0.9)
        for i, ax in enumerate(axes[2:]):
            for series, entry, color, ls, mark in [
                (clean_scores, clean_starts, BLUE, "-", BLUE),
                (scores, starts, ORANGE, "--", "#a81022"),
            ]:
                ax.plot(review, series[i], color=color, ls=ls, lw=0.9)
                ax.scatter(
                    review[entry[i]],
                    series[i, entry[i]],
                    c=mark,
                    s=15,
                    marker="x",
                    lw=0.9,
                    zorder=4,
                )
            ax.axhline(limits.ucl.iloc[i], color=".2", ls="--", lw=0.8)
        axes[-1].set(
            xlim=(275, 359),
            xticks=[280, 300, 320, 340, 359],
            xlabel="Test index (zero-based)",
        )
    handles = [
        Line2D([], [], color=".15"),
        Line2D([], [], color=BLUE),
        Line2D([], [], color=ORANGE, ls="--"),
        Patch(facecolor=SHADE),
        Line2D([], [], color=".2", ls="--"),
        Line2D([], [], color=BLUE, ls="", marker="x"),
        Line2D([], [], color="#a81022", ls="", marker="x"),
    ]
    for hs, labels, y in [
        (
            handles[:4],
            ["Measured C4", "Clean replay", "Disturbed replay", "Disturbed inputs"],
            1,
        ),
        (
            handles[4:],
            ["Fixed upper limit", "New clean warning", "New disturbed warning"],
            0.974,
        ),
    ]:
        fig.legend(
            hs,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, y),
            ncol=len(labels),
            frameon=False,
            fontsize=9,
        )
    save_figure(fig, folder, "Fig_14_monitoring_replay")


def make_report(folder):
    folder = Path(folder)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "font.size": 9,
        }
    )
    noise = pd.read_csv(folder / "noise_summary.csv")
    paper_tables(folder, noise, pd.read_csv(folder / "clean_stream.csv"))
    detection_figure(folder, pd.read_csv(folder / "episodes.csv"))
    replay_figure(
        folder,
        pd.read_csv(folder / "clean_predictions.csv"),
        pd.read_csv(folder / "perturbed_predictions.csv"),
        pd.read_csv(folder / "limits.csv").set_index("chart").loc[list(CHARTS)],
    )


def verify_monitoring(folder):
    """Compare regenerated point errors, detection counts and clean chart activity with the archived run."""
    reference = Path(__file__).resolve().parent / "reference/monitoring"

    def indexed(path, keys):
        return pd.read_csv(path).set_index(keys).sort_index()

    for name, keys, exact, approx in [
        (
            "limits",
            ["chart"],
            [],
            ["center", "scale", "ucl", "bootstrap_check_crossing_fraction"],
        ),
        (
            "noise_summary",
            ["split", "sigma", "chart"],
            ["runs", "preactive", "timely_new", "paired_quiet_hits"],
            ["clean_mae", "noisy_mae", "clean_mse", "noisy_mse"],
        ),
    ]:
        archive = indexed(reference / (name + ".csv"), keys)
        computed = indexed(folder / (name + ".csv"), keys)
        pd.testing.assert_index_equal(computed.index, archive.index)
        if exact:
            pd.testing.assert_frame_equal(computed[exact], archive[exact])
        np.testing.assert_allclose(
            computed[approx], archive[approx], rtol=1e-5, atol=1e-6
        )
    stream = pd.read_csv(folder / "clean_stream.csv")
    counts = (
        stream[stream.within_horizon]
        .groupby(["split", "chart"])
        .agg(
            updates=("warning", "size"),
            warnings=("new_alarm", "sum"),
            warning_updates=("warning", "sum"),
        )
    )
    pd.testing.assert_frame_equal(
        counts,
        indexed(reference / "clean_summary.csv", ["split", "chart"])[counts.columns],
    )
    print(
        f"Verified all nine noise levels and clean chart counts. Tables and figures: {folder}"
    )
