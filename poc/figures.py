"""Charts of this proof of concept, drawn from results/*.json. No measured number is typed here."""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure

from .results import ResultReader

FigureBuilder = Callable[[ResultReader], Figure]

NAVY, ORANGE, TEAL, GOLD, GREY, PURPLE, PINK = (
    "#0F3F7D",
    "#E8743B",
    "#1B9E8A",
    "#D9A400",
    "#8A94A0",
    "#7B5EA7",
    "#C2417A",
)
INK, MUTED, GRID, AXIS = "#191919", "#5F6B7A", "#E6E9ED", "#C2C8D0"

INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": [
            f for f in ("Inter", "Arial", "Helvetica Neue", "DejaVu Sans") if f in INSTALLED
        ],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2.2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)

SHORT = {
    "naive": "Naive JEPA",
    "ema": "I-JEPA (EMA)",
    "vicreg": "JEPA + VICReg",
    "lejepa": "LeJEPA (SIGReg)",
}
KIND_COLOR = {"naive": GREY, "ema": ORANGE, "vicreg": PURPLE, "lejepa": NAVY}
CLOUD_COLOR = {"collapsed": GREY, "anisotropic": ORANGE, "isotropic": NAVY}
CLOUD_LABEL = {
    "collapsed": "Collapsed",
    "anisotropic": "Anisotropic (stretched)",
    "isotropic": "Isotropic N(0, I)",
}


def draw_all(
    results: ResultReader, folder: Path, figures: Mapping[str, FigureBuilder] | None = None
) -> Iterator[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in (FIGURES if figures is None else figures).items():
        figure = draw(results)
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=150, facecolor="white")
        plt.close(figure)
        yield path


def _titled(fig: Figure, title: str, note: str, top: float = 0.84) -> Figure:
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.text(0.015, 0.975, title, fontsize=14.5, weight="bold", va="top", color=INK)
    fig.text(0.015, 0.905, note, fontsize=10.5, color=MUTED, va="top")
    return fig


def machine(results: ResultReader) -> Figure:
    m = results.load("00_machine")
    dc = m["device_check"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    labels = ["CPU", "Apple GPU (MPS)"]
    vals = [dc["cpu_seconds"], dc.get("mps_seconds", 0.0)]
    bars = ax.bar(labels, vals, color=[GREY, NAVY], width=0.55)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.2f} s", ha="center")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("Seconds")
    ax.set_title(f"{dc['steps']} training steps, batch {dc['batch']}", fontsize=11.5, loc="left")

    ax = axes[1]
    ax.axis("off")
    rows = [
        ("Processor", m["cpu"]),
        ("Memory", f"{m['memory_gb']} GB"),
        ("System", f"{m['os']} {m['os_version']}"),
        ("Python", m["python"]),
        ("PyTorch", m["torch"]),
        ("NumPy", m["numpy"]),
        ("Device used for experiments", m["device"]),
        ("CPU threads", str(m["threads_used"])),
        ("CPU / MPS time ratio", f"{dc['mps_speedup']:.2f}"),
    ]
    for i, (k, v) in enumerate(rows):
        y = 0.95 - i * 0.105
        ax.text(0.02, y, k, fontsize=11.5, color=MUTED, va="center")
        ax.text(0.55, y, str(v), fontsize=11.5, color=INK, va="center", weight="bold")
    ax.set_title("Machine and library versions", fontsize=11.5, loc="left")
    return _titled(
        fig,
        "The machine behind the measurements",
        "Left: time for the same small LeJEPA training on the CPU and on the Apple GPU. "
        "Right: versions recorded in results/00_machine.json.",
    )


def by_hand_sigreg(results: ResultReader) -> Figure:
    d = results.load("01_by_hand")
    clouds = d["clouds"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

    for j, c in enumerate(clouds):
        ax = axes[0, j]
        pts = np.array(c["points_2d"])
        ax.scatter(
            pts[:, 0], pts[:, 1], s=9, color=CLOUD_COLOR[c["cloud"]], alpha=0.7, linewidths=0
        )
        ax.set_xlim(-9, 9)
        ax.set_ylim(-9, 9)
        ax.set_aspect("equal")
        ax.set_title(
            f"{CLOUD_LABEL[c['cloud']]}\nSIGReg = {c['sigreg']:.4f}", fontsize=11.5, loc="left"
        )
        ax.set_xlabel("First embedding coordinate")
        if j == 0:
            ax.set_ylabel("Second embedding coordinate")

    ax = axes[1, 0]
    names = [CLOUD_LABEL[c["cloud"]] for c in clouds]
    vals = [c["sigreg"] for c in clouds]
    bars = ax.bar(names, vals, color=[CLOUD_COLOR[c["cloud"]] for c in clouds], width=0.6)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.4f}", ha="center")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_ylabel("SIGReg (mean Epps-Pulley)")
    ax.set_title("SIGReg over 64 random slices", fontsize=11.5, loc="left")
    ax.tick_params(axis="x", labelsize=10)

    ax = axes[1, 1]
    bins = np.linspace(-9, 9, 55).tolist()
    for c in clouds:
        ax.hist(
            c["projection_first_axis"],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.2,
            color=CLOUD_COLOR[c["cloud"]],
            label=CLOUD_LABEL[c["cloud"]],
        )
    xs = np.linspace(-9, 9, 300)
    ax.plot(
        xs, np.exp(-(xs**2) / 2) / np.sqrt(2 * np.pi), color=INK, linestyle="--", label="N(0, 1)"
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 30)
    ax.set_xlabel("Projection on the first axis")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("One 1D projection of each cloud", fontsize=11.5, loc="left")
    ax.legend(fontsize=9.5, loc="upper right")

    ax = axes[1, 2]
    for c in clouds:
        ts = [r["t"] for r in c["cf_table"]]
        ax.plot(
            ts,
            [r["ecf_real"] for r in c["cf_table"]],
            marker="o",
            color=CLOUD_COLOR[c["cloud"]],
            label=CLOUD_LABEL[c["cloud"]],
        )
    ts = [r["t"] for r in clouds[0]["cf_table"]]
    ax.plot(
        ts,
        [r["gaussian_cf"] for r in clouds[0]["cf_table"]],
        color=INK,
        linestyle="--",
        marker="x",
        label="Gaussian exp(-t\u00b2/2)",
    )
    ax.set_xlabel("Frequency t")
    ax.set_ylabel("Real part of characteristic function")
    ax.set_title("Empirical vs Gaussian characteristic function", fontsize=11.5, loc="left")
    ax.legend(fontsize=9.5, loc="upper right")
    col = d["collapse"]
    return _titled(
        fig,
        "Collapse is free for prediction, but SIGReg sees it",
        "Top: three clouds of embeddings. Bottom: the SIGReg score, one projected histogram, "
        "and the characteristic functions. "
        f"A constant embedding gives prediction MSE {col['mse_collapsed']:.4f}.",
        top=0.88,
    )


def collapse_vs_sigreg(results: ResultReader) -> Figure:
    d = results.load("02_collapse_vs_sigreg")
    rows = d["rows"]
    labels = [SHORT[r["kind"]] for r in rows]
    colors = [KIND_COLOR[r["kind"]] for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.4))
    panels = [
        ("probe_accuracy", "Frozen linear probe accuracy", False),
        ("std_mean", "Mean embedding std", True),
        ("effective_rank", "Effective rank", False),
        ("epps_pulley", "Epps-Pulley statistic", True),
    ]
    for ax, (key, title, log) in zip(axes, panels, strict=True):
        vals = [r[key] for r in rows]
        bars = ax.bar(labels, vals, color=colors, width=0.62)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(min(vals) / 3, max(vals) * 6)
        else:
            ax.set_ylim(0, max(vals) * 1.22)
        for b, v in zip(bars, vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v * 1.15 if log else v + max(vals) * 0.02,
                f"{v:.4f}",
                ha="center",
                fontsize=10,
            )
        ax.set_title(title, fontsize=11.5, loc="left")
        ax.tick_params(axis="x", labelsize=9.5, rotation=12)
    axes[0].axhline(d["chance_accuracy"], color=INK, linestyle=":", linewidth=1.4)
    axes[0].text(3.45, d["chance_accuracy"] + 0.02, "chance 0.10", ha="right", fontsize=9.5)
    return _titled(
        fig,
        "Collapse and stabilization on real 8x8 digits",
        f"Four ways to train the same masked-patch JEPA for {d['steps']} steps, "
        f"with {int(d['mask_ratio'] * 100)}% of patches masked. "
        f"Probe accuracy is on {d['n_test']} held-out digits.",
    )


def pixel_vs_latent_distractors(results: ResultReader) -> Figure:
    d = results.load("03_pixel_vs_latent_distractors")
    rows = d["rows"]
    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1], hspace=0.42)
    ax = fig.add_subplot(gs[0, :3])
    levels = [r["level"] for r in rows]
    ax.plot(levels, [r["ae"] for r in rows], marker="o", color=ORANGE, label="Pixel reconstruction")
    ax.plot(levels, [r["lejepa"] for r in rows], marker="o", color=NAVY, label="LeJEPA")
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Clutter level (std of random 2x2 background tiles)")
    ax.set_ylabel("Linear probe R\u00b2 of object position")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xticks(levels)
    ax.legend(loc="center left")
    ax.set_title("Recovering the object position from frozen embeddings", fontsize=11.5, loc="left")

    ax = fig.add_subplot(gs[0, 3:])
    ax.axis("off")
    text = [
        "World: an 8x8 grid.",
        "A 4x4 shape moves under",
        "4 actions (up, down, left, right).",
        "",
        "Background: random 2x2 tiles,",
        "resampled every frame, so the",
        "background cannot be predicted.",
        "",
        "Pixel model: autoencoder, decoder",
        f"bottleneck {d['bottleneck']}, embedding {d['dim']}.",
        f"LeJEPA: latent prediction, lambda {d['lam']}.",
    ]
    for i, line in enumerate(text):
        ax.text(0.02, 0.98 - i * 0.085, line, fontsize=11, va="top", color=INK)
    ax.set_title("The stochastic-distractor world", fontsize=11.5, loc="left")

    for j, r in enumerate(rows):
        ax = fig.add_subplot(gs[1, j])
        img = np.array(r["frames"][0]).reshape(8, 8)
        ax.imshow(img, cmap="gray", vmin=-3, vmax=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"Clutter {r['level']:g}", fontsize=11)
    fig.subplots_adjust(top=0.80, bottom=0.06, left=0.06, right=0.98)
    fig.text(
        0.015,
        0.975,
        "Why predict in latent space, not pixel space",
        fontsize=14.5,
        weight="bold",
        va="top",
        color=INK,
    )
    fig.text(
        0.015,
        0.925,
        "Pixel reconstruction spends its limited latent capacity on unpredictable clutter. "
        "LeJEPA predicts the next embedding and keeps the object position readable.",
        fontsize=10.5,
        color=MUTED,
        va="top",
    )
    return fig


def sigreg_lambda_and_slices(results: ResultReader) -> Figure:
    d = results.load("04_sigreg_lambda_and_slices")
    lam = d["lambda_rows"]
    sl = d["slice_rows"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    xs = [r["lam"] for r in lam]
    labels = [f"{x:g}" for x in xs]
    panels = [
        ("probe_accuracy", "Linear probe accuracy"),
        ("effective_rank", "Effective rank"),
        ("epps_pulley", "Epps-Pulley statistic"),
    ]
    for j, (key, title) in enumerate(panels):
        ax = axes[0, j]
        vals = [r[key] for r in lam]
        ax.plot(range(len(xs)), vals, marker="o", color=NAVY)
        for i, v in enumerate(vals):
            ax.annotate(
                f"{v:.4f}",
                (i, v),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=9,
            )
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(labels)
        ax.set_xlabel("lambda (SIGReg weight)")
        ax.set_title(f"{title} vs lambda", fontsize=11.5, loc="left")
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.25 + 1e-6
        ax.set_ylim(lo - pad, hi + pad * 1.4)

        ax = axes[1, j]
        ms = [r["slices"] for r in sl]
        vals = [r[key] for r in sl]
        ax.plot(range(len(ms)), vals, marker="s", color=TEAL)
        for i, v in enumerate(vals):
            ax.annotate(
                f"{v:.4f}",
                (i, v),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=9,
            )
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_xlabel("Number of random slices M")
        ax.set_title(f"{title} vs slices", fontsize=11.5, loc="left")
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.25 + 1e-6
        ax.set_ylim(lo - pad, hi + pad * 1.4)
    return _titled(
        fig,
        "SIGReg: one trade-off knob, and the number of slices",
        f"Top: sweeping lambda with {d['lambda_slices']} slices (lambda 0 is naive JEPA). "
        f"Bottom: sweeping the slice count M at lambda {d['slice_lambda']}. "
        f"Digits, {d['steps']} steps.",
        top=0.88,
    )


def context_masking_ratio(results: ResultReader) -> Figure:
    d = results.load("05_context_masking_ratio")
    rows = d["rows"]
    xs = list(range(len(rows)))
    labels = [f"{r['mask_ratio'] * 100:g}%\n({r['visible_patches']} visible)" for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    panels = [
        ("probe_accuracy", "Linear probe accuracy", NAVY),
        ("effective_rank", "Effective rank", TEAL),
        ("epps_pulley", "Epps-Pulley statistic", ORANGE),
    ]
    for ax, (key, title, color) in zip(axes, panels, strict=True):
        vals = [r[key] for r in rows]
        ax.plot(xs, vals, marker="o", color=color)
        for i, v in enumerate(vals):
            ax.annotate(
                f"{v:.4f}",
                (i, v),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=9.5,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Masked patches")
        ax.set_title(title, fontsize=11.5, loc="left")
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.3 + 1e-6
        ax.set_ylim(lo - pad, hi + pad * 1.5)
        ax.set_xlim(-0.4, len(xs) - 0.6)
    return _titled(
        fig,
        "Masking ratio and representation quality",
        f"LeJEPA on real 8x8 digits, {d['steps']} steps, lambda {d['lam']}. "
        "The image has 16 patches of 2x2 pixels.",
    )


def latent_rollout(results: ResultReader) -> Figure:
    d = results.load("06_latent_rollout")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    colors = {"lejepa": NAVY, "pixel": ORANGE}
    for m in d["models"]:
        hs = [r["horizon"] for r in m["rows"]]
        vs = [r["position_r2"] for r in m["rows"]]
        ax.plot(hs, vs, marker="o", color=colors[m["kind"]], label=m["model"])
        for h in d["horizons"]:
            v = m["rows"][h - 1]["position_r2"]
            dy = 10 if m["kind"] == "lejepa" else -16
            ax.annotate(
                f"{v:.4f}",
                (h, v),
                textcoords="offset points",
                xytext=(0, dy),
                ha="center",
                fontsize=9,
            )
    ax.set_xlabel("Rollout horizon (steps)")
    ax.set_ylabel("Linear probe R\u00b2 of object position")
    ax.set_xticks(range(1, 9))
    ax.set_ylim(0.4, 1.05)
    ax.legend(loc="center left")
    ax.set_title(
        f"Position readout after rolling actions forward, clutter {d['level']}",
        fontsize=11.5,
        loc="left",
    )

    ax = axes[1]
    names = [m["model"].replace(" world model", "\nworld model") for m in d["models"]]
    vals = [m["probe_r2_on_real_frames"] for m in d["models"]]
    bars = ax.bar(names, vals, color=[colors[m["kind"]] for m in d["models"]], width=0.55)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Probe R\u00b2 on real frames")
    ax.set_title("Encoder probe before any rollout", fontsize=11.5, loc="left")
    return _titled(
        fig,
        "Action-conditioned world-model rollout",
        "LeJEPA rolls the latent forward with z(t+1) = g(z(t), a(t)). "
        "The pixel model predicts the next frame and feeds it back. "
        f"{d['n_rollout']} rollouts, clutter level {d['level']}.",
    )


FIGURES: dict[str, FigureBuilder] = {
    "machine": machine,
    "by_hand_sigreg": by_hand_sigreg,
    "collapse_vs_sigreg": collapse_vs_sigreg,
    "pixel_vs_latent_distractors": pixel_vs_latent_distractors,
    "sigreg_lambda_and_slices": sigreg_lambda_and_slices,
    "context_masking_ratio": context_masking_ratio,
    "latent_rollout": latent_rollout,
}
