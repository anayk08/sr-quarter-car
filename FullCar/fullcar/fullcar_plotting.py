"""
Matplotlib figures of a full-car run (no GUI needed: saves a PNG).
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .fullcar import SHORT

COLORS = {"FL": "#1f5fbf", "FR": "#69a3f2", "RL": "#d9661f", "RR": "#f2a869"}
BODY = {"heave": "#222222", "pitch": "#1f5fbf", "roll": "#c23b3b"}


def plot_full_car(evaluation, title, path):
    """3 x 3 overview of one run, saved to `path`."""

    r = evaluation.result
    t = r.time

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    def corners(ax, values, scale, ylabel, heading):
        for name, v in zip(SHORT, values):
            ax.plot(t, v * scale, color=COLORS[name], label=name, lw=1.3)
        ax.set_title(heading, fontsize=10, loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    # Body motion
    ax = axes[0, 0]
    ax.plot(t, r.heave * 1000, color=BODY["heave"], label="heave (mm)")
    ax.set_ylabel("heave (mm)")
    ax2 = ax.twinx()
    ax2.plot(t, np.degrees(r.pitch), color=BODY["pitch"], label="pitch (deg, + nose up)")
    ax2.plot(t, np.degrees(r.roll), color=BODY["roll"], label="roll (deg, + left up)")
    ax2.set_ylabel("deg")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="best")
    ax.set_title("body: heave, pitch, roll", fontsize=10, loc="left")
    ax.grid(alpha=0.3)

    corners(axes[0, 1], [c.suspension_travel for c in r.corners], 1000,
            "mm (+ rebound)", "suspension travel at the wheel")
    corners(axes[0, 2], [c.contact_force for c in r.corners], 1,
            "N", "tire load (0 = in the air)")
    axes[0, 2].legend(fontsize=8, ncol=4)

    corners(axes[1, 0], [c.ride_height for c in r.corners], 1000,
            "mm", "ride height at each corner")
    corners(axes[1, 1], [c.sprung_acceleration for c in r.corners], 1 / 9.81,
            "g", "body vertical acceleration at each corner")
    corners(axes[1, 2], [c.road_displacement for c in r.corners], 1000,
            "mm", "road under each tire")

    # Longitudinal / lateral
    ax = axes[2, 0]
    ax.plot(t, r.speed, color="#222222", label="speed (m/s)")
    ax.set_ylabel("m/s")
    ax2 = ax.twinx()
    ax2.plot(t, r.longitudinal_acceleration / 9.81, color="#1f5fbf", label="long. accel (g)")
    ax2.plot(t, r.lateral_acceleration / 9.81, color="#c23b3b", label="lat. accel (g, + left turn)")
    ax2.set_ylabel("g")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="best")
    ax.set_title("speed and accelerations", fontsize=10, loc="left")
    ax.grid(alpha=0.3)

    corners(axes[2, 1], list(r.slip), 100, "%", "wheel slip")

    ax = axes[2, 2]
    ax.plot(t, r.downforce, color="#1f5fbf", label="downforce")
    ax.plot(t, r.drag, color="#c23b3b", label="drag")
    ax.plot(t, r.tractive_force, color="#222222", label="drive force", ls="--")
    ax.set_ylabel("N (whole car)")
    ax.legend(fontsize=8)
    ax.set_title("aero and drive", fontsize=10, loc="left")
    ax.grid(alpha=0.3)

    for ax in axes[2]:
        ax.set_xlabel("time (s)")

    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_textbook(path):
    """The chapter's Figs 12.4, 12.6, 12.8 / 12.9 recomputed from its equations."""

    from . import textbook

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    fig.suptitle("Jazar & Marzbani ch. 12, recomputed from equations 12.18 - 12.31",
                 fontsize=12, fontweight="bold")

    names = ("x (bounce)", "phi (roll)", "theta (pitch)", "x1 FL", "x2 FR", "x3 RL", "x4 RR")
    colors = ("#222222", "#c23b3b", "#1f5fbf", "#1f5fbf", "#69a3f2", "#d9661f", "#f2a869")

    for ax, (heading, runner) in zip(axes.flat, (
        ("Example 171: 0.1 m step under all wheels (Fig 12.4)", textbook.example_171_step),
        ("Example 172: step, rear wheels l / v later (Fig 12.6)", textbook.example_172_lagged_step),
        ("Example 173: bump under the right wheels (Fig 12.8)", textbook.example_173_one_side_bump),
    )):
        t, x = runner()
        for k in range(7):
            ax.plot(t, x[k], color=colors[k], label=names[k], lw=1.2, ls="-" if k < 3 or k % 2 else "--")
        ax.set_title(heading, fontsize=10, loc="left")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("m, rad")
        ax.grid(alpha=0.3)

    axes[0, 0].legend(fontsize=8, ncol=2)

    ax = axes[1, 1]
    f, _ = textbook.natural_frequencies(textbook.TextbookCar())
    ax.axis("off")
    rows = [[f"{k + 1}", f"{ours:.3f}", f"{book:.3f}"] for k, (ours, book) in enumerate(zip(f, textbook.EXAMPLE_174_HZ))]
    table = ax.table(cellText=rows, colLabels=["mode", "computed (Hz)", "book (Hz)"], loc="center")
    table.scale(1, 1.5)
    ax.set_title("Example 174: natural frequencies", fontsize=10, loc="left")

    fig.savefig(path, dpi=110)
    plt.close(fig)
