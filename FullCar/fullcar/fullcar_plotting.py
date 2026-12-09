"""
Matplotlib figures for the full-car tool.

Same rules as plotting.py: no Tk code, every function draws into a Figure it
is given, and the same helpers and palettes are used, so the full-car plots
read like the quarter-car and half-car ones.
"""

# ---------------------------------------------------------------------------
# FULL-CAR PLOTTING
#
#   draw_full_car(ax, case, road, palette)          the car seen from behind
#                                                   (roll plane) + a top view
#   plot_full_car_road(fig, case, selected)         sketch + editable road
#   plot_full_car_response(fig, evaluation)         time histories of one run
#
#   Response view, 3 x 3 (time panels share one time axis):
#
#     heave, pitch, roll | suspension travel | body accel at each corner
#     ride height        | tire load         | cornering: a_y + load transfer
#                        |                   |   (aero when driving straight)
#     speed + accel      | wheel slip        | damper curves (shaft velocity)
#
#   Colors, as in the half-car plots: front = blue, rear = orange; the left
#   wheel of an axle solid and dark, the right wheel dashed and light.
#
#   Without the app (run_fullcar.py):
#     plot_full_car(evaluation, title, path)   the response view saved as a PNG
#     plot_textbook(path)                      the chapter's examples, PNG
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------

import math

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Rectangle

from quartercar.config import GRAVITY

from . import units
from quartercar.damper import build_damper

from .fullcar import SHORT
from .fullcar_parameters import road_tire_radius
from .plotting import (
    GREEN_PLOT,
    _airborne_spans,
    _damper,
    _limit_line,
    _new_page,
    _spring,
    plot_road,
    style,
)


# ---------------------------------------------------------------------------
# 2. ROAD VIEW (FULL-CAR SKETCH + EDITABLE ROAD)
# ---------------------------------------------------------------------------

# Sketch layout: axes units, same 10 x 14.2 box as the other sketches.
# Rear view on top (y 4.6 .. 13.9), top view below (y 0.2 .. 4.0).
LEFT_X = 2.0            # wheel centre, left side (seen from behind: on the left)
RIGHT_X = 8.0
GROUND = 5.0


def _corner_colors(palette):
    return {
        "FL": palette.front, "FR": palette.front_right,
        "RL": palette.rear, "RR": palette.rear_right,
    }


def _rear_corner(ax, x, corner, name, palette, bump):
    """One rear corner seen from behind: tire on the road, wheel, spring and damper."""

    # Road under this wheel: a bump if the road feature is under this side
    road_y = GROUND + (0.35 if bump else 0.0)
    if bump:
        xs = np.linspace(x - 1.0, x + 1.0, 30)
        ys = GROUND + 0.35 * np.cos(np.pi * (xs - x) / 2.0) ** 2
        ax.fill_between(xs, ys, GROUND, color=palette.road_fill, linewidth=0, zorder=1)
        ax.plot(xs, ys, color=palette.road, linewidth=1.2, zorder=1)

    # Tire spring + tire damping
    _spring(ax, x - 0.35, road_y, 6.6, width=0.4, color=palette.ink)
    _damper(ax, x + 0.35, road_y, 6.6, width=0.4, color=palette.ink)

    # Wheel (unsprung mass)
    ax.add_patch(Rectangle((x - 0.9, 6.6), 1.8, 1.2, facecolor=palette.surface,
                           edgecolor=palette.rear, linewidth=1.6, zorder=3))
    ax.text(x, 7.2, units.show(corner.unsprung_mass, "kg", 1), ha="center", va="center",
            fontsize=7.5, color=palette.ink, zorder=4)

    # Suspension spring + damper up to the body
    _spring(ax, x - 0.35, 7.8, 9.9, width=0.4, color=palette.ink)
    _damper(ax, x + 0.35, 7.8, 9.9, width=0.4, color=palette.ink)

    outboard = -1 if x < 5.0 else 1
    align = "right" if outboard < 0 else "left"
    for y, text in (
        (9.25, name),
        (8.6, units.show(corner.wheel_rate, "N/mm", 1)),
        (6.0, f"tire {units.show(corner.tire_spring_rate, 'N/mm', 1, unit=False)}"),
    ):
        ax.text(x + outboard * 1.0, y, text, fontsize=7, ha=align, va="center",
                color=palette.ink_secondary)


def _top_view(ax, case, palette):
    """Plan view: the four wheels, tracks, wheelbase and CG; the front points up."""

    car = case.car
    colors = _corner_colors(palette)

    # From the CG (x forward, y left) to the sketch: the rear axle at the
    # bottom, the left wheels on the left (as seen from behind, like above)
    def to_plot(x_from_cg, y_left):
        across = 5.0 - y_left / max(car.front_track, car.rear_track) * 4.2
        along = 0.6 + (x_from_cg + car.cg_to_rear) / car.wheelbase * 2.8
        return across, along

    positions = dict(zip(SHORT, car.positions))

    for axle, (left, right) in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):

        pl, pr = to_plot(*positions[left]), to_plot(*positions[right])
        ax.plot([pl[0], pr[0]], [pl[1], pr[1]], color=palette.axis, linewidth=1.0, zorder=1)

        track = car.front_track if axle == "front" else car.rear_track
        bar = car.front_arb if axle == "front" else car.rear_arb
        note = f"{axle} track {units.show(track, 'mm')}"
        if bar > 0:
            note += f", bar {units.show(bar, 'Nm/deg')}"
        ax.text(5.0, pl[1] + (0.42 if axle == "front" else -0.42), note, fontsize=7,
                ha="center", va="bottom" if axle == "front" else "top",
                color=palette.ink_secondary)

        for name, point in ((left, pl), (right, pr)):
            ax.add_patch(Rectangle((point[0] - 0.22, point[1] - 0.32), 0.44, 0.64,
                                   facecolor=palette.surface, edgecolor=colors[name],
                                   linewidth=1.6, zorder=3))
            ax.text(point[0] + (-0.35 if point[0] < 5 else 0.35), point[1], name, fontsize=7,
                    ha="right" if point[0] < 5 else "left", va="center",
                    color=palette.ink_secondary)

    # CG with a and b
    cg = to_plot(0.0, 0.0)
    ax.plot([cg[0]], [cg[1]], "o", markersize=6, markerfacecolor=palette.surface,
            markeredgecolor=palette.ink, markeredgewidth=1.2, zorder=5)
    ax.text(cg[0] + 0.25, cg[1], (f"CG  a {units.show(car.cg_to_front, 'mm', unit=False)} / "
                                      f"b {units.show(car.cg_to_rear, 'mm')}"),
            fontsize=7, ha="left", va="center", color=palette.ink_secondary)

    # Direction of travel
    ax.annotate("", xy=(9.6, 3.6), xytext=(9.6, 2.6),
                arrowprops=dict(arrowstyle="->", color=palette.ink_muted, linewidth=0.9))
    ax.text(9.45, 3.1, "forward", fontsize=7, rotation=90, ha="right", va="center",
            color=palette.ink_muted)


def drive_note(case):
    """Short note of the drive, the cornering load and the aero."""

    drive = case.drive

    if drive.mode == "tractive force":
        verb = "drive" if drive.tractive_force >= 0 else "brake"
        share = drive.drive_split if drive.tractive_force >= 0 else drive.brake_bias
        mode = f"{verb} {units.show(abs(drive.tractive_force), 'N')} ({share * 100:.0f} % F)"
    else:
        mode = "hold speed"

    ay = case.lateral.acceleration
    if abs(ay) > 1e-9:
        mode += f" · {abs(ay) / GRAVITY:.2f} g {'left' if ay > 0 else 'right'} turn"

    return (f"{mode} · ClA {units.show(drive.lift_area, 'm²', 1)} · "
            f"CdA {units.show(drive.drag_area, 'm²', 1)}")


def draw_full_car(ax, case, road, palette=GREEN_PLOT):
    """The car seen from behind (roll plane, rear axle), over a top view."""

    car = case.car

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14.2)
    ax.set_axis_off()

    # Ground
    ax.fill_between([0.4, 9.6], [GROUND, GROUND], GROUND - 0.25, color=palette.road_fill,
                    linewidth=0)
    ax.plot([0.4, 9.6], [GROUND, GROUND], color=palette.road, linewidth=1.4)

    has_feature = road is not None and len(road.features) > 0
    left_bump = has_feature and case.bump_side in ("both sides", "left side")
    right_bump = has_feature and case.bump_side in ("both sides", "right side")

    _rear_corner(ax, LEFT_X, car.rear_left, "RL", palette, left_bump)
    _rear_corner(ax, RIGHT_X, car.rear_right, "RR", palette, right_bump)

    # Body
    ax.add_patch(Rectangle((0.6, 9.9), 8.8, 1.5, facecolor=palette.surface,
                           edgecolor=palette.body, linewidth=1.8, zorder=3))
    ax.annotate("body", xy=(3.2, 10.65), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5, color=palette.ink_secondary, zorder=4)
    ax.annotate(units.show(car.sprung_mass, "kg", 1), xy=(3.2, 10.65), xytext=(0, 2),
                textcoords="offset points", ha="center", va="top", fontsize=9,
                color=palette.ink, zorder=4)
    ax.text(7.0, 10.65, (f"Ixx {units.show(car.Ixx, 'kg·m²', unit=False)}  "
                            f"Iyy {units.show(car.Iyy, 'kg·m²', unit=False)}\n{units.label('kg·m²')}"),
            fontsize=7,
            ha="center", va="center", color=palette.ink_secondary, zorder=4)

    # CG marker, roll arrow, CG height and roll centre (not to scale)
    cg_x = 5.0
    ax.plot([cg_x], [11.4], "o", markersize=7, markerfacecolor=palette.surface,
            markeredgecolor=palette.ink, markeredgewidth=1.2, zorder=6)
    ax.add_patch(Arc((cg_x, 11.4), 2.2, 2.2, theta1=60, theta2=120,
                     color=palette.ink_secondary, linewidth=1.0, zorder=5))
    ax.annotate("", xy=(cg_x - 0.6, 11.4 + 0.92), xytext=(cg_x - 0.4, 11.4 + 1.02),
                arrowprops=dict(arrowstyle="->", color=palette.ink_secondary, linewidth=1.0))
    ax.text(cg_x, 12.65, "φ  (+ = left side up)", fontsize=7.5, ha="center", va="bottom",
            color=palette.ink_secondary)

    ax.plot([cg_x, cg_x], [GROUND, 11.25], color=palette.ink_muted, linewidth=0.8,
            linestyle=(0, (2, 2)), zorder=2)
    ax.text(cg_x + 0.15, 8.6, f"h {units.show(case.drive.cg_height, 'mm')}", fontsize=7,
            ha="left", va="center", color=palette.ink_secondary, rotation=90)

    rc_y = GROUND + 0.9
    ax.add_patch(Circle((cg_x, rc_y), 0.12, facecolor=palette.ink, edgecolor="none", zorder=4))
    ax.text(cg_x + 0.25, rc_y, f"RC {units.show(car.rear_roll_centre, 'mm')}", fontsize=7,
            ha="left", va="center", color=palette.ink_secondary)

    if car.rear_arb > 0:
        ax.plot([LEFT_X + 0.9, RIGHT_X - 0.9], [7.5, 7.5], color=palette.ink_secondary,
                linewidth=1.6, zorder=2)
        ax.text(6.6, 7.65, "anti-roll bar", fontsize=7, ha="center", va="bottom",
                color=palette.ink_secondary)

    # Cornering: the body is thrown to the outside of the turn
    ay = case.lateral.acceleration
    if abs(ay) > 1e-9:
        sign = 1 if ay > 0 else -1          # + = left turn: pushed to the right
        ax.annotate("", xy=(cg_x + sign * 1.6, 11.4), xytext=(cg_x + sign * 0.25, 11.4),
                    arrowprops=dict(arrowstyle="->", color=palette.limit, linewidth=1.4),
                    zorder=6)

    _top_view(ax, case, palette)

    side = {"both sides": "both sides", "left side": "left wheels only",
            "right side": "right wheels only"}.get(case.bump_side, case.bump_side)
    ax.text(5.0, 13.75, f"the car from behind  |  road under {side}", ha="center",
            va="center", fontsize=9, color=palette.ink)
    ax.text(5.0, 4.6, drive_note(case), fontsize=7, color=palette.ink_muted, ha="center",
            va="center")


def plot_full_car_road(fig, case, selected=None, palette=GREEN_PLOT):
    """Road view with the full-car sketch; notes how much later the rear tires arrive."""

    plot = plot_road(fig, case, selected, palette=palette, sketch=draw_full_car,
                     tire_radius=road_tire_radius(case))

    if case.road.speed > 0:
        delay = case.car.wheelbase / case.road.speed
        with matplotlib.rc_context(style(palette)):
            plot.velocity_ax.set_title(f"rear tires +{delay * 1000:.0f} ms", loc="right",
                                       fontsize=7.5, color=palette.ink_muted)

    return plot


# ---------------------------------------------------------------------------
# 3. RESPONSE VIEW: HELPERS
# ---------------------------------------------------------------------------

# Nine panels on one canvas: slightly smaller text than plotting.style
COMPACT = {
    "axes.titlesize": 8.5,
    "axes.titlepad": 4,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.fontsize": 7,
    "lines.linewidth": 1.3,
}

RIGHT_PART = 0.7        # share of the x axis after which a label goes left of its dot
MARK_SIZE = 7.0


def _label_box(palette):
    return dict(boxstyle="square,pad=0.08", facecolor=palette.surface, edgecolor="none",
                alpha=0.8)


def _line_style(name):
    """Left wheels solid, right wheels dashed (they often lie on top of each other)."""

    return "-" if name in ("FL", "RL") else (0, (4, 2))


def _passed(evaluation):
    passed = {check.key: check.passed for check in evaluation.checks}
    return lambda key: passed.get(key, True)


def _in_right_part(ax, x):
    left, right = ax.get_xlim()
    return right > left and (x - left) / (right - left) > RIGHT_PART


def _mark(ax, x, y, text, violated, palette):
    """Dot + direct label on the worst point of a panel."""

    color = palette.limit if violated else palette.ink
    flip = _in_right_part(ax, x)

    ax.plot([x], [y], "o", markersize=4.5, color=color, markeredgecolor=palette.surface,
            markeredgewidth=1.2, zorder=5)
    ax.annotate(text, xy=(x, y), xytext=(-5 if flip else 5, 0), textcoords="offset points",
                ha="right" if flip else "left", va="center", fontsize=MARK_SIZE, color=color,
                zorder=5, bbox=_label_box(palette))


def _limit(ax, value, text, palette, label_below=False, left=False):
    """plotting._limit_line, with the label at the left end of the line if `left`."""

    if not left:
        _limit_line(ax, value, text, label_below=label_below, palette=palette)
        return

    ax.axhline(value, color=palette.limit, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.annotate(text, xy=(0.0, value), xycoords=("axes fraction", "data"),
                xytext=(3, -2 if label_below else 2), textcoords="offset points",
                ha="left", va="top" if label_below else "bottom", fontsize=7.5,
                color=palette.limit)


def _span_at_least(low, high, span):
    if high - low >= span:
        return low, high
    middle = (low + high) / 2
    return middle - span / 2, middle + span / 2


def _with_headroom(low, high, top=0.3, below=0.08):
    """Y limits with a free band of share `top` above the curves, for the legend."""

    span = max(high - low, 1e-9)
    low = low - below * span
    return low, low + (high - low) / (1 - top)


def _corner_lines(ax, time, values, palette):
    colors = _corner_colors(palette)
    for name, value in zip(SHORT, values):
        ax.plot(time, value, color=colors[name], linestyle=_line_style(name), label=name)


def _corner_legend(ax):
    ax.legend(loc="upper left", ncols=4, handlelength=1.6, columnspacing=0.9,
              handletextpad=0.4, borderaxespad=0.3)


def _worst(values, pick):
    """(corner index, sample index) of the min or max over all four corners."""

    stacked = np.vstack(values)
    flat = np.argmin(stacked) if pick == "min" else np.argmax(stacked)
    return np.unravel_index(flat, stacked.shape)


# ---------------------------------------------------------------------------
# 4. RESPONSE VIEW (ONE RUN)
# ---------------------------------------------------------------------------

def plot_full_car_response(fig, evaluation, palette=GREEN_PLOT):
    """
    Nine panels: heave / pitch / roll, travel, body accel, ride height, tire
    load, cornering (or aero), speed + longitudinal accel, wheel slip, dampers.
    """

    result = evaluation.result
    case = evaluation.case

    with matplotlib.rc_context({**style(palette), **COMPACT}):

        _new_page(fig, palette)

        (
            (body_ax, travel_ax, accel_ax),
            (height_ax, tire_ax, side_ax),
            (speed_ax, slip_ax, damper_ax),
        ) = fig.subplots(3, 3)

        for ax in (travel_ax, accel_ax, height_ax, tire_ax, side_ax, speed_ax, slip_ax):
            ax.sharex(body_ax)

        body_ax.set_xlim(result.time[0], result.time[-1])

        for ax in (body_ax, travel_ax, accel_ax, height_ax, tire_ax):
            ax.tick_params(labelbottom=False)

        for ax in (speed_ax, slip_ax):
            ax.set_xlabel("time (s)", labelpad=2)

        _plot_body(body_ax, result, palette)
        _plot_travel(travel_ax, evaluation, palette)
        _plot_body_acceleration(accel_ax, evaluation, palette)
        _plot_ride_height(height_ax, evaluation, palette)
        _plot_tire_load(tire_ax, evaluation, palette)

        if np.abs(result.lateral_acceleration).max() > 1e-9:
            _plot_cornering(side_ax, evaluation, palette)
        else:
            _plot_aero(side_ax, result, palette)

        _plot_speed(speed_ax, result, evaluation.metrics, palette)
        _plot_slip(slip_ax, result, palette)
        _plot_dampers(damper_ax, result, case, palette)


# -------------------------------------------------------------------
# Body heave (mm), pitch and roll (deg, right axis)
# -------------------------------------------------------------------

def _plot_body(ax, result, palette):

    time = result.time
    road = units.value(result.corners[0].road_displacement, "mm")
    heave = units.value(result.heave, "mm")
    pitch = np.degrees(result.pitch)
    roll = np.degrees(result.roll)

    ax.fill_between(time, road, 0, color=palette.road_fill, linewidth=0)
    ax.plot(time, road, color=palette.road, linewidth=1.1, label="road FL")
    ax.plot(time, heave, color=palette.body, label="heave")
    ax.set_title(f"body heave ({units.label('mm')}), pitch + roll (deg)")

    angle_ax = ax.twinx()
    angle_ax.grid(False)
    angle_ax.spines["right"].set_visible(True)
    angle_ax.plot(time, pitch, color=palette.front, linewidth=1.2, linestyle=(0, (4, 2)),
                  label="pitch (+ nose up)")
    angle_ax.plot(time, roll, color=palette.limit, linewidth=1.2, linestyle=(0, (1, 1.5)),
                  label="roll (+ left up)")
    angle_ax.tick_params(axis="y", labelcolor=palette.ink_muted)

    top = 0.32
    low, high = _with_headroom(min(road.min(), heave.min(), 0.0),
                               max(road.max(), heave.max(), 0.0), top=top, below=0.1)
    ax.set_ylim(low, high)

    # Angle axis with its zero on the heave zero, curves kept under the legend
    zero = -low / (high - low)
    angles = np.concatenate([pitch, roll])
    span = 1.05 * max(angles.max() / max(1 - zero - top, 0.1),
                      -angles.min() / max(zero, 0.1), 0.05)
    angle_ax.set_ylim(-zero * span, (1 - zero) * span)

    lines = ax.get_lines() + angle_ax.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper left", ncols=2,
              handlelength=1.4, columnspacing=0.9, borderaxespad=0.3)


# -------------------------------------------------------------------
# Suspension travel (+ = rebound)
# -------------------------------------------------------------------

def _plot_travel(ax, evaluation, palette):

    result = evaluation.result
    time = result.time
    limits = evaluation.case.limits
    passed = _passed(evaluation)

    mm = units.scale("mm")
    travels = [corner.suspension_travel * mm for corner in result.corners]

    k, i = _worst(travels, "min")
    left = _in_right_part(ax, time[i])

    ax.axhline(0, color=palette.axis, linewidth=0.8)
    _limit(ax, limits.max_rebound * mm, "rebound limit", palette, label_below=True, left=left)
    _limit(ax, -limits.max_compression * mm, "compression limit", palette, left=left)

    _corner_lines(ax, time, travels, palette)

    low = min(-limits.max_compression * mm, min(t.min() for t in travels))
    high = max(limits.max_rebound * mm, max(t.max() for t in travels))
    ax.set_ylim(*_with_headroom(low, high, top=0.18))
    ax.set_title(f"suspension travel ({units.label('mm')}, + = rebound)")
    _corner_legend(ax)

    name = SHORT[k]
    _mark(ax, time[i], travels[k][i],
          f"{name} {units.show(-travels[k][i] / mm, 'mm', 1)}",
          not passed(f"{name}_compression"), palette)


# -------------------------------------------------------------------
# Body acceleration at each corner
# -------------------------------------------------------------------

def _plot_body_acceleration(ax, evaluation, palette):

    result = evaluation.result
    time = result.time
    passed = _passed(evaluation)

    limit = evaluation.case.limits.max_body_acceleration / GRAVITY
    accels = [corner.sprung_acceleration / GRAVITY for corner in result.corners]

    k, i = _worst([np.abs(a) for a in accels], "max")
    reach = max(limit, abs(accels[k][i]))

    ax.axhline(0, color=palette.axis, linewidth=0.8)
    _limit(ax, limit, f"limit {limit:.2f} g", palette, label_below=True,
           left=_in_right_part(ax, time[i]))
    _limit(ax, -limit, "", palette)

    _corner_lines(ax, time, accels, palette)

    ax.set_title("body acceleration at each corner (g)")
    ax.set_ylim(-1.15 * reach, 1.15 * reach)

    name = SHORT[k]
    _mark(ax, time[i], accels[k][i], f"{name} {abs(accels[k][i]):.2f} g",
          not passed(f"{name}_body_acceleration"), palette)


# -------------------------------------------------------------------
# Ride height at each corner
# -------------------------------------------------------------------

def _plot_ride_height(ax, evaluation, palette):

    result = evaluation.result
    time = result.time
    passed = _passed(evaluation)

    mm = units.scale("mm")
    floor = evaluation.case.limits.min_ride_height * mm
    heights = [corner.ride_height * mm for corner in result.corners]

    k, i = _worst(heights, "min")

    _limit(ax, floor, f"min {units.show(floor / mm, 'mm', 1)}", palette, left=_in_right_part(ax, time[i]))
    _corner_lines(ax, time, heights, palette)

    low = min(floor, min(h.min() for h in heights))
    high = max(floor, max(h.max() for h in heights))
    ax.set_ylim(*_with_headroom(low - 0.002 * mm, high, top=0.25, below=0.0))
    ax.set_title(f"ride height at each corner ({units.label('mm')})")
    _corner_legend(ax)

    name = SHORT[k]
    _mark(ax, time[i], heights[k][i], f"{name} {units.show(heights[k][i] / mm, 'mm', 1)}",
          not passed(f"{name}_ride_height"), palette)


# -------------------------------------------------------------------
# Tire contact force (shaded = a tire in the air)
# -------------------------------------------------------------------

def _plot_tire_load(ax, evaluation, palette):

    result = evaluation.result
    time = result.time
    metrics = evaluation.metrics.corners
    passed = _passed(evaluation)

    statics = []
    for corner in result.corners:
        for start, end in _airborne_spans(time, corner.contact_force):
            ax.axvspan(start, end, color=palette.limit, alpha=0.12, linewidth=0)
        if not any(np.isclose(corner.static_tire_load, value) for value in statics):
            statics.append(corner.static_tire_load)
            ax.axhline(units.value(corner.static_tire_load, "N"), color=palette.axis,
                       linewidth=1.0)

    loads = [units.value(corner.contact_force, "N") for corner in result.corners]
    _corner_lines(ax, time, loads, palette)

    top = max(load.max() for load in loads)
    ax.set_ylim(*_with_headroom(0.0, top, top=0.2, below=0.0))
    _corner_legend(ax)

    k, i = _worst(loads, "min")
    name = SHORT[k]
    loss = metrics[name].max_tire_load_loss * 100
    _mark(ax, time[i], loads[k][i],
          f"{name} {units.show(result.corners[k].contact_force[i], 'N')} ({loss:.0f} % lost)",
          not passed(f"{name}_contact"), palette)

    airborne = [f"{name} {m.air_time * 1000:.0f} ms" for name, m in metrics.items() if m.air_time > 0]
    ax.set_title(f"tire load ({units.label('N')})" + (f"  |  airborne {', '.join(airborne)}" if airborne else ""))


# -------------------------------------------------------------------
# Cornering: lateral acceleration and load transfer per axle
# -------------------------------------------------------------------

def _plot_cornering(ax, evaluation, palette):

    result = evaluation.result
    time = result.time
    metrics = evaluation.metrics

    change = [units.value(corner.contact_force - corner.static_tire_load, "N")
              for corner in result.corners]
    front = 0.5 * (change[1] - change[0])
    rear = 0.5 * (change[3] - change[2])

    ax.axhline(0, color=palette.axis, linewidth=0.8)
    ax.plot(time, front, color=palette.front, label=f"front ({units.label('N')})")
    ax.plot(time, rear, color=palette.rear, label="rear")

    g_ax = ax.twinx()
    g_ax.grid(False)
    g_ax.spines["right"].set_visible(True)
    ay = result.lateral_acceleration / GRAVITY
    g_ax.plot(time, ay, color=palette.ink_muted, linewidth=1.2, linestyle=(0, (4, 2)),
              label="a_y (g)")
    g_ax.tick_params(axis="y", labelcolor=palette.ink_muted)

    top = 0.3
    values = np.concatenate([front, rear, [0.0]])
    low, high = _with_headroom(values.min(), values.max(), top=top)
    ax.set_ylim(low, high)

    zero = -low / (high - low)
    span = 1.05 * max(max(ay.max(), 0.0) / max(1 - zero - top, 0.1),
                      -min(ay.min(), 0.0) / max(zero, 0.1), 0.05)
    g_ax.set_ylim(-zero * span, (1 - zero) * span)

    lines = ax.get_lines()[1:] + g_ax.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper left", ncols=3,
              handlelength=1.4, columnspacing=0.9, borderaxespad=0.3)

    title = f"lateral load transfer ({units.label('N')})"
    if math.isfinite(metrics.lltd):
        title += f"  |  LLTD {metrics.lltd * 100:.1f} % F"
    ax.set_title(title)


# -------------------------------------------------------------------
# Aero (driving straight)
# -------------------------------------------------------------------

def _plot_aero(ax, result, palette):

    time = result.time
    ax.set_title(f"aero, whole car ({units.label('N')})")

    top = max(result.drag.max(), result.downforce.max())

    if top <= 0:
        ax.text(0.5, 0.5, "no aero (ClA = CdA = 0)", transform=ax.transAxes,
                ha="center", va="center", fontsize=7.5, color=palette.ink_muted)
        ax.set_ylim(-1, 1)
        ax.tick_params(axis="y", labelleft=False)
        return

    ax.axhline(0, color=palette.axis, linewidth=0.8)
    ax.plot(time, units.value(result.downforce, "N"), color=palette.front, label="downforce")
    ax.plot(time, units.value(result.drag, "N"), color=palette.body, linewidth=1.2, linestyle=(0, (4, 2)),
            label="drag")
    ax.set_ylim(*_with_headroom(0.0, units.value(top, "N"), top=0.2, below=0.05))
    ax.legend(loc="upper left", ncols=2, handlelength=1.2, borderaxespad=0.3)


# -------------------------------------------------------------------
# Speed (mph or km/h) and longitudinal acceleration (g, right axis)
# -------------------------------------------------------------------

def _plot_speed(ax, result, metrics, palette):

    time = result.time
    speed = units.value(result.speed, "km/h")
    acceleration = result.longitudinal_acceleration / GRAVITY

    ax.plot(time, speed, color=palette.body, label=f"speed ({units.label('km/h')})")
    ax.set_title("speed and longitudinal accel")

    accel_ax = ax.twinx()
    accel_ax.grid(False)
    accel_ax.spines["right"].set_visible(True)
    accel_ax.plot(time, acceleration, color=palette.ink_muted, linewidth=1.2,
                  linestyle=(0, (4, 2)), label="accel (g)")
    accel_ax.tick_params(axis="y", labelcolor=palette.ink_muted)

    ax.set_ylim(*_with_headroom(*_span_at_least(speed.min(), speed.max(), 2.0), top=0.25))
    accel_ax.set_ylim(*_with_headroom(*_span_at_least(min(acceleration.min(), 0.0),
                                                       max(acceleration.max(), 0.0), 0.1),
                                      top=0.25))

    lines = ax.get_lines() + accel_ax.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper left", ncols=2,
              handlelength=1.4, columnspacing=1.0, borderaxespad=0.3)

    if math.isfinite(metrics.time_to_75m):
        t = metrics.time_to_75m
        _mark(ax, t, float(np.interp(t, time, speed)), f"75 m  {t:.2f} s", False, palette)


# -------------------------------------------------------------------
# Wheel slip (+ = driving, - = braking)
# -------------------------------------------------------------------

def _plot_slip(ax, result, palette):

    time = result.time
    slips = [slip * 100 for slip in result.slip]

    ax.axhline(0, color=palette.axis, linewidth=0.8)
    _corner_lines(ax, time, slips, palette)

    low = min(0.0, min(s.min() for s in slips))
    high = max(0.0, max(s.max() for s in slips))
    ax.set_ylim(*_with_headroom(*_span_at_least(low, high, 0.5), top=0.22))
    ax.set_title("wheel slip (%, + = driving)")
    _corner_legend(ax)

    k, i = _worst([np.abs(s) for s in slips], "max")
    _mark(ax, time[i], slips[k][i], f"{SHORT[k]} {abs(slips[k][i]):.1f} %", False, palette)


# -------------------------------------------------------------------
# Dampers (shaft / dyno view)
# -------------------------------------------------------------------

def _plot_dampers(ax, result, case, palette):

    colors = _corner_colors(palette)

    ax.axhline(0, color=palette.axis, linewidth=0.8)
    ax.axvline(0, color=palette.axis, linewidth=0.8)

    reach = max(max(np.abs(c.damper_velocity).max() for c in result.corners) * 1.15, 0.05)
    shaft_velocity = np.linspace(-reach, reach, 301)

    forces = []

    # Damper curve of each axle, then what each corner's damper did
    for name, params in (("FL", case.car.front_left), ("RL", case.car.rear_left)):
        damper = build_damper(params)
        force = damper.curve(shaft_velocity / params.motion_ratio) / params.motion_ratio
        ax.plot(units.value(shaft_velocity, "m/s"), units.value(force, "N"), color=colors[name], linewidth=1.0, alpha=0.45,
                linestyle=(0, (4, 2)))
        forces.append(units.value(force, "N"))

    for name, corner in zip(SHORT, result.corners):
        ax.plot(units.value(corner.damper_velocity, "m/s"), units.value(corner.damper_force, "N"),
                color=colors[name],
                linewidth=1.3, linestyle=_line_style(name), label=name)
        forces.append(units.value(corner.damper_force, "N"))

    ax.plot([], [], color=palette.ink_muted, linewidth=1.0, linestyle=(0, (4, 2)),
            label="curves")
    ax.set_title(f"damper force at shaft ({units.label('N')})")
    ax.set_xlabel(f"shaft velocity ({units.label('m/s')}, + = rebound)", labelpad=2)

    every = np.concatenate(forces)
    ax.set_ylim(*_with_headroom(every.min(), every.max(), top=0.22, below=0.06))
    ax.legend(loc="upper left", ncols=5, handlelength=1.4, columnspacing=0.8,
              handletextpad=0.4, borderaxespad=0.3)


# ---------------------------------------------------------------------------
# 5. WITHOUT THE APP: SAVE TO A PNG
# ---------------------------------------------------------------------------

def plot_full_car(evaluation, title, path, palette=GREEN_PLOT):
    """The response view of one run, saved to `path` (no window needed)."""

    fig = Figure(figsize=(15, 10))
    plot_full_car_response(fig, evaluation, palette)

    with matplotlib.rc_context(style(palette)):
        fig.suptitle(title, fontsize=12, color=palette.ink)

    fig.savefig(path, dpi=110, facecolor=palette.figure)


def plot_textbook(path):
    """The chapter's Figs 12.4, 12.6, 12.8 / 12.9 recomputed from its equations."""

    from . import textbook

    fig = Figure(figsize=(13, 8), layout="constrained")
    axes = fig.subplots(2, 2)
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
            ax.plot(t, x[k], color=colors[k], label=names[k], lw=1.2,
                    ls="-" if k < 3 or k % 2 else "--")
        ax.set_title(heading, fontsize=10, loc="left")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("m, rad")
        ax.grid(alpha=0.3)

    axes[0, 0].legend(fontsize=8, ncol=2)

    ax = axes[1, 1]
    f, _ = textbook.natural_frequencies(textbook.TextbookCar())
    ax.axis("off")
    rows = [[f"{k + 1}", f"{ours:.3f}", f"{book:.3f}"]
            for k, (ours, book) in enumerate(zip(f, textbook.EXAMPLE_174_HZ))]
    table = ax.table(cellText=rows, colLabels=["mode", "computed (Hz)", "book (Hz)"], loc="center")
    table.scale(1, 1.5)
    ax.set_title("Example 174: natural frequencies", fontsize=10, loc="left")

    fig.savefig(path, dpi=110)
