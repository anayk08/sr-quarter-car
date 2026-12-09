"""
Matplotlib figures for the design tool.

No Tk code in here: every function draws into a matplotlib Figure that it is
given, so the same plots work in the app, in a script, or in a web app later.
"""

# ---------------------------------------------------------------------------
# PLOTTING
#
#   plot_road(fig, case)                quarter-car sketch + editable road
#   refresh_road(plot, road)            redraw just the road curves (dragging)
#   plot_response(fig, evaluation)      time histories of one run, with the limits
#   plot_sweep(fig, sweep, metric, x, y)  metric map + trade-off chart of a sweep
#   plot_message(fig, text)             empty view with a hint
#
#   Colors follow the part they show, in every plot:
#     blue   = body (sprung mass)      orange = wheel (unsprung mass)
#     gray   = road                    red dashed = a design limit
#     light -> dark blue = size of the mapped metric
#
#   Every function takes palette= (a PlotPalette). GRAY_PLOT is the quarter-car
#   app's look and the default; BLUE_PLOT goes with the blue half-car app,
#   GREEN_PLOT with the green full-car app.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle

from quartercar.config import GRAVITY, LBF_IN_TO_N_M

from . import units
from quartercar.damper import build_damper
from quartercar.metrics import RANK_METRICS
from quartercar.road import hole_drop, make_road, surface_outline


# ---------------------------------------------------------------------------
# 2. STYLE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlotPalette:
    """Every color the plots use. One per app look."""

    figure: str                 # behind the plots, same as the app panels
    surface: str                # plot area

    ink: str
    ink_secondary: str
    ink_muted: str
    grid: str
    axis: str

    body: str                   # sprung mass
    wheel: str                  # unsprung mass
    road: str
    road_fill: str
    limit: str                  # design limits and violations
    failed: str                 # setups that fail a limit

    map_colors: tuple           # 5 colors, low -> high value of the mapped metric

    front: str                  # half car: front axle traces
    rear: str                   # half car: rear axle traces

    # Full car: the right-hand wheel of each axle (front / rear are the left)
    front_right: str = "#86b6ef"
    rear_right: str = "#f2a869"


# Quarter-car app (gray)
GRAY_PLOT = PlotPalette(
    figure="#d9d9d9",
    surface="#fcfcfb",
    ink="#0b0b0b",
    ink_secondary="#52514e",
    ink_muted="#898781",
    grid="#e1e0d9",
    axis="#b9b8b0",
    body="#2a78d6",
    wheel="#eb6834",
    road="#52514e",
    road_fill="#d6d5ce",
    limit="#d03b3b",
    failed="#a8a7a0",
    map_colors=("#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"),
    front="#2a78d6",
    rear="#eb6834",
)

# Half-car app (blue); figure matches the blue app panels
BLUE_PLOT = PlotPalette(
    figure="#d3dfec",
    surface="#fbfdff",
    ink="#0b1a2e",
    ink_secondary="#3f5673",
    ink_muted="#7d8fa6",
    grid="#dde6f0",
    axis="#a9b8ca",
    body="#0d366b",
    wheel="#eb6834",
    road="#3f5673",
    road_fill="#cfd9e5",
    limit="#d03b3b",
    failed="#a3afbd",
    map_colors=("#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"),
    front="#2a78d6",
    rear="#eb6834",
)


# Full-car app (green); figure matches the green app panels
GREEN_PLOT = PlotPalette(
    figure="#d6e6da",
    surface="#fbfdfb",
    ink="#0d2015",
    ink_secondary="#3d5a46",
    ink_muted="#7d9584",
    grid="#dde9e0",
    axis="#a9bcae",
    body="#12361f",
    wheel="#eb6834",
    road="#3d5a46",
    road_fill="#cfdfd3",
    limit="#d03b3b",
    failed="#a3b3a7",
    map_colors=("#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"),
    front="#1f5fbf",
    rear="#d9661f",
    front_right="#69a3f2",
    rear_right="#f2a869",
)


def map_colormap(palette=GRAY_PLOT):
    """Colormap for the sweep metric map (light -> dark)."""

    return ListedColormap(
        LinearSegmentedColormap.from_list(
            "metric", list(palette.map_colors)
        )(np.linspace(0, 1, 256))
    )


# Module-level names kept for older code: the gray (quarter-car) values
FIGURE = GRAY_PLOT.figure           # same gray as the app panels
SURFACE = GRAY_PLOT.surface         # plot area

INK = GRAY_PLOT.ink
INK_SECONDARY = GRAY_PLOT.ink_secondary
INK_MUTED = GRAY_PLOT.ink_muted
GRID = GRAY_PLOT.grid
AXIS = GRAY_PLOT.axis

BODY = GRAY_PLOT.body               # sprung mass
WHEEL = GRAY_PLOT.wheel             # unsprung mass
ROAD = GRAY_PLOT.road
ROAD_FILL = GRAY_PLOT.road_fill
LIMIT = GRAY_PLOT.limit             # design limits and violations
FAILED = GRAY_PLOT.failed           # setups that fail a limit

MAP_COLORS = map_colormap(GRAY_PLOT)


def _font_family():
    """First font from the list that matplotlib can find on this machine."""

    available = {font.name for font in font_manager.fontManager.ttflist}

    for name in ("Segoe UI", "Helvetica Neue", "Helvetica", "Arial"):
        if name in available:
            return [name, "DejaVu Sans"]

    return ["DejaVu Sans"]


FONT_FAMILY = _font_family()


def style(palette=GRAY_PLOT):
    """matplotlib rcParams for one palette (used with matplotlib.rc_context)."""

    return {
        "font.family": list(FONT_FAMILY),
        "font.size": 8.5,
        "text.color": palette.ink,
        "figure.facecolor": palette.figure,
        "axes.facecolor": palette.surface,
        "axes.edgecolor": palette.axis,
        "axes.linewidth": 0.8,
        "axes.titlesize": 9.5,
        "axes.titlecolor": palette.ink,
        "axes.titlelocation": "left",
        "axes.titlepad": 5,
        "axes.labelsize": 8.5,
        "axes.labelcolor": palette.ink_secondary,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": palette.grid,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": palette.axis,
        "ytick.color": palette.axis,
        "xtick.labelcolor": palette.ink_secondary,
        "ytick.labelcolor": palette.ink_secondary,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
    }


STYLE = style(GRAY_PLOT)


def _new_page(fig, palette=GRAY_PLOT):
    """Clear the figure and switch on constrained layout."""

    fig.clear()
    fig.set_facecolor(palette.figure)
    fig.set_layout_engine("constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.06, hspace=0.08)


def _limit_line(ax, value, text, label_below=False, horizontal=True, palette=GRAY_PLOT):
    """
    Dashed red line marking a design limit. The label sits on the allowed
    side of the line (below an upper limit, above a lower limit), so it
    never runs into the plot title.
    """

    if horizontal:
        ax.axhline(value, color=palette.limit, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.annotate(
            text, xy=(1.0, value), xycoords=("axes fraction", "data"),
            xytext=(-3, -2 if label_below else 2), textcoords="offset points",
            ha="right", va="top" if label_below else "bottom", fontsize=7.5, color=palette.limit,
        )
    else:
        ax.axvline(value, color=palette.limit, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.annotate(
            text, xy=(value, 1.0), xycoords=("data", "axes fraction"),
            xytext=(-3, -3), textcoords="offset points",
            ha="right", va="top", fontsize=7.5, color=palette.limit,
        )


def _mark_extreme(ax, x, y, text, violated, palette=GRAY_PLOT):
    """Dot + value label on the extreme of a curve (direct label)."""

    color = palette.limit if violated else palette.ink

    ax.plot([x], [y], "o", markersize=4.5, color=color,
            markeredgecolor=palette.surface, markeredgewidth=1.2, zorder=5)

    ax.annotate(text, xy=(x, y), xytext=(5, 0), textcoords="offset points",
                ha="left", va="center", fontsize=7.5, color=color)


def plot_message(fig, text, palette=GRAY_PLOT):
    """Empty view with a short hint in the middle."""

    with matplotlib.rc_context(style(palette)):

        _new_page(fig, palette)

        ax = fig.add_subplot()
        ax.set_axis_off()
        ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11,
                color=palette.ink_secondary)


# ---------------------------------------------------------------------------
# 3. ROAD VIEW (QUARTER-CAR SKETCH + EDITABLE ROAD)
# ---------------------------------------------------------------------------

def _spring(ax, x, y0, y1, width=0.9, turns=5, color=None):

    color = INK if color is None else color

    lead = 0.18 * (y1 - y0)
    count = 2 * turns

    ys = np.linspace(y0 + lead, y1 - lead, count + 1)
    xs = [x] + [x + (width / 2 if i % 2 else -width / 2) for i in range(1, count)] + [x]

    ax.plot([x, x], [y0, y0 + lead], color=color, linewidth=1.3)
    ax.plot(xs, ys, color=color, linewidth=1.3)
    ax.plot([x, x], [y1 - lead, y1], color=color, linewidth=1.3)


def _damper(ax, x, y0, y1, width=0.9, color=None):

    color = INK if color is None else color

    height = y1 - y0
    cylinder_bottom = y0 + 0.2 * height
    cylinder_top = y0 + 0.68 * height
    piston = y0 + 0.5 * height

    ax.plot([x, x], [y0, cylinder_bottom], color=color, linewidth=1.3)
    ax.plot(
        [x - width / 2, x - width / 2, x + width / 2, x + width / 2],
        [cylinder_top, cylinder_bottom, cylinder_bottom, cylinder_top],
        color=color, linewidth=1.3,
    )
    ax.plot([x - 0.38 * width, x + 0.38 * width], [piston, piston], color=color, linewidth=2.2)
    ax.plot([x, x], [piston, y1], color=color, linewidth=1.3)


def _mass(ax, x0, x1, y0, y1, edge, title, value, palette=GRAY_PLOT):
    """Mass block with a name and a value, spaced in points so they never overlap."""

    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=palette.surface,
                           edgecolor=edge, linewidth=1.8, zorder=3))

    middle = ((x0 + x1) / 2, (y0 + y1) / 2)

    ax.annotate(title, xy=middle, xytext=(0, 5), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5, color=palette.ink_secondary, zorder=4)
    ax.annotate(value, xy=middle, xytext=(0, 3), textcoords="offset points",
                ha="center", va="top", fontsize=9, color=palette.ink, zorder=4)


def _side_label(ax, y, text, palette=GRAY_PLOT):
    ax.text(6.15, y, text, fontsize=7.5, color=palette.ink_secondary, va="center", ha="left")


def draw_quarter_car(ax, case, road, palette=GRAY_PLOT):
    """Sketch of the one-corner model with its main values, over the road."""

    corner = case.corner
    damper = corner.damper
    lbf_in = 1 / LBF_IN_TO_N_M

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14.2)
    ax.set_axis_off()

    # Road surface (flat if the road cannot be built)
    outline_x, outline_z = surface_outline(road) if road else (np.array([0.0, 1.0]), np.zeros(2))
    road_x = 0.4 + 9.2 * outline_x
    road_y = 1.0 + 0.9 * outline_z
    ax.fill_between(road_x, road_y, 0.35, color=palette.road_fill, linewidth=0)
    ax.plot(road_x, road_y, color=palette.road, linewidth=1.6)

    # Tire spring + tire damping
    _spring(ax, 2.9, 1.9, 4.1, width=0.8, color=palette.ink)
    _damper(ax, 4.1, 1.9, 4.1, width=0.8, color=palette.ink)
    ax.plot([2.5, 4.5], [1.9, 1.9], color=palette.ink, linewidth=1.3)

    # Unsprung mass
    _mass(ax, 1.9, 5.1, 4.1, 5.9, palette.wheel, "unsprung", f"{corner.unsprung_mass:.2f} kg",
          palette)

    # Suspension spring + nonlinear damper
    _spring(ax, 2.9, 5.9, 9.3, width=0.8, color=palette.ink)
    _damper(ax, 4.1, 5.9, 9.3, width=0.8, color=palette.ink)

    # Sprung mass: this corner's share only
    _mass(ax, 1.4, 5.6, 9.3, 11.6, palette.body, "sprung (corner)",
          f"{corner.sprung_mass:.2f} kg", palette)

    # Values next to the parts
    _side_label(ax, 10.45, f"MR {corner.motion_ratio:.3f}", palette)
    _side_label(ax, 8.4, f"wheel {corner.wheel_rate * lbf_in:.0f} lbf/in", palette)
    _side_label(ax, 6.8, f"LS {damper.LSC_ratio:.2f} / {damper.LSR_ratio:.2f}", palette)
    _side_label(ax, 3.0, f"tire {corner.tire_spring_rate * lbf_in:.0f} lbf/in", palette)

    # Coordinates
    for y, name in ((10.45, "zs"), (5.0, "zu"), (1.45, "zr")):
        ax.annotate("", xy=(0.75, y + 0.75), xytext=(0.75, y - 0.25),
                    arrowprops=dict(arrowstyle="->", color=palette.ink_secondary, linewidth=1.0))
        ax.annotate(name, xy=(0.75, y + 0.25), xytext=(-4, 0), textcoords="offset points",
                    fontsize=7.5, color=palette.ink_secondary, ha="right", va="center")

    ax.text(5.0, 13.3, "one wheel corner", ha="center", va="center", fontsize=9, color=palette.ink)


@dataclass
class RoadPlot:
    """The road axes and the parts the road editor redraws while dragging."""

    profile_ax: object
    velocity_ax: object
    window: tuple = (0.0, 3.0)                      # x range shown (m, SI)
    nodes: np.ndarray = None                        # feature points, display units (units.py)
    artists: dict = field(default_factory=dict)
    palette: PlotPalette = GRAY_PLOT                # colors it was drawn with


def describe(params, road):
    """One line about the road, for plot titles (quartercar.road.describe in the current units)."""

    def mm(value):
        return units.show(value, "mm", 1)

    def dist(value):
        return units.show(value, "dist", 2)

    speed = f"at {units.show(params.speed, 'km/h')}"

    if params.profile == "custom":
        count = len(road.features)
        return (f"custom: {count} feature{'s' * (count != 1)} over "
                f"{dist(road.end - road.start)} {speed}")

    if params.profile == "ditch":
        drop = hole_drop(params.length, params.height, road.tire_radius)
        return (f"ditch: {mm(params.height)} deep x {dist(params.length)} wide "
                f"{speed}, wheel drops {mm(drop)}")

    if params.profile == "rumble strip":
        return (f"rumble strip: {params.count} x {mm(params.height)} strips, "
                f"{dist(params.length)} long every {dist(params.pitch)} {speed} "
                f"({params.speed / params.pitch:.1f} Hz)")

    return (f"{params.profile}: {mm(params.height)} x {dist(params.length)} {speed} "
            f"({params.length / params.speed * 1000:.1f} ms)")


def road_window(road):
    """x range to show: every feature plus room around it to add more."""

    if road is None:
        return 0.0, 3.0

    pad = max(0.25 * (road.end - road.start), 0.3)

    return max(0.0, road.start - pad), road.end + pad


def refresh_road(plot, road, selected=None, rescale=False, palette=None):
    """
    Redraw the road curves and the feature points in place.

    palette defaults to the one the plot was drawn with (plot.palette), so
    the road editor can call this without knowing the app's colors.
    """

    palette = plot.palette if palette is None else palette

    artists = plot.artists

    # Display units: x along the road (m / ft), heights (mm / in)
    xs, hs = units.scale("dist"), units.scale("mm")

    if rescale:
        plot.window = road_window(road)

    positions = np.linspace(*plot.window, 900)

    if road is None:
        z = slope = np.zeros_like(positions)
        features, speed = [], 0.0
    else:
        z, slope = road.profile(positions)
        features, speed = road.features, road.speed

    # Hole walls, drawn dashed: the solid line is the wheel path over them
    walls = []
    for feature in features:
        if feature.shape == "hole":
            depth = feature.height * hs
            walls += [(feature.start * xs, 0), (feature.start * xs, depth),
                      (feature.end * xs, depth), (feature.end * xs, 0), (np.nan, np.nan)]

    walls = np.array(walls).reshape(-1, 2)
    artists["walls"].set_data(walls[:, 0], walls[:, 1])

    artists["profile"].set_data(positions * xs, z * hs)

    if artists.get("fill") is not None:
        artists["fill"].remove()
    artists["fill"] = plot.profile_ax.fill_between(positions * xs, z * hs, 0,
                                                   color=palette.road_fill, linewidth=0, zorder=1)

    artists["velocity"].set_data(positions * xs, units.value(slope * speed, "m/s"))

    plot.nodes = np.array([(f.centre * xs, f.height * hs) for f in features]).reshape(-1, 2)
    artists["nodes"].set_data(plot.nodes[:, 0], plot.nodes[:, 1])

    chosen = plot.nodes[[selected]] if selected is not None and selected < len(plot.nodes) else []
    chosen = np.reshape(chosen, (-1, 2))
    artists["selected"].set_data(chosen[:, 0], chosen[:, 1])

    if rescale:

        # Leave room above and below the road, to drag points and add bumps or dips
        heights = np.concatenate([z * hs, plot.nodes[:, 1], [0.0]])
        room = max(0.005 * hs, 0.6 * np.abs(heights).max())
        low, high = min(heights.min(), -room), max(heights.max(), room)
        margin = 0.15 * (high - low)

        plot.profile_ax.set_xlim(plot.window[0] * xs, plot.window[1] * xs)
        plot.profile_ax.set_ylim(low - margin, high + margin)

        plot.velocity_ax.relim()
        plot.velocity_ax.autoscale_view(scalex=False)


def plot_road(fig, case, selected=None, palette=GRAY_PLOT, sketch=None, tire_radius=None):
    """
    Road view: model sketch, the road (with a point per feature) and its velocity.

    sketch(ax, case, road, palette) draws the model on the left; it defaults
    to draw_quarter_car. tire_radius builds the road; it defaults to
    case.corner.tire_radius.
    """

    if sketch is None:
        sketch = draw_quarter_car

    if tire_radius is None:
        tire_radius = case.corner.tire_radius

    try:
        road = make_road(case.road, tire_radius)
        problem = ""
    except ValueError as error:
        road, problem = None, str(error)

    with matplotlib.rc_context(style(palette)):

        _new_page(fig, palette)

        grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.3], height_ratios=[1.25, 1.0])

        sketch_ax = fig.add_subplot(grid[:, 0])
        profile_ax = fig.add_subplot(grid[0, 1])
        velocity_ax = fig.add_subplot(grid[1, 1], sharex=profile_ax)

        sketch(sketch_ax, case, road, palette)

        plot = RoadPlot(profile_ax, velocity_ax, palette=palette)

        plot.artists = dict(
            walls=profile_ax.plot([], [], color=palette.road, linewidth=1.0,
                                  linestyle=(0, (3, 2)), zorder=2)[0],
            profile=profile_ax.plot([], [], color=palette.road, zorder=3)[0],
            nodes=profile_ax.plot([], [], "o", markersize=7, markerfacecolor=palette.surface,
                                  markeredgecolor=palette.ink, markeredgewidth=1.5, zorder=5)[0],
            selected=profile_ax.plot([], [], "o", markersize=9, markerfacecolor=palette.ink,
                                     markeredgecolor=palette.surface, markeredgewidth=1.5,
                                     zorder=6)[0],
            velocity=velocity_ax.plot([], [], color=palette.road)[0],
        )

        profile_ax.axhline(0, color=palette.axis, linewidth=0.8, zorder=0)
        profile_ax.set_title(f"road  |  {describe(case.road, road)}" if road else "road")
        profile_ax.set_ylabel(f"height ({units.label('mm')})")
        profile_ax.tick_params(labelbottom=False)

        velocity_ax.axhline(0, color=palette.axis, linewidth=0.8)
        velocity_ax.set_ylabel(units.label("m/s"))
        velocity_ax.set_xlabel(f"distance from the car's start ({units.label('dist')})")
        velocity_ax.set_title(
            f"vertical road velocity at {units.show(case.road.speed, 'km/h')}"
            + (f"  |  peak {units.show(road.peak_velocity(), 'm/s', 2)}" if road else "")
        )

        refresh_road(plot, road, selected, rescale=True)

        if road is None:
            profile_ax.text(0.5, 0.5, problem, transform=profile_ax.transAxes,
                            ha="center", va="center", fontsize=9, color=palette.ink_secondary)

    return plot


# ---------------------------------------------------------------------------
# 4. RESPONSE VIEW (ONE RUN)
# ---------------------------------------------------------------------------

def _airborne_spans(time, contact_force):
    """(start, end) time pairs where the tire is off the ground."""

    airborne = contact_force <= 0.0
    edges = np.flatnonzero(np.diff(airborne.astype(int)))

    starts = list(edges[airborne[edges + 1]] + 1)
    ends = list(edges[~airborne[edges + 1]])

    if airborne[0]:
        starts.insert(0, 0)
    if airborne[-1]:
        ends.append(len(airborne) - 1)

    return [(time[a], time[b]) for a, b in zip(starts, ends)]


def plot_response(fig, evaluation, palette=GRAY_PLOT):
    """Six panels: displacements, travel, body accel, ride height, tire load, damper."""

    result = evaluation.result
    metrics = evaluation.metrics
    limits = evaluation.case.limits
    passed = {check.key: check.passed for check in evaluation.checks}

    time = result.time

    with matplotlib.rc_context(style(palette)):

        _new_page(fig, palette)

        axes = fig.subplots(2, 3)
        (disp_ax, travel_ax, accel_ax), (height_ax, tire_ax, damper_ax) = axes

        # One shared time axis; units are in the titles to save space
        for ax in (travel_ax, accel_ax, height_ax, tire_ax):
            ax.sharex(disp_ax)

        for ax in (disp_ax, travel_ax):
            ax.tick_params(labelbottom=False)

        for ax in (height_ax, tire_ax):
            ax.set_xlabel("time (s)")

        # --------------------------------------------------
        # Displacements
        # --------------------------------------------------

        disp_ax.fill_between(time, result.road_displacement * 1000, 0,
                             color=palette.road_fill, linewidth=0)
        disp_ax.plot(time, result.road_displacement * 1000, color=palette.road, linewidth=1.2,
                     label="road")
        disp_ax.plot(time, result.unsprung_displacement * 1000, color=palette.wheel, label="wheel")
        disp_ax.plot(time, result.sprung_displacement * 1000, color=palette.body, label="body")
        disp_ax.set_title("displacement (mm)")
        disp_ax.legend(loc="upper right", ncols=3, handlelength=1.4, columnspacing=1.0)
        disp_ax.set_xlim(time[0], time[-1])

        # --------------------------------------------------
        # Suspension travel (+ = rebound, - = compression)
        # --------------------------------------------------

        travel = result.suspension_travel * 1000

        travel_ax.axhline(0, color=palette.axis, linewidth=0.8)
        travel_ax.plot(time, travel, color=palette.body)
        _limit_line(travel_ax, limits.max_rebound * 1000, "rebound limit", label_below=True,
                    palette=palette)
        _limit_line(travel_ax, -limits.max_compression * 1000, "compression limit",
                    palette=palette)
        travel_ax.set_title("suspension travel (mm, + = rebound)")
        travel_ax.set_ylim(
            1.15 * min(travel.min(), -limits.max_compression * 1000),
            1.15 * max(travel.max(), limits.max_rebound * 1000),
        )

        i = int(np.argmin(travel))
        _mark_extreme(travel_ax, time[i], travel[i], f"comp {-travel[i]:.1f} mm",
                      not passed["compression"], palette)

        # --------------------------------------------------
        # Body acceleration
        # --------------------------------------------------

        accel = result.sprung_acceleration / GRAVITY
        accel_limit = limits.max_body_acceleration / GRAVITY

        accel_ax.axhline(0, color=palette.axis, linewidth=0.8)
        accel_ax.plot(time, accel, color=palette.body)
        _limit_line(accel_ax, accel_limit, f"limit {accel_limit:.2f} g", label_below=True,
                    palette=palette)
        _limit_line(accel_ax, -accel_limit, "", palette=palette)
        accel_ax.set_title("body acceleration (g)")
        accel_reach = 1.15 * max(np.abs(accel).max(), accel_limit)
        accel_ax.set_ylim(-accel_reach, accel_reach)

        i = int(np.argmax(np.abs(accel)))
        _mark_extreme(accel_ax, time[i], accel[i], f"{abs(accel[i]):.2f} g",
                      not passed["body_acceleration"], palette)

        # --------------------------------------------------
        # Ride height
        # --------------------------------------------------

        ride_height = result.ride_height * 1000

        height_ax.plot(time, ride_height, color=palette.body)
        _limit_line(height_ax, limits.min_ride_height * 1000,
                    f"min {limits.min_ride_height * 1000:.1f} mm", palette=palette)
        height_ax.set_title("ride height at this corner (mm)")
        height_ax.set_ylim(
            min(limits.min_ride_height * 1000, ride_height.min()) - 2,
            ride_height.max() + 0.12 * (ride_height.max() - limits.min_ride_height * 1000),
        )

        i = int(np.argmin(ride_height))
        _mark_extreme(height_ax, time[i], ride_height[i], f"{ride_height[i]:.1f} mm",
                      not passed["ride_height"], palette)

        # --------------------------------------------------
        # Tire contact force (shaded = tire in the air)
        # --------------------------------------------------

        for start, end in _airborne_spans(time, result.contact_force):
            tire_ax.axvspan(start, end, color=palette.limit, alpha=0.12, linewidth=0)

        tire_ax.axhline(result.static_tire_load, color=palette.axis, linewidth=1.0)
        tire_ax.annotate("static", xy=(1.0, result.static_tire_load),
                         xycoords=("axes fraction", "data"), xytext=(-3, 2),
                         textcoords="offset points", ha="right", va="bottom",
                         fontsize=7.5, color=palette.ink_secondary)
        tire_ax.plot(time, result.contact_force, color=palette.wheel)
        tire_ax.set_ylim(0, result.contact_force.max() * 1.1)

        air_text = f"  |  airborne {metrics.air_time * 1000:.0f} ms" if metrics.air_time > 0 else ""
        tire_ax.set_title(f"tire load (N){air_text}")

        i = int(np.argmin(result.contact_force))
        _mark_extreme(tire_ax, time[i], result.contact_force[i],
                      f"{result.contact_force[i]:.0f} N ({metrics.max_tire_load_loss * 100:.0f} % lost)",
                      not passed["contact"], palette)

        # --------------------------------------------------
        # Damper (shaft / dyno view)
        # --------------------------------------------------

        motion_ratio = evaluation.case.corner.motion_ratio
        damper = build_damper(evaluation.case.corner)

        reach = max(np.abs(result.damper_velocity).max() * 1.15, 0.05)
        shaft_velocity = np.linspace(-reach, reach, 301)
        shaft_force = damper.curve(shaft_velocity / motion_ratio) / motion_ratio

        damper_ax.axhline(0, color=palette.axis, linewidth=0.8)
        damper_ax.axvline(0, color=palette.axis, linewidth=0.8)
        damper_ax.plot(shaft_velocity, shaft_force, color=palette.ink_muted, linewidth=1.2,
                       label="damper curve")
        damper_ax.plot(result.damper_velocity, result.damper_force, color=palette.body,
                       linewidth=1.4, label="this run")
        damper_ax.set_title("damper force at shaft (N)")
        damper_ax.set_xlabel("shaft velocity (m/s, + = rebound)")
        damper_ax.legend(loc="upper left", handlelength=1.4)


# ---------------------------------------------------------------------------
# 5. SWEEP VIEW
# ---------------------------------------------------------------------------

@dataclass
class SweepPlot:
    """What the app needs to make the sweep charts interactive."""

    map_ax: object = None
    trade_ax: object = None
    trade_points: list = field(default_factory=list)       # sweep points, scatter order
    trade_xy: np.ndarray = None                            # their (x, y) in data units
    cell_points: dict = field(default_factory=dict)        # (col, row) -> best point there
    map_axes: tuple = ()


def _tick_labels(spec, values, max_labels=9):
    """Formatted tick labels, thinned out if there are many values."""

    step = max(1, int(np.ceil(len(values) / max_labels)))

    positions = list(range(0, len(values), step))

    return positions, [spec.format(values[i]) for i in positions]


def _axis_title(spec):
    unit = f" ({spec.unit})" if spec.unit and spec.unit != "-" else ""
    return f"{spec.label}{unit}"


def _shorten_crowded_title(fig, title, note, short):
    """
    Use `short` for a left title that runs into the right-aligned `note` above
    the same axes (long metric names with several swept variables). Needs the
    final layout, so the figure is laid out once without drawing; the axes
    positions are put back afterwards, so the real draw lays it out the same
    way it would have without this check.
    """

    positions = [
        (ax, ax.get_position(original=True).frozen(), ax.get_position().frozen())
        for ax in fig.axes
    ]

    fig.draw_without_rendering()

    if title.get_window_extent().x1 + 6 > note.get_window_extent().x0:
        title.set_text(short)

    for ax, original, active in positions:
        ax._set_position(original, which="original")
        ax._set_position(active, which="active")


def plot_sweep(fig, sweep, metric, x_axis=0, y_axis=1, palette=GRAY_PLOT, rank_metrics=None):
    """
    Left: best passing value of `metric` for each combination of two swept
    variables (a line if only one is swept). Right: every setup on a
    body-accel vs grip chart.

    rank_metrics is the table `metric` is looked up in (default RANK_METRICS;
    the half car passes HALF_CAR_RANK_METRICS).
    """

    info = SweepPlot()

    valid = [point for point in sweep.points if point.evaluation is not None]

    if not valid:
        plot_message(fig, "no sweep points could be run", palette)
        return info

    rank = (RANK_METRICS if rank_metrics is None else rank_metrics)[metric]
    best = sweep.best(rank)
    unit = f" {rank.unit}"

    with matplotlib.rc_context(style(palette)):

        _new_page(fig, palette)

        map_ax, trade_ax = fig.subplots(1, 2, width_ratios=[1.1, 1.0])
        info.map_ax, info.trade_ax = map_ax, trade_ax

        # --------------------------------------------------
        # Metric map
        # --------------------------------------------------

        # Variables not on the map: each cell shows the best setup over them
        other = [axis.spec.name for i, axis in enumerate(sweep.axes) if i not in (x_axis, y_axis)]
        other_note = None
        if other:
            other_note = map_ax.set_title(f"best over {', '.join(other)}", loc="right",
                                          fontsize=7.5, color=palette.ink_muted)

        two_d = len(sweep.axes) >= 2 and y_axis is not None

        x_spec = sweep.axes[x_axis].spec
        x_values = sweep.grids[x_axis]

        info.cell_points = sweep.best_per_cell(rank, x_axis, y_axis if two_d else None)

        if two_d:

            info.map_axes = (x_axis, y_axis)

            y_spec = sweep.axes[y_axis].spec
            y_values = sweep.grids[y_axis]

            values = np.full((len(y_values), len(x_values)), np.nan)
            for (column, row), point in info.cell_points.items():
                values[row, column] = rank.display(point.evaluation.metrics)

            # Gray only where setups were run and none passed
            # (a cancelled sweep leaves cells that were never run blank)
            ran = np.zeros(values.shape, dtype=bool)
            for point in valid:
                ran[point.index[y_axis], point.index[x_axis]] = True

            failed = np.isnan(values) & ran

            x_edges = np.arange(len(x_values) + 1) - 0.5
            y_edges = np.arange(len(y_values) + 1) - 0.5

            map_ax.grid(False)

            # (a value can be missing: inf when 75 m is not reached, left blank)
            if np.isfinite(values).any():
                mesh = map_ax.pcolormesh(
                    x_edges, y_edges, np.ma.masked_invalid(values),
                    cmap=map_colormap(palette), edgecolors=palette.surface, linewidth=2,
                )
                colorbar = fig.colorbar(mesh, ax=map_ax, shrink=0.9, pad=0.02)
                colorbar.set_label(f"{rank.label} ({rank.unit})")
                colorbar.outline.set_visible(False)
                colorbar.ax.tick_params(labelsize=7.5)

            if failed.any():
                map_ax.pcolormesh(
                    x_edges, y_edges, np.ma.masked_where(~failed, np.ones_like(values)),
                    cmap=ListedColormap([palette.failed]), edgecolors=palette.surface,
                    linewidth=2,
                )

            if best is not None and best.feasible:
                bx, by = best.index[x_axis], best.index[y_axis]
                map_ax.add_patch(Rectangle((bx - 0.5, by - 0.5), 1, 1, fill=False,
                                           edgecolor=palette.ink, linewidth=2.2, zorder=4))
                # Lightest cell when lower is better, darkest when higher is
                # No unit after a missing value ("not reached")
                best_unit = unit if np.isfinite(rank.display(best.evaluation.metrics)) else ""
                map_ax.annotate(f"best\n{rank.format(best.evaluation.metrics)}{best_unit}",
                                xy=(bx, by), ha="center", va="center", fontsize=7.5,
                                zorder=5,
                                color=palette.ink if rank.lower_is_better else palette.surface)

            positions, labels = _tick_labels(x_spec, x_values)
            map_ax.set_xticks(positions, labels)
            positions, labels = _tick_labels(y_spec, y_values)
            map_ax.set_yticks(positions, labels)
            map_ax.set_xlim(x_edges[0], x_edges[-1])
            map_ax.set_ylim(y_edges[0], y_edges[-1])
            map_ax.set_xlabel(_axis_title(x_spec))
            map_ax.set_ylabel(_axis_title(y_spec))
            map_title = map_ax.set_title(f"{rank.label} (gray = fails)")
            short_title = f"{rank.short} (gray = fails)"

        else:

            info.map_axes = (x_axis,)

            positions = np.arange(len(x_values))
            values = np.full(len(x_values), np.nan)
            for (column, _), point in info.cell_points.items():
                values[column] = rank.display(point.evaluation.metrics)

            map_ax.plot(positions, values, color=palette.body, marker="o", markersize=5,
                        markeredgecolor=palette.surface, markeredgewidth=1.2, label="passes")

            # Values where setups ran but none passed: x along the bottom edge
            ran = {point.index[x_axis] for point in valid}
            failing = [i for i in positions if np.isnan(values[i]) and i in ran]
            if failing:
                map_ax.plot(failing, [0.04] * len(failing), transform=map_ax.get_xaxis_transform(),
                            linestyle="none", marker="x", color=palette.failed,
                            label="fails a limit")

            ticks, labels = _tick_labels(x_spec, x_values)
            map_ax.set_xticks(ticks, labels)
            map_ax.set_xlim(-0.5, len(x_values) - 0.5)
            map_ax.set_xlabel(_axis_title(x_spec))
            map_ax.set_ylabel(f"{rank.label} ({rank.unit})")
            map_title = map_ax.set_title(f"best {rank.label}")
            short_title = f"best {rank.short}"
            map_ax.legend(loc="best")

        # --------------------------------------------------
        # Trade-off: body acceleration vs tire load loss
        # --------------------------------------------------

        accel = np.array([p.evaluation.metrics.max_body_acceleration / GRAVITY for p in valid])
        load_loss = np.array([p.evaluation.metrics.max_tire_load_loss * 100 for p in valid])
        feasible = np.array([p.feasible for p in valid])

        info.trade_points = valid
        info.trade_xy = np.column_stack([accel, load_loss])

        if (~feasible).any():
            trade_ax.scatter(accel[~feasible], load_loss[~feasible], marker="x", s=22,
                             color=palette.failed, linewidths=1.2, label="fails a limit",
                             zorder=2)

        if feasible.any():
            trade_ax.scatter(accel[feasible], load_loss[feasible], marker="o", s=30,
                             color=palette.body, edgecolors=palette.surface, linewidths=1.0,
                             label="passes", zorder=3)

        if best is not None and best.feasible:
            bx = best.evaluation.metrics.max_body_acceleration / GRAVITY
            by = best.evaluation.metrics.max_tire_load_loss * 100
            trade_ax.scatter([bx], [by], marker="o", s=90, color=palette.ink,
                             edgecolors=palette.surface, linewidths=1.5, zorder=4,
                             label=f"best {rank.label}")
            trade_ax.annotate("best", xy=(bx, by), xytext=(7, -2), textcoords="offset points",
                              fontsize=8, color=palette.ink)

        accel_limit = valid[0].evaluation.case.limits.max_body_acceleration / GRAVITY
        if accel_limit <= accel.max() * 1.6:
            _limit_line(trade_ax, accel_limit, f"limit {accel_limit:.2f} g", horizontal=False,
                        palette=palette)

        trade_ax.set_title("trade-off  |  body control vs grip")
        trade_ax.set_title("lower left = better", loc="right", fontsize=7.5,
                           color=palette.ink_muted)
        trade_ax.set_xlabel("peak body acceleration (g)")
        trade_ax.set_ylabel("most tire load lost (%)")
        trade_ax.set_ylim(min(-2, load_loss.min() - 4), 104)
        trade_ax.legend(loc="best")

        # Only the half car's longer metric labels need this; the quarter
        # car's figure stays exactly as before
        if other_note is not None and rank_metrics not in (None, RANK_METRICS):
            _shorten_crowded_title(fig, map_title, other_note, short_title)

    return info
