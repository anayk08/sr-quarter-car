"""
Full-car parameter registry: the quarter-car registry rebased onto a FullCarCase.
"""

# ---------------------------------------------------------------------------
# FULL-CAR PARAMETER REGISTRY
#
#   Same ParamSpec / DerivedSpec objects as parameters.py, so the GUI form and
#   the sweep work on a FullCarCase the way they do on a DesignCase and the
#   half car's HalfCarCase.
#
#   The app shows the car LEFT = RIGHT (like the half car's front / rear
#   columns): every quarter-car corner input becomes a front / rear pair, and
#   setting "front spring rate" sets the front-left AND front-right corner.
#
#     quarter   "spring_rate"        ("corner", "spring_rate")
#     full      "front_spring_rate"  front_left and front_right spring_rate
#               "rear_spring_rate"   rear_left and rear_right spring_rate
#
#   A car with different left and right corners can still be built and run
#   in a script (FullCarCase); the form shows its left-hand corners.
#
#   Full-car sections, on top of the half car's:
#     chassis     wheelbase, front / rear track, CG height, pitch and roll
#                 inertia (blank = the corner masses as points)
#     roll        antiroll bar and roll-centre height, front / rear
#     cornering   a steady lateral acceleration, ramped in (roll, lateral
#                 load transfer, LLTD)
#     road        + which wheels the road feature is under (both sides,
#                 left side, right side)
#
#   check_case_fc checks the inputs that need more than one value
#   (ModelRegistry.check_case), by form key.
#
#   DERIVED_FC holds the read-only values shown in the form.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------

import functools
import math
from dataclasses import replace

from quartercar.config import GRAVITY, get_value, with_value
from quartercar.damper import build_damper
from quartercar.road import make_road

from .fullcar import BUMP_SIDES, DRIVE_MODES, check_case, full_car_modes, steady_state_cornering
from . import units
from .parameters import MM, PARAMETERS, DerivedSpec, ParamSpec, scaled_damper


# ---------------------------------------------------------------------------
# 2. INPUT PARAMETERS
# ---------------------------------------------------------------------------

AXLES = ("front", "rear")

# The two corners an axle input sets
AXLE_CORNERS = {"front": ("front_left", "front_right"), "rear": ("rear_left", "rear_right")}

SECTIONS_FC = [
    "chassis",
    "roll",
    "corner mass",
    "spring",
    "tire",
    "damper",
    "ride height",
    "aero",
    "drive & tire",
    "cornering",
    "road",
    "design limits",
    "simulation",
]

RIDE_HEIGHT_SECTION = "ride height"

DEG = math.pi / 180     # N*m/deg -> N*m/rad


CHASSIS = [
    ParamSpec(
        "wheelbase", "wheelbase", "chassis", ("car", "wheelbase"),
        unit="mm", scale=MM, decimals=1, positive=True, maximum=5000,
        help="Front to rear axle. The rear tires reach each road feature "
             "wheelbase / speed after the front. FSAE minimum is 1525 mm (60 in).",
        sweep_range=(1500, 1600, 25),
    ),
    ParamSpec(
        "front_track", "front track", "chassis", ("car", "front_track"),
        unit="mm", scale=MM, decimals=0, positive=True, maximum=3000,
        column="front", row="track",
        help="Center to center of the front tires.",
        sweep_range=(1150, 1270, 30),
    ),
    ParamSpec(
        "rear_track", "rear track", "chassis", ("car", "rear_track"),
        unit="mm", scale=MM, decimals=0, positive=True, maximum=3000,
        column="rear", row="track",
        help="Center to center of the rear tires.",
        sweep_range=(1150, 1270, 30),
    ),
    ParamSpec(
        "cg_height", "CG height", "chassis", ("drive", "cg_height"),
        unit="mm", scale=MM, decimals=1, positive=True, maximum=2000,
        help="Height of the sprung mass CG above the ground, at static ride height. "
             "Sets the pitch moment of acceleration and drag, and the roll moment "
             "of cornering.",
        sweep_range=(260, 320, 10),
    ),
    ParamSpec(
        "pitch_inertia", "pitch inertia Iyy", "chassis", ("car", "pitch_inertia"),
        short="pitch inertia", unit="kg·m²", decimals=1, positive=True, maximum=5000,
        optional=True,
        help="Sprung mass, about the CG. Blank = the four corner masses as points "
             "(front and rear ends then move independently).",
        sweep_range=(150, 300, 50),
    ),
    ParamSpec(
        "roll_inertia", "roll inertia Ixx", "chassis", ("car", "roll_inertia"),
        short="roll inertia", unit="kg·m²", decimals=1, positive=True, maximum=5000,
        optional=True,
        help="Sprung mass, about the CG. Blank = the four corner masses as points. "
             "The baseline's 30 kg·m² is a typical FSAE value, not measured.",
        sweep_range=(20, 50, 10),
    ),
]


ROLL = [
    ParamSpec(
        "front_arb", "front anti-roll bar", "roll", ("car", "front_arb"),
        short="front ARB", unit="Nm/deg", scale=DEG, decimals=0, minimum=0, maximum=100000,
        column="front", row="anti-roll bar (ARB)",
        help="Roll stiffness the bar adds, at the wheels. 0 = no bar.",
        sweep_range=(0, 900, 150),
    ),
    ParamSpec(
        "rear_arb", "rear anti-roll bar", "roll", ("car", "rear_arb"),
        short="rear ARB", unit="Nm/deg", scale=DEG, decimals=0, minimum=0, maximum=100000,
        column="rear", row="anti-roll bar (ARB)",
        help="Roll stiffness the bar adds, at the wheels. 0 = no bar.",
        sweep_range=(0, 900, 150),
    ),
    ParamSpec(
        "front_roll_centre", "front roll center height", "roll", ("car", "front_roll_centre"),
        short="front RC", unit="mm", scale=MM, decimals=1, minimum=-500, maximum=1000,
        column="front", row="roll center height",
        help="Above the ground. The lateral force at the roll center goes straight "
             "into the tires (geometric load transfer); only the arm from the roll "
             "center to the CG rolls the body.",
        sweep_range=(10, 60, 10),
    ),
    ParamSpec(
        "rear_roll_centre", "rear roll center height", "roll", ("car", "rear_roll_centre"),
        short="rear RC", unit="mm", scale=MM, decimals=1, minimum=-500, maximum=1000,
        column="rear", row="roll center height",
        help="Above the ground. See the front roll center height.",
        sweep_range=(10, 60, 10),
    ),
]


AERO = [
    ParamSpec(
        "lift_area", "downforce coefficient ClA", "aero", ("drive", "lift_area"),
        short="ClA", unit="m²", decimals=2, minimum=-5, maximum=20,
        help="Whole car. Downforce = 0.5 x air density x ClA x speed². Negative = lift.",
        sweep_range=(2.0, 4.0, 0.5),
    ),
    ParamSpec(
        "drag_area", "drag coefficient CdA", "aero", ("drive", "drag_area"),
        short="CdA", unit="m²", decimals=2, minimum=0, maximum=10,
        help="Whole car. Drag = 0.5 x air density x CdA x speed², at CG height.",
        sweep_range=(0.8, 1.8, 0.25),
    ),
    ParamSpec(
        "air_density", "air density", "aero", ("drive", "air_density"),
        unit="kg/m³", decimals=3, positive=True, maximum=2,
    ),
    ParamSpec(
        "aero_balance", "aero balance (% front)", "aero", ("drive", "aero_balance"),
        short="aero balance", unit="%", scale=100, decimals=1, minimum=0, maximum=100,
        help="Front axle share of the downforce, split equally left / right.",
        sweep_range=(42.5, 52.5, 2.5),
    ),
]


DRIVE = [
    ParamSpec(
        "drive_mode", "drive mode", "drive & tire", ("drive", "mode"),
        choices=DRIVE_MODES,
        help="hold speed: the drive pushes exactly the aero drag, so the car holds "
             "its speed (ride and cornering studies).\n"
             "tractive force: a constant force from the drive start "
             "(acceleration and braking studies).",
    ),
    ParamSpec(
        "tractive_force", "tractive force", "drive & tire", ("drive", "tractive_force"),
        unit="N", decimals=0, minimum=-20000, maximum=20000,
        help="Whole car, at the tires. Split front / rear by the drive torque split "
             "(or the brake bias when negative), equally left / right. Negative = braking. "
             "Only used in tractive force mode.",
        sweep_range=(1000, 4000, 500),
    ),
    ParamSpec(
        "drive_split", "drive torque split (front)", "drive & tire", ("drive", "drive_split"),
        short="drive split", unit="%", scale=100, decimals=0, minimum=0, maximum=100,
        help="Front axle share of the drive torque. 0 % = rear-wheel drive, "
             "50 % = equal four-wheel drive.",
        sweep_range=(0, 50, 10),
    ),
    ParamSpec(
        "brake_bias", "brake bias (front)", "drive & tire", ("drive", "brake_bias"),
        short="brake bias", unit="%", scale=100, decimals=0, minimum=0, maximum=100,
        help="Front axle share of the brake torque (braking runs: negative tractive "
             "force). The SR-18 balance bar adjusts about ±12.5 % around nominal.",
        sweep_range=(65, 85, 5),
    ),
    ParamSpec(
        "drive_start", "drive start", "drive & tire", ("drive", "drive_start"),
        unit="s", decimals=2, minimum=0, maximum=60,
        help="When the tractive force starts (tractive force mode).",
    ),
    ParamSpec(
        "initial_speed", "initial speed", "drive & tire", ("drive", "initial_speed"),
        unit="km/h", scale=3.6, decimals=1, minimum=0, maximum=400, optional=True,
        help="Speed at the start. Blank = the road's vehicle speed. "
             "0 = standing start (needs a run time).",
    ),
    ParamSpec(
        "run_time", "run time", "drive & tire", ("drive", "run_time"),
        unit="s", decimals=2, minimum=0, maximum=60,
        help="0 = until the rear tires are past the road, plus the time after the "
             "road, at the initial speed.",
    ),
    ParamSpec(
        "peak_mu", "peak friction μ", "drive & tire", ("drive", "peak_mu"),
        short="peak mu", unit="-", decimals=2, positive=True, maximum=5,
        help="Largest tire force / load. Fx = mu Fz tanh(C_kappa kappa / mu).",
        sweep_range=(1.2, 1.8, 0.1),
    ),
    ParamSpec(
        "slip_stiffness", "slip stiffness Cκ", "drive & tire", ("drive", "slip_stiffness"),
        short="slip stiffness", unit="1/load", decimals=1, positive=True, maximum=200,
        help="dFx / d(slip ratio) per newton of load, at zero slip.",
        sweep_range=(10, 30, 5),
    ),
    ParamSpec(
        "wheel_inertia", "wheel inertia", "drive & tire", ("drive", "wheel_inertia"),
        unit="kg·m²", decimals=3, positive=True, maximum=10,
        help="Per wheel, including its share of the drivetrain.",
    ),
]


CORNERING = [
    ParamSpec(
        "lateral_g", "lateral acceleration", "cornering", ("lateral", "acceleration"),
        short="lateral g", unit="g", scale=1 / GRAVITY, decimals=2, minimum=-5, maximum=5,
        help="Steady cornering load on the car. + = left turn (the right tires "
             "gain load), - = right turn. 0 = straight line. This loads the body "
             "and tires; it is not a handling model (no steering, yaw or slip angles).",
        sweep_range=(0.5, 1.5, 0.25),
    ),
    ParamSpec(
        "lateral_start", "ramp starts at", "cornering", ("lateral", "start"),
        unit="s", decimals=2, minimum=0, maximum=60,
        help="When the lateral acceleration starts to build up.",
    ),
    ParamSpec(
        "lateral_ramp", "ramp time", "cornering", ("lateral", "ramp_time"),
        unit="s", decimals=2, minimum=0, maximum=60,
        help="Time from 0 to the full lateral acceleration. 0 = a step.",
    ),
]


BUMP_SIDE = ParamSpec(
    "bump_side", "road feature under", "road", ("bump_side",),
    choices=BUMP_SIDES,
    help="Which wheels drive over the road feature. One side only rolls and "
         "warps the car; the other side drives on a flat road.",
)


# ------------------------------------------------
# Corner inputs: one front / rear pair each, setting both sides
# ------------------------------------------------

def _get_axle(corners, sub_path, case):
    return get_value(case, ("car", corners[0]) + sub_path)


def _set_axle(corners, sub_path, case, value):

    for corner in corners:
        case = with_value(case, ("car", corner) + sub_path, value)

    return case


def _axle_spec(spec, axle):
    """One axle's copy of a quarter-car corner spec (both wheels of the axle)."""

    label = spec.label.replace("(this corner)", "").replace(" on this corner", "").strip()
    row = label.split(" (")[0] if label.endswith(")") else label
    corners = AXLE_CORNERS[axle]
    sub_path = spec.path[1:]

    help = spec.help
    if spec.key == "sprung_mass":
        help = ("One corner's share of chassis + driver (one wheel). "
                "The four corners set the CG position.")

    return spec.copy(
        key=f"{axle}_{spec.key}",
        label=f"{axle} {label}",
        path=(),
        short=f"{axle} {spec.name.replace('(this corner)', '').strip()}",
        column=axle,
        row=row,
        help=help,
        section=RIDE_HEIGHT_SECTION if spec.section == "ride height & downforce" else spec.section,
        getter=functools.partial(_get_axle, corners, sub_path),
        setter=functools.partial(_set_axle, corners, sub_path),
    )


CORNER_PARAMETERS_FC = [
    _axle_spec(spec, axle)
    for spec in PARAMETERS if spec.path[0] == "corner" and spec.key != "downforce"
    for axle in AXLES
]

_ROAD_SPECS = [spec for spec in PARAMETERS if spec.path[0] == "road"]

PARAMETERS_FC = [
    *CHASSIS,
    *ROLL,
    *CORNER_PARAMETERS_FC,
    *AERO,
    *DRIVE,
    *CORNERING,
    BUMP_SIDE,
    *_ROAD_SPECS,
    *[spec for spec in PARAMETERS if spec.path[0] not in ("corner", "road")],
]

PARAMETER_BY_KEY_FC = {spec.key: spec for spec in PARAMETERS_FC}


# ---------------------------------------------------------------------------
# 3. DAMPING SCALES (SWEEP ONLY)
# ---------------------------------------------------------------------------

def _scale_axle_damping(case, axle, factor):
    """Multiply all four damping ratios of both wheels of one axle."""

    for corner in AXLE_CORNERS[axle]:
        damper = getattr(case.car, corner).damper
        case = with_value(case, ("car", corner, "damper"), scaled_damper(damper, factor))

    return case


def scale_front_damping(case, factor):
    return _scale_axle_damping(case, "front", factor)


def scale_rear_damping(case, factor):
    return _scale_axle_damping(case, "rear", factor)


def scale_damping(case, factor):
    return scale_rear_damping(scale_front_damping(case, factor), factor)


def unit_scale(case):
    """A scale is relative to the form, so it always reads 1."""

    return 1.0


def _damping_scale_spec(key, label, help, setter):
    return ParamSpec(
        key, label, "damper", (),
        unit="x", decimals=2, positive=True, maximum=10,
        help=help,
        sweep_range=(0.50, 1.50, 0.25),
        getter=unit_scale,
        setter=setter,
    )


DAMPING_SCALE_FC = _damping_scale_spec(
    "damping_scale", "damping scale",
    "Multiplies all four damping ratios of all four corners from the form.",
    scale_damping,
)

FRONT_DAMPING_SCALE = _damping_scale_spec(
    "front_damping_scale", "front damping scale",
    "Multiplies all four damping ratios of both front corners from the form.",
    scale_front_damping,
)

REAR_DAMPING_SCALE = _damping_scale_spec(
    "rear_damping_scale", "rear damping scale",
    "Multiplies all four damping ratios of both rear corners from the form.",
    scale_rear_damping,
)

_FIRST_SWEEP_KEYS = (
    "front_spring_rate",
    "rear_spring_rate",
    "front_arb",
    "rear_arb",
    "damping_scale",
    "front_damping_scale",
    "rear_damping_scale",
    "front_motion_ratio",
    "rear_motion_ratio",
    "front_roll_centre",
    "rear_roll_centre",
    "front_track",
    "rear_track",
    "cg_height",
    "lateral_g",
    "wheelbase",
    "lift_area",
    "aero_balance",
    "tractive_force",
)

_SCALES = {spec.key: spec for spec in (DAMPING_SCALE_FC, FRONT_DAMPING_SCALE, REAR_DAMPING_SCALE)}

SWEEP_VARIABLES_FC = {
    spec.key: spec
    for spec in [
        *[_SCALES.get(key) or PARAMETER_BY_KEY_FC[key] for key in _FIRST_SWEEP_KEYS],
        *[spec for spec in PARAMETERS_FC
          if spec.sweep_range and spec.key not in _FIRST_SWEEP_KEYS],
    ]
}

# Default sweep rows in the GUI: (variable, enabled). At most 4.
DEFAULT_SWEEP_ROWS_FC = [
    ("front_spring_rate", True),
    ("rear_spring_rate", True),
    ("front_arb", False),
    ("damping_scale", True),
]


# ---------------------------------------------------------------------------
# 4. DERIVED VALUES (READ-ONLY, SHOWN IN THE FORM)
# ---------------------------------------------------------------------------

def road_tire_radius(case):
    """Tire radius the road is built with: the smallest wheel drops furthest into a hole."""

    return min(corner.tire_radius for corner in case.car.corners)


def _road(case):
    return make_road(case.road, road_tire_radius(case))


def _front(case):
    return case.car.front_left


def _rear(case):
    return case.car.rear_left


def _axles(case, value, metric_unit, decimals=0):
    """
    'F x  |  R y unit' for a corner property or a function of the corner
    (left wheels). Values in SI, shown in the current unit system.
    """

    def text(corner):
        number = value(corner) if callable(value) else getattr(corner, value)
        return units.show(number, metric_unit, decimals, unit=False)

    return f"F {text(_front(case))}  |  R {text(_rear(case))} {units.label(metric_unit)}"


def _whole_car_text(case):
    return f"{units.show(case.car.mass, 'kg')}  (sprung {units.show(case.car.sprung_mass, 'kg', 1)})"


def _cg_text(case):

    car = case.car
    front = sum(c.sprung_mass + c.unsprung_mass for c in car.corners[:2])

    return (
        f"{units.show(car.cg_to_front, 'mm', 0, unit=False)} / "
        f"{units.show(car.cg_to_rear, 'mm')}  "
        f"(front {100 * front / car.mass:.1f} %)"
    )


def _inertia_text(case):

    car = case.car

    def text(value, given):
        return units.show(value, "kg·m²", unit=False) + ("" if given is not None else " (points)")

    return (
        f"Iyy {text(car.Iyy, car.pitch_inertia)}  |  "
        f"Ixx {text(car.Ixx, car.roll_inertia)} {units.label('kg·m²')}"
    )


def _pitch_arm(case):
    return case.drive.cg_height - case.car.wheel_centre_height


def _load_transfer_text(case):

    car = case.car
    per_g = car.sprung_mass * GRAVITY * _pitch_arm(case) / car.wheelbase / 2

    return f"{units.show(per_g, 'N')} per wheel per g (front to rear)"


def _roll_stiffness_text(case):

    front, rear = case.car.roll_stiffness()

    return (f"F {units.show(front, 'Nm/deg', unit=False)}  |  "
            f"R {units.show(rear, 'Nm/deg')}")


def _steady(case, ay):
    return steady_state_cornering(case.car, case.drive, ay)


def _roll_gradient_text(case):

    hand = _steady(case, GRAVITY)

    return f"{math.degrees(hand['roll']):.2f} deg/g  |  LLTD {100 * hand['lltd']:.1f} % front"


def _cornering_text(case):

    ay = case.lateral.acceleration

    if abs(ay) < 1e-9:
        return "straight line (no lateral load)"

    hand = _steady(case, ay)

    return (
        f"roll {math.degrees(abs(hand['roll'])):.2f} deg  |  transfer "
        f"F {units.show(hand['front'], 'N', unit=False)}  |  R {units.show(hand['rear'], 'N')}"
    )


def _named_modes(car):
    """
    full_car_modes by name. If a name comes up twice (front and rear ends
    alike, so the shapes mix), the body modes are named by frequency:
    bounce, pitch, roll; and the wheel modes front hop, front tramp, rear hop,
    rear tramp.
    """

    modes = full_car_modes(car)

    body_names = ("bounce", "pitch", "roll")
    wheel_names = ("front hop", "front tramp", "rear hop", "rear tramp")

    named = {}

    for names in (body_names, wheel_names):

        group = [mode for mode in modes if (mode["name"] in body_names) == (names is body_names)]

        if sorted(mode["name"] for mode in group) == sorted(names):
            named.update({mode["name"]: mode for mode in group})
        else:
            ordered = sorted(group, key=lambda mode: mode["frequency"])
            named.update(zip(names, ordered))

    return named


def _modes_text(case):

    modes = _named_modes(case.car)

    return "  |  ".join(f"{name} {modes[name]['frequency']:.2f}" for name in ("bounce", "pitch", "roll")) + " Hz"


def _hop_text(case):

    modes = _named_modes(case.car)

    return (
        f"hop F {modes['front hop']['frequency']:.1f}  |  R {modes['rear hop']['frequency']:.1f}  |  "
        f"tramp F {modes['front tramp']['frequency']:.1f}  |  R {modes['rear tramp']['frequency']:.1f} Hz"
    )


def _modal_damping_text(case):

    modes = _named_modes(case.car)

    def ratio(name):
        value = modes[name]["damping_ratio"]
        return "over" if value is None else f"{value:.2f}"

    return "  |  ".join(f"{name} {ratio(name)}" for name in ("bounce", "pitch", "roll"))


def _damper_pair(case, compression, rebound):

    def pair(corner):
        damper = build_damper(corner)
        return (f"{units.show(getattr(damper, compression), 'N·s/m', unit=False)} / "
                f"{units.show(getattr(damper, rebound), 'N·s/m', unit=False)}")

    return f"F {pair(_front(case))}  |  R {pair(_rear(case))} {units.label('N·s/m')}"


def _aero_sinks(case):
    """Ride height lost to downforce at the road speed (m), front and rear wheel."""

    drive = case.drive
    downforce = drive.downforce(case.road.speed)

    front = drive.aero_balance * downforce / 2
    rear = (1 - drive.aero_balance) * downforce / 2

    return front / _front(case).ride_rate, rear / _rear(case).ride_rate


def _ride_height_text(case):

    front, rear = _aero_sinks(case)

    return (
        f"F {units.show(_front(case).static_ride_height - front, 'mm', 1, unit=False)}  |  "
        f"R {units.show(_rear(case).static_ride_height - rear, 'mm', 1)}"
    )


def _aero_text(case):

    drive = case.drive
    speed = case.road.speed
    downforce = drive.downforce(speed)

    return (
        f"DF {units.show(downforce, 'N', unit=False)} "
        f"(F {units.show(drive.aero_balance * downforce, 'N', unit=False)} | "
        f"R {units.show((1 - drive.aero_balance) * downforce, 'N', unit=False)}), "
        f"drag {units.show(drive.drag(speed), 'N')}"
    )


def _aero_sink_text(case):

    front, rear = _aero_sinks(case)

    return f"F {units.show(front, 'mm', 1, unit=False)}  |  R {units.show(rear, 'mm', 1)}"


def traction_limit(case):
    """
    Largest acceleration (m/s^2) before a tire saturates, at rest (no aero),
    with the drive torque split, and the axle that limits it. Each wheel of
    the front axle gets split / 2 of the force (rear: (1 - split) / 2); load
    transfer ms a (h - R) / L comes off the front axle. Wheel inertia ignored.
    """

    car = case.car
    mu = case.drive.peak_mu
    split = case.drive.drive_split

    transfer = car.sprung_mass * _pitch_arm(case) / car.wheelbase      # N per m/s^2, per axle

    front_load = sum(c.sprung_mass + c.unsprung_mass for c in car.corners[:2]) * GRAVITY
    rear_load = sum(c.sprung_mass + c.unsprung_mass for c in car.corners[2:]) * GRAVITY

    # Front wheel: m a split / 2 = mu (front load - transfer a) / 2
    front_denominator = car.mass * split + mu * transfer
    front_limit = mu * front_load / front_denominator if split > 0 else math.inf

    # Rear wheel: m a (1 - split) / 2 = mu (rear load + transfer a) / 2
    rear_denominator = car.mass * (1 - split) - mu * transfer
    rear_limit = mu * rear_load / rear_denominator if rear_denominator > 0 else math.inf

    if front_limit <= rear_limit:
        return front_limit, "front"

    return rear_limit, "rear"


def _traction_text(case):

    acceleration, axle = traction_limit(case)

    return f"{acceleration / GRAVITY:.2f} g  ({axle}-limited, at rest)"


def _road_timing_text(case):

    road = _road(case)

    text = f"{(road.end_time - road.start_time) * 1000:.1f} ms"

    if case.road.profile == "rumble strip":
        text += f"  |  {road.speed / case.road.pitch:.1f} Hz"

    text += f"  |  rear tires +{case.car.wheelbase / case.road.speed * 1000:.0f} ms"

    return text


DERIVED_FC = [
    DerivedSpec(
        "cg_position", "CG to front / rear axle", "chassis", _cg_text,
        help="a / b, from the corners' sprung masses. Front share of the weight in brackets.",
    ),
    DerivedSpec(
        "inertias", "inertias used", "chassis", _inertia_text,
        help="The pitch and roll inertia the run uses; (points) = left blank, "
             "so the corner masses as points.",
    ),
    DerivedSpec(
        "load_transfer", "longitudinal load transfer", "chassis", _load_transfer_text,
        help="Tire load each rear wheel gains (and each front wheel loses) per g of "
             "acceleration: ms x g x (CG height - mean tire radius) / wheelbase / 2.",
    ),
    DerivedSpec(
        "roll_stiffness", "roll stiffness (with tires)", "roll", _roll_stiffness_text,
        help="Per axle: springs (wheel rate x track² / 2) + bar, in series with the tires.",
    ),
    DerivedSpec(
        "roll_gradient", "roll gradient (hand calc.)", "roll", _roll_gradient_text,
        help="Steady cornering, linear, no aero: body roll per g and the front share "
             "of the lateral load transfer (LLTD). More front roll stiffness or a "
             "higher front roll center = more LLTD = more understeer.",
    ),
    DerivedSpec(
        "whole_car", "whole car", "corner mass", _whole_car_text,
        help="Sanity check: should be close to car + driver mass.",
    ),
    DerivedSpec(
        "wheel_rate", "wheel rate", "spring",
        lambda case: _axles(case, "wheel_rate", "N/mm", 1),
    ),
    DerivedSpec(
        "ride_rate", "ride rate (with tire)", "spring",
        lambda case: _axles(case, "ride_rate", "N/mm", 1),
    ),
    DerivedSpec(
        "frequencies", "natural frequency", "spring", _modes_text,
        help="Body modes of the linearised 7-DOF model.",
    ),
    DerivedSpec(
        "hop_frequencies", "wheel modes", "spring", _hop_text,
        help="Hop: both wheels of an axle together. Tramp: opposite (axle roll).",
    ),
    DerivedSpec(
        "tire_damping", "tire damping", "tire",
        lambda case: _axles(case, "tire_damping", "N·s/m"),
    ),
    DerivedSpec(
        "critical_damping", "critical damping (wheel)", "damper",
        lambda case: _axles(case, "critical_damping", "N·s/m"),
    ),
    DerivedSpec(
        "low_speed", "low-speed comp / reb (wheel)", "damper",
        lambda case: _damper_pair(case, "c_LSC", "c_LSR"),
    ),
    DerivedSpec(
        "high_speed", "high-speed comp / reb (wheel)", "damper",
        lambda case: _damper_pair(case, "c_HSC", "c_HSR"),
    ),
    DerivedSpec(
        "modal_damping", "7-DOF modal damping", "damper", _modal_damping_text,
        help="Actual damping ratio of each body mode in the 7-DOF model (low-speed slopes).",
    ),
    DerivedSpec(
        "ride_height_at_speed", "ride height at road speed", RIDE_HEIGHT_SECTION,
        _ride_height_text,
        help="Static ride height less the aero sink at the road speed.",
    ),
    DerivedSpec(
        "aero_loads", "aero at road speed", "aero", _aero_text,
        help="Whole car: downforce (DF) with its front / rear axle split, and drag.",
    ),
    DerivedSpec(
        "aero_sink", "aero ride height sink", "aero", _aero_sink_text,
        help="One wheel's downforce / ride rate, at the road speed.",
    ),
    DerivedSpec(
        "traction_limit", "traction-limited accel (est.)", "drive & tire", _traction_text,
        help="With the drive torque split: the axle whose tires reach their peak "
             "mu first (after load transfer) limits it. No aero, wheel inertia ignored.",
    ),
    DerivedSpec(
        "cornering", "steady state (hand calc.)", "cornering", _cornering_text,
        help="Body roll and the load the outer wheel of each axle gains, from the "
             "linear hand calculation (no aero). The run should settle on these.",
    ),
    DerivedSpec(
        "road_timing", "time on the road features", "road", _road_timing_text,
        help="Front tires, then how much later the rear tires get there (wheelbase / speed).",
    ),
    DerivedSpec(
        "road_velocity", "peak road velocity", "road",
        lambda case: units.show(_road(case).peak_velocity(), "m/s", 2),
    ),
]


# ---------------------------------------------------------------------------
# 5. CHECKS THAT NEED MORE THAN ONE VALUE
# ---------------------------------------------------------------------------

# check_case name -> form key, where they differ
_FORM_KEYS = {"mode": "drive_mode"}


def check_case_fc(case):
    """Input problems by form key (ModelRegistry.check_case)."""

    return {_FORM_KEYS.get(name, name): message for name, message in check_case(case).items()}
