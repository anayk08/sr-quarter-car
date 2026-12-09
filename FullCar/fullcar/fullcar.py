"""
Full-car model: four quarter-car corners under one body that heaves, pitches
and rolls, moving forward, with an optional cornering (lateral) load.
"""

# ---------------------------------------------------------------------------
# FULL-CAR MODEL (7-DOF RIDE + LONGITUDINAL + STEADY LATERAL LOAD)
#
#   The half car (HalfCar/halfcar/halfcar.py) doubled: a left and a right
#   side joined by one body, so the body can also ROLL. Everything the half
#   car does (pitch, aero, launch, braking, wheel slip) is kept, per wheel.
#
#     Body   = chassis + driver: heaves (z), rolls (phi), pitches (theta)
#     Wheels = 1 FL, 2 FR, 3 RL, 4 RR (the textbook's numbering), each an
#              unsprung mass (zu_i) spinning at omega_i
#     The car moves forward: position x, speed v
#
#                 FL (1) +y <--- left              FR (2)
#                      o---------------------------o         front, x_i = +a
#                      |             ^ x           |
#                      |             |  CG         |
#                      |    roll phi +--> -y       |
#                      |    (+ = left side up)     |
#                      o---------------------------o         rear,  x_i = -b
#                 RL (3)                            RR (4)
#
#   Each corner is a quarter-car corner (CornerParams): spring, nonlinear
#   4-way damper, lift-off tire, its own road. The left wheels run on the
#   left road, the right wheels on the right road (one-sided bumps); the
#   rear tires are at x - wheelbase.
#
#   States (20):
#     y = [x, v, z, vz, phi, p, theta, q,
#          zu1, vu1, zu2, vu2, zu3, vu3, zu4, vu4,
#          omega1, omega2, omega3, omega4]
#
#   Sign conventions (vertical: same as the quarter and half car):
#     z positive up, all vertical states measured from the parked static
#       equilibrium (no aero), so gravity drops out of the equations
#     theta positive nose up, phi positive left side up (small angles), so
#       the body at corner i moves
#           zs_i = z + x_i * theta + y_i * phi
#       x_i = +a front / -b rear, y_i = + left / - right of the CG
#     suspension travel = zs_i - zu_i (+ = rebound)
#     lateral acceleration a_y positive = car accelerating to its LEFT
#       (a left-hand turn): the body rolls right side down, the right tires
#       gain load
#
#   Forces at corner i (+ = pulls the body down / pushes the wheel up):
#     F_i   = spring_i + damper_i + arb_i
#     arb   antiroll bar of an axle, roll stiffness K_arb (N*m/rad at the
#           wheels) as a force pair:  arb_L = K_arb / t^2 * (d_L - d_R),
#           arb_R = -arb_L,  d = zs - zu  (so a pure roll phi gives K_arb*phi)
#     DF_i  downforce on the body at corner i: front axle beta * DF / 2 per
#           wheel, rear (1 - beta) * DF / 2
#     G_i   geometric (roll-centre) lateral load transfer, straight into the
#           wheels through the links: per axle  m_axle * a_y * h_rc / t,
#           + on the inner wheel, - on the outer wheel
#
#   Equations of motion:
#     m * v'           = sum Fx_i - D                     m = whole car
#     ms  * z''        = - sum (F_i + DF_i)
#     Iyy * theta''    = - sum x_i (F_i + DF_i) + M_long
#     Ixx * phi''      = - sum y_i (F_i + DF_i) + M_lat
#     mu_i * zu_i''    =   F_i - tire_force_i + G_i
#     I_w * omega_i'   =   T_i - Fx_i * R_i
#
#     M_long = (ms * v' + D) * (h - R)              (as the half car)
#     M_lat  = a_y * (ms * h - ms_f * h_rc_f - ms_r * h_rc_r)
#              (the body's inertia force about the roll axis)
#
#   Longitudinal tire, drive, aero: the half car's, applied to every wheel
#   (slip kappa_i = (omega_i R - v) / max(|v|, 1 m/s),
#    Fx = mu Fz tanh(C_kappa kappa / mu), drive torque F_drive R / 4).
#
#   The body CG sits where every corner carries its own sprung mass:
#     a = L * ms_rear / ms,   on each axle y_left = t * ms_right / ms_axle
#   so the corner preloads balance the body's weight exactly and gravity
#   still cancels, as in the quarter and half car. (This is also how the
#   textbook places the CG: b1..b4 in its Table 12.1.)
#
#   A car that is the same left and right, on the same road both sides
#   with no lateral load, never rolls: it is exactly two half cars (the half
#   car's dynamic index is Iyy / (ms a b)). With Iyy = sum ms_i x_i^2 too,
#   every corner moves on its own: four quarter cars. (Four DIFFERENT
#   corners can never all move on their own: a rigid body has bounce, pitch
#   and roll but no warp.) Both are checked in verify_fullcar.py, as is the
#   textbook's linear model.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------

import bisect
import math
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import numpy as np
from scipy.integrate import solve_ivp

from quartercar.config import (
    GRAVITY, LBF_IN_TO_N_M, CornerParams, DamperSettings, DesignCase, DesignLimits, RoadParams,
    SimSettings,
)
from quartercar.damper import build_damper, wheel_to_shaft
from quartercar.model import QuarterCarModel, SimulationResult, tire_contact_force


# ---------------------------------------------------------------------------
# 2. PARAMETERS
# ---------------------------------------------------------------------------

CORNERS = ("front_left", "front_right", "rear_left", "rear_right")
SHORT = ("FL", "FR", "RL", "RR")

DRIVE_MODES = ("hold speed", "tractive force")
BUMP_SIDES = ("both sides", "left side", "right side")

SLIP_MIN_SPEED = 1.0        # m/s, slip denominator floor (a car at rest)
BRAKE_FADE_SPEED = 0.05     # m/s of wheel rim speed: braking torque fades out below this
STOP_SPEED = 0.2            # m/s, a braking run ends when the car is this slow

FLAT = "flat"               # RoadParams.profile for a road with nothing on it


@dataclass(frozen=True)
class LongitudinalParams:
    """
    Longitudinal inputs: CG height, drive, aero, tire. The half car's inputs,
    unchanged. Aero and tractive force are WHOLE-CAR values.
    """

    cg_height: float = 0.28              # m, CG of the sprung mass above ground

    # Drive
    mode: str = "hold speed"             # "hold speed" or "tractive force"
    tractive_force: float = 2500.0       # N, whole car, - = braking
    drive_split: float = 0.5             # front axle share of the drive torque (0 = RWD)
    brake_bias: float = 0.5              # front axle share of the brake torque
    drive_start: float = 0.0             # s
    initial_speed: Optional[float] = None    # m/s, None = the road speed
    run_time: float = 0.0                # s, 0 = until the rear tires are past the road + settle

    # Aero (whole car, fixed coefficients)
    lift_area: float = 3.0               # ClA, m^2 (downforce positive)
    drag_area: float = 1.3               # CdA, m^2
    air_density: float = 1.2             # kg/m^3
    aero_balance: float = 0.45           # front share of the downforce

    # Tire, longitudinal
    peak_mu: float = 1.5
    slip_stiffness: float = 20.0         # C_kappa
    wheel_inertia: float = 0.35          # kg*m^2 per wheel

    def downforce(self, speed):
        return 0.5 * self.air_density * self.lift_area * speed**2

    def drag(self, speed):
        return 0.5 * self.air_density * self.drag_area * speed * abs(speed)


@dataclass(frozen=True)
class LateralParams:
    """
    Cornering load: a lateral acceleration on the car, ramped in.

    This is a ride / load-transfer input, not a handling model (no yaw,
    steering or tire slip angles: that is the bicycle model's job). It gives
    body roll, roll gradient and the lateral load transfer front / rear.
    """

    acceleration: float = 0.0            # m/s^2, + = turning left (right tires gain load)
    start: float = 0.0                   # s, when the ramp starts
    ramp_time: float = 0.2               # s, from 0 to full value (0 = a step)

    def at(self, t):
        if t < self.start:
            return 0.0
        if self.ramp_time <= 0 or t >= self.start + self.ramp_time:
            return self.acceleration
        return self.acceleration * (t - self.start) / self.ramp_time

    def kinks(self):
        return (self.start, self.start + max(self.ramp_time, 0.0))


@dataclass(frozen=True)
class FullCarParams:
    """
    The whole car: four corners joined by the body.

    Each corner's sprung_mass is that corner's share of chassis + driver, so
    the body mass is their sum and the CG position follows from them. The
    corners' `downforce` fields must stay 0 (aero comes from the drive inputs).
    """

    front_left: CornerParams = field(default_factory=CornerParams)
    front_right: CornerParams = field(default_factory=CornerParams)
    rear_left: CornerParams = field(default_factory=CornerParams)
    rear_right: CornerParams = field(default_factory=CornerParams)

    wheelbase: float = 1.530             # m
    front_track: float = 1.220           # m
    rear_track: float = 1.190            # m

    # Body inertias about the CG (sprung mass only). None = the inertia of
    # the four corner masses as points (sum ms_i x_i^2, sum ms_i y_i^2): the
    # value at which front and rear (and left and right) move on their own.
    pitch_inertia: Optional[float] = None    # Iyy, kg*m^2
    roll_inertia: Optional[float] = None     # Ixx, kg*m^2

    # Antiroll bars, roll stiffness at the wheels (N*m/rad); 0 = no bar
    front_arb: float = 0.0
    rear_arb: float = 0.0

    # Roll-centre heights above ground (m)
    front_roll_centre: float = 0.0
    rear_roll_centre: float = 0.0

    # -------------------------------------------------------------------

    @property
    def corners(self):
        return (self.front_left, self.front_right, self.rear_left, self.rear_right)

    @property
    def sprung_mass(self):
        return sum(c.sprung_mass for c in self.corners)

    @property
    def mass(self):
        return sum(c.sprung_mass + c.unsprung_mass for c in self.corners)

    @property
    def front_sprung_mass(self):
        return self.front_left.sprung_mass + self.front_right.sprung_mass

    @property
    def rear_sprung_mass(self):
        return self.rear_left.sprung_mass + self.rear_right.sprung_mass

    @property
    def cg_to_front(self):
        # a: ms_front * a = ms_rear * b
        return self.wheelbase * self.rear_sprung_mass / self.sprung_mass

    @property
    def cg_to_rear(self):
        return self.wheelbase - self.cg_to_front

    @property
    def positions(self):
        """(x_i, y_i) of corners 1..4 from the CG, m (x + forward, y + left)."""

        a, b = self.cg_to_front, self.cg_to_rear
        tf, tr = self.front_track, self.rear_track

        yfl = tf * self.front_right.sprung_mass / self.front_sprung_mass
        yrl = tr * self.rear_right.sprung_mass / self.rear_sprung_mass

        return ((a, yfl), (a, yfl - tf), (-b, yrl), (-b, yrl - tr))

    @property
    def independent_pitch_inertia(self):
        return sum(c.sprung_mass * x**2 for c, (x, _) in zip(self.corners, self.positions))

    @property
    def independent_roll_inertia(self):
        return sum(c.sprung_mass * y**2 for c, (_, y) in zip(self.corners, self.positions))

    @property
    def Iyy(self):
        return self.independent_pitch_inertia if self.pitch_inertia is None else self.pitch_inertia

    @property
    def Ixx(self):
        return self.independent_roll_inertia if self.roll_inertia is None else self.roll_inertia

    @property
    def wheel_centre_height(self):
        return sum(c.tire_radius for c in self.corners) / 4

    def roll_stiffness(self):
        """
        Roll stiffness front, rear (N*m/rad at the body): springs + bar,
        in series with the tires. The linear estimate behind the roll
        gradient and the lateral load transfer distribution.
        """

        result = []

        for (left, right), track, bar in (
            ((self.front_left, self.front_right), self.front_track, self.front_arb),
            ((self.rear_left, self.rear_right), self.rear_track, self.rear_arb),
        ):
            k_wheel = 0.5 * (left.wheel_rate + right.wheel_rate)
            k_tire = 0.5 * (left.tire_spring_rate + right.tire_spring_rate)
            suspension = k_wheel * track**2 / 2 + bar
            tire = k_tire * track**2 / 2
            result.append(suspension * tire / (suspension + tire))

        return tuple(result)


def full_car_sim_settings():
    """The half car's solver settings: LSODA (stiff wheel-slip dynamics)."""

    return SimSettings(method="LSODA")


@dataclass(frozen=True)
class FullCarCase:
    """One complete full-car case: everything needed for one run."""

    car: FullCarParams = field(default_factory=FullCarParams)
    road: RoadParams = field(default_factory=RoadParams)
    road_right: Optional[RoadParams] = None     # own road for the right wheels (overrides bump_side)
    limits: DesignLimits = field(default_factory=DesignLimits)
    sim: SimSettings = field(default_factory=full_car_sim_settings)
    drive: LongitudinalParams = field(default_factory=LongitudinalParams)
    lateral: LateralParams = field(default_factory=LateralParams)
    bump_side: str = "both sides"               # which wheels `road` is under (BUMP_SIDES)

    def _flat(self):
        return RoadParams(profile=FLAT, speed=self.road.speed, start_time=self.road.start_time)

    @property
    def left_road(self):
        return self._flat() if self.bump_side == "right side" else self.road

    @property
    def right_road(self):
        if self.road_right is not None:
            return self.road_right
        return self._flat() if self.bump_side == "left side" else self.road

    @property
    def initial_speed(self):
        speed = self.drive.initial_speed
        return self.road.speed if speed is None else speed

    def corner_case(self, corner, road):
        return DesignCase(corner=corner, road=road, limits=self.limits, sim=self.sim)


# ---------------------------------------------------------------------------
# 3. THE TEAM BASELINE CAR
# ---------------------------------------------------------------------------

# Values not in any design review yet. Measure or design them, then put them here.
PLACEHOLDER_ROLL_INERTIA = 30.0      # kg*m^2, typical FSAE sprung-mass Ixx
PLACEHOLDER_ROLL_CENTRE = 0.063      # m, SR-17 sheet (half car baseline only)

IN = 0.0254                          # m per inch
LB = 0.45359237                      # kg per lb


def baseline_full_car_case():
    """
    SR-18 as presented in the SR-18 design reviews (fall 2026). Source of
    each value (deck, slide):

        mass        641.9 lb with driver, 52.3 % front static
                    (Brakes DDR s11 calculator; Inboard DDR s92)
        unsprung    12.10 kg front, 12.35 kg rear per corner (in-hub)
                    (Suspension PDR s29 / s81, "SR-18 estimate")
        wheelbase   60.25 in; tracks 48 in F, 47 in R (Inboard DDR s6)
        CG height   11.35 in (Brakes DDR s11, Inboard DDR s92: from the
                    SR-16 CG, to be measured; the anti-dive FBD uses 11.9 in)
        springs     458 lbf/in F, 515 lbf/in R, MR 0.90 F / 0.83 R
                    (Inboard DDR s45 "baseline", s92)
        tire        8 psi, tire spring rate 412 lbf/in (Inboard DDR s56),
                    16 in R20 (radius 203.2 mm), mu 1.40 (half car sheet)
        roll centre 1.079 in F, 1.842 in R (Inboard DDR s33)
        ARB         sized here, not from a deck: rear bar 600 Nm/deg, no
                    front bar gives the ARB DDR's 39 % nominal LLTD
                    (s91, s107) with the hand-calc method (rigid tires).
                    Replace with the ARB calculator's bar rates.
        ride height 1 in to the undertray at static + driver; the
                    undertray touching the ground is the limit
                    (Inboard DDR s6, s44)
        aero        ClA 4.01, CdA 1.38, CoNL 45.5 % F
                    (Aero CDR s21, SR18_Baseline_V3_wpullrod, CFD at 35 mph)
        drive       AWD, 30 / 70 torque split F / R (Inboard DDR s138,
                    Suspension PDR s30 test plan)
        brakes      75 % front bias (Brakes DDR s44 max load case; s137 of
                    the Inboard DDR uses 77 %, s108 of the Brakes DDR 71 %)

    Kept from the half car's baseline (not in the reviews): damping 4650
    N*s/m per axle (linear), Iyy 250 kg*m^2, tire slip stiffness, the run
    (75 m launch at 1200 N from a standstill). Not in any review yet: roll
    inertia (placeholder, flagged in the README).
    """

    mass = 641.9 * LB
    front_share = 0.523
    unsprung = {"front": 12.10, "rear": 12.35}
    wheelbase = 60.25 * IN

    sprung_front = mass * front_share - 2 * unsprung["front"]
    sprung_rear = mass * (1 - front_share) - 2 * unsprung["rear"]

    def corner(sprung, axle, spring_rate, motion_ratio):
        wheel_rate = spring_rate * LBF_IN_TO_N_M * motion_ratio**2
        damping = 4650.0 / 2
        ratio = damping / (2 * math.sqrt(wheel_rate * sprung))
        return CornerParams(
            sprung_mass=sprung,
            unsprung_mass=unsprung[axle],
            spring_rate=spring_rate * LBF_IN_TO_N_M,
            motion_ratio=motion_ratio,
            tire_spring_rate=412.0 * LBF_IN_TO_N_M,
            tire_radius=8.0 * IN,
            damper=DamperSettings(LSC_ratio=ratio, HSC_ratio=ratio, LSR_ratio=ratio, HSR_ratio=ratio),
            static_ride_height=1.0 * IN,
        )

    front = corner(sprung_front / 2, "front", 458.0, 0.90)
    rear = corner(sprung_rear / 2, "rear", 515.0, 0.83)

    car = FullCarParams(
        front_left=front, front_right=front, rear_left=rear, rear_right=rear,
        wheelbase=wheelbase,
        front_track=48.0 * IN,
        rear_track=47.0 * IN,
        pitch_inertia=250.0,
        roll_inertia=PLACEHOLDER_ROLL_INERTIA,
        front_arb=0.0,
        rear_arb=600.0 * 180 / math.pi,
        front_roll_centre=1.079 * IN,
        rear_roll_centre=1.842 * IN,
    )

    drive = LongitudinalParams(
        cg_height=11.35 * IN,
        mode="tractive force",
        tractive_force=1200.0,
        initial_speed=0.0,
        run_time=7.0,
        lift_area=4.01,
        drag_area=1.38,
        aero_balance=0.455,
        drive_split=0.30,
        brake_bias=0.75,
        peak_mu=1.40,
        slip_stiffness=1.40 * 10.0 * 1.90,
    )

    return FullCarCase(car=car, limits=DesignLimits(min_ride_height=0.0), drive=drive)


def half_car_baseline_full_car_case():
    """
    The HALF CAR's baseline car (the earlier SR-18 setup sheet), with both
    sides. Kept so the full car can be checked against the half car
    (verify_fullcar.py, check 2), which needs the same car in both. Not the
    current SR-18: that is baseline_full_car_case(). This is the half car's baseline
    (baseline_half_car_case) with both sides:

        sprung mass 241.6 kg, CG a = 0.730 m behind the front axle
        unsprung    18.0 kg per corner
        Iyy         250 kg*m^2
        wheel rate  205 / 250 lbf/in, motion ratio 0.740 / 0.790
        damping     4650 N*s/m per axle -> linear, 2325 N*s/m per corner
        CG height   0.303 m, ClA 4.86, CdA 1.71, aero balance 46 % front
        tire        mu 1.40, Pacejka B, C = 10, 1.9 -> slip stiffness mu B C
        run         75 m launch at 1200 N from a standstill
    plus the SR18 Damper Calculator's tracks: 48 in front, 47 in rear.

    Not on any sheet yet (placeholders, flagged in the README): roll inertia,
    roll-centre heights; no antiroll bars.
    """

    wheelbase = 1.530
    cg_to_front = 0.730
    sprung_mass = 241.6
    unsprung_mass = 18.0
    rear_share = cg_to_front / wheelbase

    def corner(sprung, wheel_rate, motion_ratio):
        wheel_rate *= LBF_IN_TO_N_M
        damping = 4650.0 / 2
        ratio = damping / (2 * math.sqrt(wheel_rate * sprung))
        return CornerParams(
            sprung_mass=sprung,
            unsprung_mass=unsprung_mass,
            spring_rate=wheel_rate / motion_ratio**2,
            motion_ratio=motion_ratio,
            tire_spring_rate=493.0 * LBF_IN_TO_N_M,
            tire_radius=0.203,
            damper=DamperSettings(LSC_ratio=ratio, HSC_ratio=ratio, LSR_ratio=ratio, HSR_ratio=ratio),
            static_ride_height=0.0825,
        )

    front = corner(sprung_mass * (1 - rear_share) / 2, 205.0, 0.740)
    rear = corner(sprung_mass * rear_share / 2, 250.0, 0.790)

    car = FullCarParams(
        front_left=front, front_right=front, rear_left=rear, rear_right=rear,
        wheelbase=wheelbase,
        front_track=48.0 * 0.0254,
        rear_track=47.0 * 0.0254,
        pitch_inertia=250.0,
        roll_inertia=PLACEHOLDER_ROLL_INERTIA,
        front_roll_centre=PLACEHOLDER_ROLL_CENTRE,
        rear_roll_centre=PLACEHOLDER_ROLL_CENTRE,
    )

    drive = LongitudinalParams(
        cg_height=0.303,
        mode="tractive force",
        tractive_force=1200.0,
        initial_speed=0.0,
        run_time=7.0,
        lift_area=4.86,
        drag_area=1.71,
        aero_balance=0.46,
        peak_mu=1.40,
        slip_stiffness=1.40 * 10.0 * 1.90,
    )

    return FullCarCase(car=car, limits=DesignLimits(min_ride_height=0.075), drive=drive)


def check_case(case):
    """Input problems, as {name: message}. Empty when the case can be run."""

    car, drive = case.car, case.drive
    problems = {}

    for name in ("wheelbase", "front_track", "rear_track"):
        if getattr(car, name) <= 0:
            problems[name] = f"{name.replace('_', ' ')} must be greater than 0"

    for name in ("pitch_inertia", "roll_inertia"):
        value = getattr(car, name)
        if value is not None and value <= 0:
            problems[name] = f"{name.replace('_', ' ')} must be greater than 0"

    for name in ("front_arb", "rear_arb"):
        if getattr(car, name) < 0:
            problems[name] = f"{name.replace('_', ' ')} cannot be negative"

    if any(c.downforce for c in car.corners):
        problems["downforce"] = "corner downforce must be 0: use the aero inputs (ClA, balance)"

    if case.bump_side not in BUMP_SIDES:
        problems["bump_side"] = f"bump side must be one of: {', '.join(BUMP_SIDES)}"

    if drive.mode not in DRIVE_MODES:
        problems["mode"] = f"drive mode must be one of: {', '.join(DRIVE_MODES)}"

    if drive.cg_height <= 0:
        problems["cg_height"] = "CG height must be greater than 0"

    if not 0 <= drive.aero_balance <= 1:
        problems["aero_balance"] = "aero balance must be between 0 and 1"

    if not 0 <= drive.drive_split <= 1:
        problems["drive_split"] = "drive torque split must be between 0 and 1"

    if not 0 <= drive.brake_bias <= 1:
        problems["brake_bias"] = "brake bias must be between 0 and 1"

    for name in ("peak_mu", "slip_stiffness", "wheel_inertia", "air_density"):
        if getattr(drive, name) <= 0:
            problems[name] = f"{name.replace('_', ' ')} must be greater than 0"

    speed = case.initial_speed

    if speed < 0:
        problems["initial_speed"] = "initial speed cannot be negative"
    elif speed == 0 and drive.run_time <= 0:
        problems["run_time"] = "starting from rest needs a run time above 0"
    elif drive.mode == "tractive force" and drive.tractive_force < 0 and speed <= STOP_SPEED:
        problems["initial_speed"] = "braking needs an initial speed above 0"

    return problems


# ---------------------------------------------------------------------------
# 4. ROAD AND TIRES
# ---------------------------------------------------------------------------

class FlatRoad:
    """A road with nothing on it (same interface as quartercar.road.Road)."""

    features = ()
    start = end = 0.0
    shortest_piece = math.inf

    def __init__(self, speed):
        self.speed = speed

    def height(self, x):
        return 0.0, 0.0

    def breakpoints(self):
        return []


def build_road(params, corner_model):
    """The road one tire sees (its radius matters for holes)."""

    if params.profile == FLAT:
        return FlatRoad(params.speed)

    return corner_model.road


def slip_ratio(wheel_speed, radius, speed):
    return (wheel_speed * radius - speed) / max(abs(speed), SLIP_MIN_SPEED)


def longitudinal_tire_force(vertical_load, slip, peak_mu, slip_stiffness):
    return peak_mu * vertical_load * math.tanh(slip_stiffness * slip / peak_mu)


def road_height(road, position, piece=None):
    """Road height and slope; inside `piece` only, continued straight beyond (no slope jumps in a step)."""

    if piece is None:
        return road.height(position)

    inside = min(max(position, piece[0]), piece[1])
    z, slope = road.height(inside)

    return z + slope * (position - inside), slope


def _piece(kinks, position, tolerance=1e-9):
    i = bisect.bisect_right(kinks, position + tolerance)

    start = kinks[i - 1] if i > 0 else -math.inf
    end = kinks[i] if i < len(kinks) else math.inf

    nudge = 1e-9 * (end - start) if math.isfinite(end - start) else 1e-9

    return (start, end), (start + nudge, end - nudge)


# ---------------------------------------------------------------------------
# 5. EQUATIONS OF MOTION
# ---------------------------------------------------------------------------

# State indices
X, V, Z, VZ, PHI, P, THETA, Q = range(8)
ZU = (8, 10, 12, 14)          # zu_i; vu_i = ZU[i] + 1
OMEGA = (16, 17, 18, 19)
STATES = 20


class Instant(NamedTuple):
    """Everything the model computes at one instant."""

    derivatives: np.ndarray
    corners: tuple                     # per corner: (zr, vr, spring, damping, contact, tire_force, arb)
    longitudinal_acceleration: float
    slip: tuple                        # per wheel
    longitudinal_force: tuple          # N, per wheel
    drag: float                        # N, whole car
    downforce: float                   # N, whole car
    tractive_force: float              # N, whole car
    lateral_acceleration: float        # m/s^2


class FullCarModel:
    """Equations of motion of the full car, built from a FullCarCase."""

    def __init__(self, case):

        problems = check_case(case)

        if problems:
            raise ValueError(next(iter(problems.values())))

        car, drive = case.car, case.drive

        # Each corner is a quarter-car corner (spring, damper, tire); left
        # wheels on the left road, right wheels on the right road
        road_params = (case.left_road, case.right_road, case.left_road, case.right_road)

        # (a flat road builds its corner on a stand-in road, then swaps it out)
        self.corners = [
            QuarterCarModel(case.corner_case(corner, RoadParams() if road.profile == FLAT else road))
            for corner, road in zip(car.corners, road_params)
        ]
        self.roads = [build_road(params, model) for params, model in zip(road_params, self.corners)]
        self.offsets = (0.0, 0.0, car.wheelbase, car.wheelbase)      # tire i is at x - offset
        self.kinks = [[t * road.speed for t in road.breakpoints()] for road in self.roads]

        # Body
        self.sprung_mass = car.sprung_mass
        self.mass = car.mass
        self.Iyy = car.Iyy
        self.Ixx = car.Ixx
        self.wheelbase = car.wheelbase
        self.x_pos = np.array([x for x, _ in car.positions])
        self.y_pos = np.array([y for _, y in car.positions])

        # Antiroll bars as wheel-pair rates (N/m)
        self.bar_rates = (car.front_arb / car.front_track**2, car.rear_arb / car.rear_track**2)

        # Lateral: roll moment arm and geometric transfer per axle
        self.lateral = case.lateral
        self.lateral_moment_per_g = (
            self.sprung_mass * drive.cg_height
            - car.front_sprung_mass * car.front_roll_centre
            - car.rear_sprung_mass * car.rear_roll_centre
        )                                                             # M_lat / a_y
        self.geometric_per_g = (
            car.front_sprung_mass * car.front_roll_centre / car.front_track,
            car.rear_sprung_mass * car.rear_roll_centre / car.rear_track,
        )                                                             # G per axle / a_y

        # Longitudinal
        self.pitch_arm = drive.cg_height - car.wheel_centre_height
        self.radii = [c.tire_radius for c in car.corners]
        self.drive = drive
        self.hold_speed = drive.mode == "hold speed"
        self.braking = not self.hold_speed and drive.tractive_force < 0
        self.initial_speed = case.initial_speed

        # Aero share of each corner (fraction of the whole-car downforce)
        beta = drive.aero_balance
        self.aero_share = np.array([beta / 2, beta / 2, (1 - beta) / 2, (1 - beta) / 2])

        # Run length
        features = [road for road in self.roads if not isinstance(road, FlatRoad)]
        road_end = max((road.end for road in features), default=0.0)
        self.road_start = min((road.start for road in features), default=0.0)
        self.road_end = road_end

        if drive.run_time > 0:
            self.end_time = drive.run_time
        else:
            speed = max(self.initial_speed, 1e-9)
            lateral_end = self.lateral.start + max(self.lateral.ramp_time, 0) if self.lateral.acceleration else 0.0
            self.end_time = max((road_end + car.wheelbase) / speed if features else 0.0,
                                lateral_end) + case.sim.settle_time

        self.shortest_piece = min(
            (road.shortest_piece * road.speed for road in features), default=math.inf
        )

    # -------------------------------------------------------------------

    def body_motion(self, y):
        """Body displacement and velocity at the four corners."""

        zs = y[Z] + np.multiply.outer(self.x_pos, y[THETA]) + np.multiply.outer(self.y_pos, y[PHI])
        vs = y[VZ] + np.multiply.outer(self.x_pos, y[Q]) + np.multiply.outer(self.y_pos, y[P])

        return zs, vs

    def tractive_force(self, t, drag):
        if self.hold_speed:
            return drag
        return self.drive.tractive_force if t >= self.drive.drive_start else 0.0

    def drive_torque(self, force, wheel_speed, radius, front):
        """
        One wheel's drive (or brake) torque: the axle's share of the whole-car
        force (drive split when driving, brake bias when braking), half each wheel.
        """
        share = self.drive.drive_split if force >= 0 else self.drive.brake_bias
        torque = force * radius * (share if front else 1 - share) / 2
        if torque < 0:
            torque *= math.tanh(max(wheel_speed * radius, 0.0) / BRAKE_FADE_SPEED)
        return torque

    def geometric_forces(self, ay):
        """G_i, the roll-centre load transfer pushed straight into the wheels (+ = up)."""

        gf, gr = self.geometric_per_g
        return np.array([gf, -gf, gr, -gr]) * ay

    def corner_forces(self, y, pieces=None):
        """
        Vertical forces at the four corners:
        (zr, vr, spring, damping, contact, tire_force, arb) for each.
        """

        zs, vs = self.body_motion(y)
        x, v = y[X], y[V]

        deflection = [zs[i] - y[ZU[i]] for i in range(4)]

        bar_f = self.bar_rates[0] * (deflection[0] - deflection[1])
        bar_r = self.bar_rates[1] * (deflection[2] - deflection[3])
        bars = (bar_f, -bar_f, bar_r, -bar_r)

        result = []

        for i, corner in enumerate(self.corners):

            piece = pieces[i] if pieces else None
            zr, slope = road_height(self.roads[i], x - self.offsets[i], piece)
            vr = slope * v

            zu, vu = y[ZU[i]], y[ZU[i] + 1]

            spring = corner.wheel_rate * deflection[i]
            damping = corner.damper.force(vs[i] - vu)

            contact = tire_contact_force(
                corner.static_tire_deflection - (zu - zr),
                vr - vu,
                corner.tire_spring_rate,
                corner.tire_damping,
            )

            result.append((zr, vr, spring, damping, contact, corner.static_tire_load - contact, bars[i]))

        return result

    def instant(self, t, y, pieces=None):
        """Every force and the state derivatives at one instant."""

        drive = self.drive
        v = y[V]

        corners = self.corner_forces(y, pieces)

        # Aero (whole car)
        downforce = drive.downforce(v)
        drag = drive.drag(v)
        corner_downforce = self.aero_share * downforce

        # Tires and wheels
        force = self.tractive_force(t, drag)

        slips, fxs, wheel_acc = [], [], []

        for i in range(4):
            omega, radius = y[OMEGA[i]], self.radii[i]
            slip = slip_ratio(omega, radius, v)
            fx = longitudinal_tire_force(corners[i][4], slip, drive.peak_mu, drive.slip_stiffness)
            torque = self.drive_torque(force, omega, radius, front=i < 2)
            slips.append(slip)
            fxs.append(fx)
            wheel_acc.append((torque - fx * radius) / drive.wheel_inertia)

        # Longitudinal
        acceleration = (sum(fxs) - drag) / self.mass
        pitch_moment = (self.sprung_mass * acceleration + drag) * self.pitch_arm

        # Lateral
        ay = self.lateral.at(t)
        roll_moment = ay * self.lateral_moment_per_g
        geometric = self.geometric_forces(ay)

        # Body
        body_force = np.array([c[2] + c[3] + c[6] for c in corners])       # F_i
        load = body_force + corner_downforce

        heave_acc = -load.sum() / self.sprung_mass
        pitch_acc = (-(self.x_pos * load).sum() + pitch_moment) / self.Iyy
        roll_acc = (-(self.y_pos * load).sum() + roll_moment) / self.Ixx

        dy = np.empty(STATES)
        dy[X], dy[V] = v, acceleration
        dy[Z], dy[VZ] = y[VZ], heave_acc
        dy[PHI], dy[P] = y[P], roll_acc
        dy[THETA], dy[Q] = y[Q], pitch_acc

        for i, corner in enumerate(self.corners):
            dy[ZU[i]] = y[ZU[i] + 1]
            dy[ZU[i] + 1] = (body_force[i] - corners[i][5] + geometric[i]) / corner.unsprung_mass
            dy[OMEGA[i]] = wheel_acc[i]

        return Instant(dy, tuple(corners), acceleration, tuple(slips), tuple(fxs),
                       drag, downforce, force, ay)

    def derivatives(self, t, y, pieces=None):
        return self.instant(t, y, pieces).derivatives

    # -------------------------------------------------------------------
    # Initial conditions
    # -------------------------------------------------------------------

    def initial_state(self, car):
        """
        x = 0, v = initial speed, body and wheels settled under the aero load
        (and the lateral load, if it is on at t = 0): K q = F, linear. Wheels
        roll at v / R; in hold-speed mode each starts at the slip that carries
        its share of the drag, so the run starts fully settled.
        """

        drive = self.drive
        speed = self.initial_speed

        downforce = drive.downforce(speed)
        drag = drive.drag(speed)
        corner_downforce = self.aero_share * downforce

        ay = self.lateral.at(0.0)
        moment = drag * self.pitch_arm if self.hold_speed else 0.0

        # Generalised forces on q = [z, phi, theta, zu1..zu4]
        load = np.zeros(7)
        load[0] = -corner_downforce.sum()
        load[1] = -(self.y_pos * corner_downforce).sum() + ay * self.lateral_moment_per_g
        load[2] = -(self.x_pos * corner_downforce).sum() + moment
        load[3:] = self.geometric_forces(ay)

        _, K, _ = full_car_matrices(car)
        q = np.linalg.solve(K, load)

        y = np.zeros(STATES)
        y[V] = speed
        y[Z], y[PHI], y[THETA] = q[:3]
        for i in range(4):
            y[ZU[i]] = q[3 + i]
            y[OMEGA[i]] = speed / self.radii[i]

        if self.hold_speed and drag != 0:
            corners = self.corner_forces(y)
            for i in range(4):
                grip = drive.peak_mu * corners[i][4]
                ratio = min(max((drag / 4) / grip, -0.999), 0.999) if grip > 0 else 0.0
                slip = drive.peak_mu / drive.slip_stiffness * math.atanh(ratio)
                y[OMEGA[i]] = (speed + slip * max(abs(speed), SLIP_MIN_SPEED)) / self.radii[i]

        return y

    def reference_tire_loads(self):
        """
        Settled straight-line tire loads at the initial speed (N): parked load
        + downforce share -/+ the hold-speed drag transfer. Cornering load
        transfer shows as a change from these.
        """

        drive = self.drive
        speed = self.initial_speed

        transfer = drive.drag(speed) * self.pitch_arm / self.wheelbase / 2 if self.hold_speed else 0.0
        sign = np.array([-1, -1, 1, 1])

        return np.array([c.static_tire_load for c in self.corners]) \
            + self.aero_share * drive.downforce(speed) + sign * transfer


# ---------------------------------------------------------------------------
# 6. SIMULATION RESULT
# ---------------------------------------------------------------------------

@dataclass
class FullCarResult:
    """
    Time histories of one full-car run.

    corners = four ordinary SimulationResults (FL, FR, RL, RR), so the
    quarter car's compute_metrics and check_constraints work on each one
    unchanged. Their sprung values are the body AT THAT CORNER (heave +
    pitch + roll); their static_tire_load is the settled straight-line load.
    """

    time: np.ndarray
    corners: tuple

    heave: np.ndarray                    # m, body CG
    roll: np.ndarray                     # rad, + = left side up
    pitch: np.ndarray                    # rad, + = nose up
    heave_acceleration: np.ndarray
    roll_acceleration: np.ndarray
    pitch_acceleration: np.ndarray

    position: np.ndarray                 # m, front tires
    speed: np.ndarray
    longitudinal_acceleration: np.ndarray
    lateral_acceleration: np.ndarray

    wheel_speed: np.ndarray              # (4, n) rad/s
    slip: np.ndarray                     # (4, n)
    longitudinal_force: np.ndarray       # (4, n) N

    drag: np.ndarray                     # N, whole car
    downforce: np.ndarray                # N, whole car
    tractive_force: np.ndarray           # N, whole car

    stopped: bool = False

    def corner(self, name):
        key = name if name in SHORT else SHORT[CORNERS.index(name)]
        return self.corners[SHORT.index(key)]


# ---------------------------------------------------------------------------
# 7. SIMULATION
# ---------------------------------------------------------------------------

def _crossing(offset, position):
    """Terminal event: the tire at x - offset reaches position, moving forward."""

    def event(t, y):
        return y[X] - offset - position

    event.terminal = True
    event.direction = 1

    return event


def _stopped(t, y):
    return y[V] - STOP_SPEED


_stopped.terminal = True
_stopped.direction = -1


def simulate_full_car(case):
    """
    Run one full-car simulation with scipy solve_ivp (the half car's scheme):
    the run is split wherever any tire reaches a corner of its road, at the
    drive start and at the lateral ramp, and the step is limited while any
    tire is on a road feature. Each tire reads only its current smooth piece
    of road inside a segment, so the solver never steps over a feature.
    """

    model = FullCarModel(case)
    sim = case.sim
    end_time = model.end_time

    sample_count = int(round(end_time * sim.sample_rate)) + 1
    TIME = np.linspace(0.0, end_time, sample_count)

    state = model.initial_state(case.car)
    states = np.zeros((STATES, sample_count))
    states[:, 0] = state

    edges = sorted({time for time in (case.drive.drive_start, *case.lateral.kinks())
                    if 0 < time < end_time} | {end_time})

    t = 0.0
    stopped = False

    while t < end_time and not stopped:

        x, v = state[X], state[V]

        pieces, events, on_feature = [], [], False

        for i in range(4):
            position = x - model.offsets[i]
            piece, read = _piece(model.kinks[i], position)
            pieces.append(read)
            if math.isfinite(piece[1]):
                events.append(_crossing(model.offsets[i], piece[1]))
            road = model.roads[i]
            on_feature = on_feature or road.start <= position < road.end

        if model.braking:
            events.append(_stopped)

        max_step = sim.max_step
        if on_feature:
            max_step = min(max_step, model.shortest_piece / max(abs(v), 1e-9) / sim.steps_per_feature)

        segment_end = next(edge for edge in edges if edge > t)

        def equations(time, y, pieces=tuple(pieces)):
            return model.derivatives(time, y, pieces)

        solution = solve_ivp(
            equations, [t, segment_end], state,
            method=sim.method, rtol=sim.rtol, atol=sim.atol, max_step=max_step,
            dense_output=True, events=events or None,
        )

        if not solution.success:
            raise RuntimeError(f"solver failed at t = {t:.4f} s: {solution.message}")

        t_end = solution.t[-1]

        inside = (TIME >= t) & (TIME <= t_end)
        states[:, inside] = solution.sol(TIME[inside])
        state = solution.y[:, -1]

        if model.braking and solution.status == 1 and len(solution.t_events[-1]):
            stopped = True

        # An event exactly at the segment start would stall: step past it
        t = t_end if t_end > t else min(t + 1e-9, end_time)

    if stopped:
        reached = np.count_nonzero(TIME <= t)
        TIME, states = TIME[:reached], states[:, :reached]

    result = build_full_car_result(case, model, TIME, states)
    result.stopped = stopped

    return result


def build_full_car_result(case, model, TIME, states):
    """Recompute every force at the output times and pack the time histories."""

    n = len(TIME)

    corner_values = np.zeros((4, 4, n))      # corner, (zr, damping, contact, _), sample
    body_acc = np.zeros((3, n))              # heave, roll, pitch
    longitudinal = np.zeros((5, n))          # acc, drag, downforce, force, ay
    slip = np.zeros((4, n))
    fx = np.zeros((4, n))

    for k in range(n):
        instant = model.instant(TIME[k], states[:, k])
        for i, c in enumerate(instant.corners):
            corner_values[i, :, k] = (c[0], c[3], c[4], 0.0)
        d = instant.derivatives
        body_acc[:, k] = (d[VZ], d[P], d[Q])
        longitudinal[:, k] = (instant.longitudinal_acceleration, instant.drag, instant.downforce,
                              instant.tractive_force, instant.lateral_acceleration)
        slip[:, k] = instant.slip
        fx[:, k] = instant.longitudinal_force

    zs, vs = model.body_motion(states)
    reference = model.reference_tire_loads()

    corners = []

    for i, (params, corner_model) in enumerate(zip(case.car.corners, model.corners)):

        zu, vu = states[ZU[i]], states[ZU[i] + 1]
        damper_velocity, damper_force = wheel_to_shaft(
            corner_model.motion_ratio, vs[i] - vu, corner_values[i, 1])

        corners.append(SimulationResult(
            time=TIME,
            road_displacement=corner_values[i, 0],
            sprung_displacement=zs[i],
            unsprung_displacement=zu,
            sprung_acceleration=body_acc[0] + model.x_pos[i] * body_acc[2] + model.y_pos[i] * body_acc[1],
            suspension_travel=zs[i] - zu,
            contact_force=corner_values[i, 2],
            ride_height=params.ride_height_at_speed + zs[i],
            damper_velocity=damper_velocity,
            damper_force=damper_force,
            static_tire_load=float(reference[i]),
        ))

    return FullCarResult(
        time=TIME,
        corners=tuple(corners),
        heave=states[Z], roll=states[PHI], pitch=states[THETA],
        heave_acceleration=body_acc[0], roll_acceleration=body_acc[1], pitch_acceleration=body_acc[2],
        position=states[X], speed=states[V],
        longitudinal_acceleration=longitudinal[0],
        lateral_acceleration=longitudinal[4],
        wheel_speed=states[list(OMEGA)],
        slip=slip, longitudinal_force=fx,
        drag=longitudinal[1], downforce=longitudinal[2], tractive_force=longitudinal[3],
    )


# ---------------------------------------------------------------------------
# 8. LINEAR MODEL: MATRICES AND MODES
# ---------------------------------------------------------------------------

def full_car_matrices(car):
    """
    Mass, stiffness and damping matrices of the linearised 7-DOF ride model,
    q = [z, phi, theta, zu1, zu2, zu3, zu4] (the textbook's order; here theta
    is + nose up).

    Built corner by corner: the suspension of corner i stretches by
    a_i . q with a_i = d(zs_i - zu_i)/dq, so it adds k_i a_i a_i^T;
    the tire adds kt_i at zu_i; an antiroll bar adds K_arb / t^2 (a_L - a_R)(a_L - a_R)^T.
    Dampers use the average low-speed slope (as the quarter car's linear_modes).
    """

    corners = car.corners

    M = np.diag([car.sprung_mass, car.Ixx, car.Iyy] + [c.unsprung_mass for c in corners])
    K = np.zeros((7, 7))
    C = np.zeros((7, 7))

    arms = []

    for i, ((x, y), corner) in enumerate(zip(car.positions, corners)):

        a = np.zeros(7)
        a[0], a[1], a[2], a[3 + i] = 1.0, y, x, -1.0
        arms.append(a)

        K += corner.wheel_rate * np.outer(a, a)
        C += build_damper(corner).low_speed_average * np.outer(a, a)

        K[3 + i, 3 + i] += corner.tire_spring_rate
        C[3 + i, 3 + i] += corner.tire_damping

    for (left, right), bar, track in ((arms[:2], car.front_arb, car.front_track),
                                      (arms[2:], car.rear_arb, car.rear_track)):
        d = left - right
        K += bar / track**2 * np.outer(d, d)

    return M, K, C


def full_car_modes(car):
    """
    Natural frequencies, damping ratios and names of the 7 linear modes,
    lowest frequency first.

    Body modes are named bounce / roll / pitch by which motion is largest at
    the corners; wheel modes front / rear "hop" (both wheels together) or
    "tramp" (opposite: axle roll). Damping ratio None = overdamped.
    """

    M, K, C = full_car_matrices(car)

    omega_squared, shapes = np.linalg.eig(np.linalg.solve(M, K))
    order = np.argsort(omega_squared.real)
    omegas = np.sqrt(omega_squared.real[order])
    shapes = shapes.real[:, order]

    A = np.block([[np.zeros((7, 7)), np.eye(7)], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]])
    roots, vectors = np.linalg.eig(A)

    damping = [None] * 7

    for root, vector in zip(roots, vectors.T):
        if root.imag <= 1e-9:
            continue
        u = vector[:7]
        overlap = [
            abs(shapes[:, j] @ M @ u)
            / np.sqrt(abs(shapes[:, j] @ M @ shapes[:, j]) * abs(np.conj(u) @ M @ u))
            for j in range(7)
        ]
        damping[int(np.argmax(overlap))] = -root.real / abs(root)

    half_track = 0.25 * (car.front_track + car.rear_track)
    half_base = car.wheelbase / 2

    modes = []

    for j in range(7):

        z, phi, theta, *wheels = shapes[:, j]

        body = {"bounce": abs(z), "roll": abs(phi) * half_track, "pitch": abs(theta) * half_base}

        if max(body.values()) >= max(abs(w) for w in wheels):
            name = max(body, key=body.get)
        else:
            front = abs(wheels[0]) + abs(wheels[1]) >= abs(wheels[2]) + abs(wheels[3])
            pair = wheels[:2] if front else wheels[2:]
            kind = "hop" if pair[0] * pair[1] > 0 else "tramp"
            name = f"{'front' if front else 'rear'} {kind}"

        modes.append(dict(name=name, frequency=omegas[j] / (2 * np.pi), damping_ratio=damping[j],
                          shape=shapes[:, j]))

    return modes


def steady_state_cornering(car, drive, ay):
    """
    Hand calculation of steady cornering at a_y (linear, no aero): body roll
    and each axle's lateral load transfer.

    Per axle: suspension roll stiffness Ks = k_wheel t^2 / 2 + K_arb (body
    relative to the axle), tire roll stiffness Kt = k_tire t^2 / 2, axle roll
    psi, geometric load G = m_axle a_y h_rc / t pushed straight into the wheels:

        body    M_lat = sum Ks (phi - psi)
        axle    Kt psi = Ks (phi - psi) + G t
        =>      psi = (Ks phi + G t) / (Ks + Kt)
                phi = (M_lat + sum Ks G t / (Ks + Kt)) / sum Ks Kt / (Ks + Kt)

    Load transfer of an axle (N, gained by the outer wheel) = |Kt psi / t|,
    of which elastic = Ks (phi - psi) / t and geometric = G.

    Returns dict(roll, front, rear, lltd, front_elastic, rear_elastic);
    roll in rad (+ = left side up, i.e. the body leans out of a left turn).
    """

    moment = ay * (car.sprung_mass * drive.cg_height
                   - car.front_sprung_mass * car.front_roll_centre
                   - car.rear_sprung_mass * car.rear_roll_centre)

    axles = []

    for (left, right), track, bar, mass, rc in (
        ((car.front_left, car.front_right), car.front_track, car.front_arb, car.front_sprung_mass,
         car.front_roll_centre),
        ((car.rear_left, car.rear_right), car.rear_track, car.rear_arb, car.rear_sprung_mass,
         car.rear_roll_centre),
    ):
        ks = 0.5 * (left.wheel_rate + right.wheel_rate) * track**2 / 2 + bar
        kt = 0.5 * (left.tire_spring_rate + right.tire_spring_rate) * track**2 / 2
        g = mass * ay * rc / track
        axles.append((ks, kt, g, track))

    roll = (moment + sum(ks * g * t / (ks + kt) for ks, kt, g, t in axles)) \
        / sum(ks * kt / (ks + kt) for ks, kt, g, t in axles)

    transfer, elastic = [], []
    outer = 1.0 if ay >= 0 else -1.0          # + a_y: the right wheels are outer

    for ks, kt, g, t in axles:
        psi = (ks * roll + g * t) / (ks + kt)
        transfer.append(outer * kt * psi / t)
        elastic.append(outer * ks * (roll - psi) / t)

    return dict(roll=roll, front=transfer[0], rear=transfer[1],
                lltd=transfer[0] / (transfer[0] + transfer[1]),
                front_elastic=elastic[0], rear_elastic=elastic[1])
