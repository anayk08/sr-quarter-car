"""
Key performance numbers, constraint checks and evaluation of one full-car run.
"""

# ---------------------------------------------------------------------------
# FULL-CAR METRICS
#
#   Each corner is judged exactly like a quarter car: compute_metrics and
#   check_constraints run on all four corners unchanged (their sprung values
#   are the body AT THAT CORNER: heave, pitch and roll).
#
#   FullCarMetrics has properties with the same names as the quarter-car
#   Metrics fields, giving the WORST of the four corners, and front_... /
#   rear_... versions giving the worse wheel of that axle. So anything
#   written for a quarter-car or half-car Metrics (rank tables, the sweep
#   trade chart) works on it.
#
#   Body:
#     max_roll, max_pitch                      peak |angle|          (rad)
#     max_roll_acceleration, ..._pitch_...     peak |angular accel|  (rad/s^2)
#     max_heave_acceleration                   peak |CG accel|       (m/s^2)
#     rms_heave_acceleration                   RMS CG accel          (m/s^2)
#
#   Cornering (at the end of the run, nan without a lateral load):
#     final_roll                               body roll (rad, + = left side up)
#     roll_gradient                            |roll| per g          (rad/g)
#     front_load_transfer, rear_...            load the outer wheel gains (N)
#     lltd                                     front share of the total transfer
#
#   Longitudinal: the half car's numbers (0-75 m, accel, braking, slip, aero).
#
#   evaluate_full_car(case)
#       simulate_full_car -> metrics -> constraint checks (all four corners)
#       Module-level, so the sweep can send it to worker processes.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from quartercar.config import GRAVITY
from quartercar.constraints import ConstraintCheck, check_constraints, is_feasible, total_violation
from quartercar.metrics import Metrics, RankMetric, compute_metrics

from . import units
from .fullcar import SHORT, simulate_full_car


# ---------------------------------------------------------------------------
# 2. FULL-CAR METRICS
# ---------------------------------------------------------------------------

AXLE_WHEELS = {"front": ("fl", "fr"), "rear": ("rl", "rr")}

# Quarter-car Metrics fields, and whether the worst value is the smallest
_WORST_MIN = {"min_ride_height", "min_contact_force"}
_FIELDS = (
    "max_compression", "max_rebound", "min_ride_height",
    "max_body_acceleration", "rms_body_acceleration",
    "min_contact_force", "max_tire_load_loss", "rms_tire_load_variation", "air_time",
)


@dataclass(frozen=True)
class FullCarMetrics:
    """All values in SI units. fl, fr, rl, rr are ordinary quarter-car Metrics."""

    fl: Metrics
    fr: Metrics
    rl: Metrics
    rr: Metrics

    max_roll: float = 0.0                    # rad
    max_pitch: float = 0.0                   # rad
    max_roll_acceleration: float = 0.0       # rad/s^2
    max_pitch_acceleration: float = 0.0      # rad/s^2
    max_heave_acceleration: float = 0.0      # m/s^2, at the CG
    rms_heave_acceleration: float = 0.0      # m/s^2

    # Cornering, end of the run
    peak_lateral_acceleration: float = 0.0   # m/s^2, |a_y|
    final_roll: float = 0.0                  # rad, + = left side up
    roll_gradient: float = math.nan          # rad per g
    front_load_transfer: float = math.nan    # N gained by the outer front wheel
    rear_load_transfer: float = math.nan
    lltd: float = math.nan                   # front share

    # Longitudinal
    max_longitudinal_acceleration: float = 0.0
    mean_longitudinal_acceleration: float = 0.0
    max_deceleration: float = 0.0
    final_speed: float = 0.0
    time_to_75m: float = math.inf
    max_front_slip: float = 0.0
    max_rear_slip: float = 0.0
    peak_drag: float = 0.0
    peak_downforce: float = 0.0

    @property
    def corners(self):
        """Short name -> Metrics, in the order FL, FR, RL, RR."""

        return dict(zip(SHORT, (self.fl, self.fr, self.rl, self.rr)))

    def worst(self, name, wheels=("fl", "fr", "rl", "rr")):
        """Worst value of one Metrics field over the given wheels."""

        pick = min if name in _WORST_MIN else max

        return pick(getattr(getattr(self, wheel), name) for wheel in wheels)

    def axle(self, axle, name):
        return self.worst(name, AXLE_WHEELS[axle])

    def __getattr__(self, name):
        if name.startswith("_") or name in ("fl", "fr", "rl", "rr"):
            raise AttributeError(name)

        # max_compression, ... (worst corner); front_max_compression, ... (worse front wheel)
        for prefix in ("front_", "rear_"):
            if name.startswith(prefix) and name[len(prefix):] in _FIELDS:
                return self.axle(prefix[:-1], name[len(prefix):])

        if name in _FIELDS:
            return self.worst(name)

        raise AttributeError(name)

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)

    @property
    def max_slip(self):
        return max(self.max_front_slip, self.max_rear_slip)


ACCELERATION_DISTANCE = 75.0     # m, FSAE acceleration event


def time_to_distance(time, position, distance):
    """First time (s) the position reaches `distance` (linear between samples), inf if never."""

    reached = np.nonzero(position >= distance)[0]

    if not len(reached):
        return math.inf

    i = reached[0]

    if i == 0:
        return float(time[0])

    fraction = (distance - position[i - 1]) / (position[i] - position[i - 1])

    return float(time[i - 1] + fraction * (time[i] - time[i - 1]))


def _longitudinal_metrics(result):

    acceleration = result.longitudinal_acceleration
    duration = result.time[-1] - result.time[0]
    slip = np.abs(result.slip)

    return dict(
        max_longitudinal_acceleration=float(max(0.0, acceleration.max())),
        mean_longitudinal_acceleration=float(
            (result.speed[-1] - result.speed[0]) / duration if duration > 0 else 0.0
        ),
        max_deceleration=float(max(0.0, -acceleration.min())),
        final_speed=float(result.speed[-1]),
        time_to_75m=time_to_distance(result.time, result.position, ACCELERATION_DISTANCE),
        max_front_slip=float(slip[:2].max()),
        max_rear_slip=float(slip[2:].max()),
        peak_drag=float(result.drag.max()),
        peak_downforce=float(result.downforce.max()),
    )


def _cornering_metrics(result):
    """
    Lateral load transfer at the end of the run: half the right - left
    difference of the tire load changes on each axle (+ a_y: the right
    wheels are the outer ones).
    """

    ay = float(result.lateral_acceleration[-1])
    peak = float(np.abs(result.lateral_acceleration).max())
    roll = float(result.roll[-1])

    if abs(ay) < 1e-9:
        return dict(peak_lateral_acceleration=peak, final_roll=roll)

    change = np.array([c.contact_force[-1] - c.static_tire_load for c in result.corners])
    sign = 1.0 if ay >= 0 else -1.0

    front = sign * 0.5 * (change[1] - change[0])
    rear = sign * 0.5 * (change[3] - change[2])

    return dict(
        peak_lateral_acceleration=peak,
        final_roll=roll,
        roll_gradient=abs(roll / ay) * GRAVITY,
        front_load_transfer=float(front),
        rear_load_transfer=float(rear),
        lltd=float(front / (front + rear)) if front + rear else math.nan,
    )


def compute_full_car_metrics(result):
    """FullCarMetrics of one FullCarResult."""

    fl, fr, rl, rr = (compute_metrics(corner) for corner in result.corners)

    return FullCarMetrics(
        fl=fl, fr=fr, rl=rl, rr=rr,

        max_roll=float(np.abs(result.roll).max()),
        max_pitch=float(np.abs(result.pitch).max()),
        max_roll_acceleration=float(np.abs(result.roll_acceleration).max()),
        max_pitch_acceleration=float(np.abs(result.pitch_acceleration).max()),
        max_heave_acceleration=float(np.abs(result.heave_acceleration).max()),
        rms_heave_acceleration=float(np.sqrt(np.mean(result.heave_acceleration**2))),

        **_cornering_metrics(result),
        **_longitudinal_metrics(result),
    )


# ---------------------------------------------------------------------------
# 3. CONSTRAINT CHECKS (ALL FOUR CORNERS)
# ---------------------------------------------------------------------------

def check_full_car(metrics, limits):
    """List of ConstraintCheck for one run: FL checks, then FR, RL, RR."""

    return [
        ConstraintCheck(f"{name}_{check.key}", f"{name} {check.label}", check.passed, check.violation)
        for name, corner in metrics.corners.items()
        for check in check_constraints(corner, limits)
    ]


# ---------------------------------------------------------------------------
# 4. METRICS A FULL-CAR SWEEP CAN BE RANKED BY
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FullCarRankMetric(RankMetric):
    """
    RankMetric whose value can be missing: inf (75 m not reached) or nan (no
    cornering load). format() then gives `missing`; a missing value ranks last.
    """

    missing: str = "-"

    def __getattribute__(self, name):
        """unit, scale and decimals follow the unit system (units.py)."""

        if name in ("unit", "scale", "decimals"):
            raw = object.__getattribute__(self, name)
            metric_unit = object.__getattribute__(self, "unit")

            if name == "unit":
                return units.label(metric_unit)
            if name == "scale":
                return raw * units.factor(metric_unit)
            return units.decimals(metric_unit, raw)

        return object.__getattribute__(self, name)

    def format(self, metrics):

        if not math.isfinite(self.display(metrics)):
            return self.missing

        return super().format(metrics)

    def sort_key(self, metrics):

        value = getattr(metrics, self.key)

        if math.isnan(value):
            return math.inf

        return super().sort_key(metrics)


def _rank(*args, **kwargs):
    return FullCarRankMetric(*args, **kwargs)


FULL_CAR_RANK_METRICS = {
    metric.key: metric
    for metric in [
        _rank("max_tire_load_loss", "tire load lost (worst wheel)", "load lost", "%", 100, 0),
        _rank("front_max_tire_load_loss", "tire load lost (front)", "load F", "%", 100, 0),
        _rank("rear_max_tire_load_loss", "tire load lost (rear)", "load R", "%", 100, 0),
        _rank("rms_tire_load_variation", "RMS tire load change (worst wheel)", "RMS load", "%", 100),
        _rank("max_body_acceleration", "peak body accel (worst corner)", "accel", "g", 1 / GRAVITY, 2),
        _rank("rms_body_acceleration", "RMS body accel (worst corner)", "RMS accel",
              "g", 1 / GRAVITY, 3),
        _rank("max_heave_acceleration", "peak heave accel (CG)", "heave", "g", 1 / GRAVITY, 2),
        _rank("max_pitch", "peak pitch", "pitch", "deg", 180 / math.pi, 2),
        _rank("max_roll", "peak roll", "roll", "deg", 180 / math.pi, 2),
        _rank("max_compression", "compression travel (worst wheel)", "comp", "mm", 1000),
        _rank("max_rebound", "rebound travel (worst wheel)", "reb", "mm", 1000),
        _rank("min_ride_height", "min ride height (worst corner)", "min RH", "mm", 1000,
              lower_is_better=False),
        _rank("min_contact_force", "min tire load (worst wheel)", "min load", "N", 1, 0,
              lower_is_better=False),
        _rank("air_time", "tire air time (worst wheel)", "air", "ms", 1000),

        # Cornering
        _rank("roll_gradient", "roll gradient", "roll/g", "deg/g", 180 / math.pi, 2),
        _rank("lltd", "lateral load transfer front (LLTD)", "LLTD", "%", 100, 1),
        _rank("front_load_transfer", "lateral load transfer (front)", "LT F", "N", 1, 0),
        _rank("rear_load_transfer", "lateral load transfer (rear)", "LT R", "N", 1, 0),

        # Longitudinal
        _rank("time_to_75m", "time to 75 m", "0-75 m", "s", 1, 3, missing="not reached"),
        _rank("max_longitudinal_acceleration", "peak longitudinal accel", "long acc",
              "g", 1 / GRAVITY, 2, lower_is_better=False),
        _rank("max_deceleration", "peak braking decel", "decel", "g", 1 / GRAVITY, 2,
              lower_is_better=False),
        _rank("final_speed", "final speed", "v end", "km/h", 3.6, 1, lower_is_better=False),
        _rank("max_slip", "peak slip (worst axle)", "slip", "%", 100, 1),
        _rank("peak_downforce", "peak downforce", "downforce", "N", 1, 0, lower_is_better=False),
    ]
}

DEFAULT_FULL_CAR_RANK_METRIC = "max_tire_load_loss"


# ---------------------------------------------------------------------------
# 5. EVALUATE ONE FULL-CAR DESIGN
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FullCarEvaluation:
    """Same shape as the quarter and half car's Evaluation, so the GUI and the sweep treat all alike."""

    case: object
    metrics: FullCarMetrics
    checks: list
    feasible: bool
    violation: float
    result: Optional[object] = None     # time histories (dropped in sweeps)

    # Short names used by run_fullcar.py, verify_fullcar.py and the plots

    @property
    def passed(self):
        return self.feasible

    @property
    def failed(self):
        """Labels of the failed limits, e.g. ['FR compression travel']."""

        return [check.label for check in self.checks if not check.passed]

    @property
    def corner_metrics(self):
        return self.metrics.corners

    @property
    def corner_checks(self):
        return {name: [c for c in self.checks if c.key.startswith(name + "_")] for name in SHORT}

    def __getattr__(self, name):
        # max_roll, lltd, roll_gradient, ... straight from the metrics
        if name.startswith("_") or name == "metrics":
            raise AttributeError(name)
        if name in FullCarMetrics.__dataclass_fields__:
            return getattr(self.metrics, name)
        raise AttributeError(name)

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)


def evaluate_full_car(case, result=None, keep_history=True):
    """Simulate one full-car case (unless a result is given) and judge all four corners."""

    result = result or simulate_full_car(case)

    metrics = compute_full_car_metrics(result)

    checks = check_full_car(metrics, case.limits)

    return FullCarEvaluation(
        case=case,
        metrics=metrics,
        checks=checks,
        feasible=is_feasible(checks),
        violation=total_violation(checks),
        result=result if keep_history else None,
    )
