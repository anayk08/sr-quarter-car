"""
Main window of the FSAE full-car design tool.
"""

# ---------------------------------------------------------------------------
# FULL-CAR APP
#
#   The quarter-car window (app.py) with the full-car model plugged in, the
#   same way the half-car app plugs in the half car:
#
#     model      FULL_CAR registry: front and rear corner inputs side by
#                side (each sets the left AND right wheel), tracks, inertias,
#                antiroll bars, roll centres, cornering load and which side
#                of the car the road feature is under; all four corners
#                judged against the same design limits
#     road view  the car from behind (roll plane) over a top view; the rear
#                tires meet the road wheelbase / speed after the front ones
#     response   3 x 3: heave + pitch + roll, every corner's trace, lateral
#                load transfer (or aero), speed + longitudinal accel, slip
#     results    front / rear values are the worse wheel of that axle; the
#                last cell shows peak roll and pitch, and the LLTD when
#                cornering
#     sweep      springs, antiroll bars, damping, roll centres, tracks, CG
#                height, lateral g, aero, ..., ranked by worst-corner, roll,
#                load transfer or longitudinal metrics
#
#   Same layout, views, shortcuts and road editor as the quarter-car tool.
#   Green palette, so the three windows are never mixed up side by side.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------

import math
import tkinter as tk

from quartercar.config import GRAVITY

from .. import units

from ..fullcar_parameters import AXLES
from ..fullcar_plotting import plot_full_car_response, plot_full_car_road
from ..plotting import GREEN_PLOT
from ..registry import FULL_CAR
from .app import QuarterCarApp
from .theme import GREEN, enable_dpi_awareness


RESULT_CELLS_FC = (
    ("spring_rate", "spring rate F / R"),
    ("ride_height", "min ride height F / R"),
    ("travel", "max travel  comp / reb"),      # worst wheel
    ("acceleration", "body accel F / R"),
    ("roll", "peak roll / pitch"),
)

WHEELS = {"front": ("FL", "FR"), "rear": ("RL", "RR")}


# ---------------------------------------------------------------------------
# 2. MAIN WINDOW
# ---------------------------------------------------------------------------

class FullCarApp(QuarterCarApp):

    TITLE = "FSAE full-car suspension design tool"

    PALETTE = GREEN
    PLOT_PALETTE = GREEN_PLOT

    registry = FULL_CAR

    SHOWN_IN_CELLS = ("front_spring_rate", "rear_spring_rate")

    # -------------------------------------------------------------------
    # Results bar
    # -------------------------------------------------------------------

    def result_cells(self):
        return RESULT_CELLS_FC

    def show_results(self, evaluation, header=""):
        """Front / rear numbers side by side (worse wheel); a cell passes only if all wheels do."""

        car = evaluation.case.car
        limits = evaluation.case.limits
        metrics = evaluation.metrics
        checks = {check.key: check for check in evaluation.checks}

        def every(key):
            return all(checks[f"{wheel}_{key}"].passed
                       for axle in AXLES for wheel in WHEELS[axle])

        front, rear = car.front_left, car.rear_left

        self.cells["spring_rate"].show(
            f"{units.show(front.spring_rate, 'N/mm', 1, unit=False)} / "
            f"{units.show(rear.spring_rate, 'N/mm', 1)}",
            f"wheel {units.show(front.wheel_rate, 'N/mm', 1, unit=False)} / "
            f"{units.show(rear.wheel_rate, 'N/mm', 1)}",
        )

        self.cells["ride_height"].show(
            f"{units.show(metrics.front_min_ride_height, 'mm', 1, unit=False)} / "
            f"{units.show(metrics.rear_min_ride_height, 'mm', 1)}",
            f"limit {units.show(limits.min_ride_height, 'mm', 1)}",
            every("ride_height"),
        )

        self.cells["travel"].show(
            f"{units.show(metrics.max_compression, 'mm', 1, unit=False)} / "
            f"{units.show(metrics.max_rebound, 'mm', 1)}",
            f"limits {units.show(limits.max_compression, 'mm', 1, unit=False)} / "
            f"{units.show(limits.max_rebound, 'mm', 1)}",
            every("compression") and every("rebound"),
        )

        self.cells["acceleration"].show(
            f"{metrics.front_max_body_acceleration / GRAVITY:.2f} / "
            f"{metrics.rear_max_body_acceleration / GRAVITY:.2f} g",
            f"limit {limits.max_body_acceleration / GRAVITY:.2f} g",
            every("body_acceleration"),
        )

        self.cells["roll"].show(
            f"{math.degrees(metrics.max_roll):.2f} / {math.degrees(metrics.max_pitch):.2f} deg",
            self._roll_text(evaluation),
        )

        summary = f"{self._contact_text(metrics, limits)} | {self._drive_text(evaluation)}"

        self._show_verdict(evaluation, summary, header)

    @staticmethod
    def _roll_text(evaluation):
        """LLTD and roll gradient when cornering, else the longitudinal accel."""

        metrics = evaluation.metrics

        if math.isfinite(metrics.lltd):
            return (f"LLTD {metrics.lltd * 100:.1f} % F, "
                    f"{math.degrees(metrics.roll_gradient):.2f} deg/g")

        accel = metrics.max_longitudinal_acceleration / GRAVITY
        decel = metrics.max_deceleration / GRAVITY

        if evaluation.case.drive.mode != "tractive force":
            return f"long. accel ±{max(accel, decel):.2f} g"

        return f"braking {decel:.2f} g" if decel > accel else f"accel {accel:.2f} g"

    @staticmethod
    def _drive_text(evaluation):
        """Drive mode and what it gave (metrics only, so it works for sweep points)."""

        case = evaluation.case
        drive = case.drive
        metrics = evaluation.metrics

        ay = case.lateral.acceleration
        turn = (f", {abs(ay) / GRAVITY:.2f} g {'left' if ay > 0 else 'right'} turn"
                if abs(ay) > 1e-9 else "")

        if drive.mode != "tractive force":
            return f"hold speed {units.show(case.initial_speed, 'km/h')}{turn}"

        verb = "drive" if drive.tractive_force >= 0 else "brake"
        share = drive.drive_split if drive.tractive_force >= 0 else drive.brake_bias
        what = "split" if drive.tractive_force >= 0 else "bias"
        text = (f"{verb} {units.show(abs(drive.tractive_force), 'N')} "
                f"({what} {share * 100:.0f} % F){turn}")

        if math.isfinite(metrics.time_to_75m):
            return f"{text}, 0-75 m {metrics.time_to_75m:.2f} s"

        return f"{text}, {units.show(metrics.final_speed, 'km/h')} at the end"

    @staticmethod
    def _contact_text(metrics, limits):
        """Contact summary of the worst wheel."""

        corners = metrics.corners

        if metrics.air_time > 0:
            name = max(corners, key=lambda wheel: corners[wheel].air_time)
            return (f"{name} tire in the air {metrics.air_time * 1000:.1f} ms "
                    f"(limit {limits.max_air_time * 1000:.1f} ms)")

        name = min(corners, key=lambda wheel: corners[wheel].min_contact_force)
        worst = corners[name]

        return (f"tires on the ground, lowest load {units.show(worst.min_contact_force, 'N')} "
                f"on {name} ({worst.max_tire_load_loss * 100:.0f} % lost)")

    @staticmethod
    def _key_line(evaluation):
        """Key roll / longitudinal numbers of one setup (sweep hover note and header)."""

        metrics = evaluation.metrics
        drive = evaluation.case.drive

        if math.isfinite(metrics.lltd):
            return (f"LLTD {metrics.lltd * 100:.1f} % F | roll "
                    f"{math.degrees(metrics.roll_gradient):.2f} deg/g | transfer "
                    f"F {units.show(metrics.front_load_transfer, 'N', unit=False)} / "
                    f"R {units.show(metrics.rear_load_transfer, 'N')}")

        if drive.mode == "tractive force" and drive.tractive_force < 0:
            return (f"braking {metrics.max_deceleration / GRAVITY:.2f} g | "
                    f"{units.show(metrics.final_speed, 'km/h')} at the end")

        if drive.mode == "tractive force":
            reached = (f"{metrics.time_to_75m:.2f} s" if math.isfinite(metrics.time_to_75m)
                       else "not reached")
            return (f"0-75 m {reached} | "
                    f"accel {metrics.max_longitudinal_acceleration / GRAVITY:.2f} g")

        return (f"roll {math.degrees(metrics.max_roll):.2f} deg | "
                f"pitch {math.degrees(metrics.max_pitch):.2f} deg")

    # -------------------------------------------------------------------
    # Views, hover note, input note
    # -------------------------------------------------------------------

    def plot_road(self, figure, case, selected):
        return plot_full_car_road(figure, case, selected, palette=self.PLOT_PALETTE)

    def plot_response(self, figure, evaluation):
        plot_full_car_response(figure, evaluation, palette=self.PLOT_PALETTE)

    def hover_lines(self, point):

        metrics = point.evaluation.metrics

        return [
            f"accel F {metrics.front_max_body_acceleration / GRAVITY:.2f} / "
            f"R {metrics.rear_max_body_acceleration / GRAVITY:.2f} g | "
            f"load lost {metrics.max_tire_load_loss * 100:.0f} %",
            f"comp {units.show(metrics.max_compression, 'mm', 1)} | "
            f"min RH {units.show(metrics.min_ride_height, 'mm', 1)}",
            self._key_line(point.evaluation),
        ]

    def _sweep_header(self):
        """The quarter-car sweep line, plus the best setup's roll / longitudinal numbers."""

        return (f"{super()._sweep_header()} | "
                f"best setup: {self._key_line(self.ranked[0].evaluation)}")

    def metric_text(self, metric, metrics):

        # A missing value ("not reached", "-") has no unit
        if not math.isfinite(metric.display(metrics)):
            return metric.format(metrics)

        return super().metric_text(metric, metrics)

    def csv_value(self, metric, metrics):

        if not math.isfinite(metric.display(metrics)):
            return metric.format(metrics)

        return super().csv_value(metric, metrics)

    def input_note(self, case):

        # A whole-car mass typed in by mistake is the most likely input error
        if max(c.sprung_mass for c in case.car.corners) > 150:
            return " - note: sprung masses are one corner's share, not the whole car"

        return ""


# ---------------------------------------------------------------------------
# 3. START
# ---------------------------------------------------------------------------

def main():
    enable_dpi_awareness()
    root = tk.Tk()
    FullCarApp(root)
    root.mainloop()
