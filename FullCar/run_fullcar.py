"""
Start the FSAE full-car suspension design tool, or run one scenario without it.

    python run_fullcar.py                       # the app (window)
    python run_fullcar.py --help                # list the scenarios
    python run_fullcar.py launch                # SR-18 baseline: 75 m launch at 1200 N
    python run_fullcar.py corner --g 1.5        # steady 1.5 g left turn
    python run_fullcar.py bump --speed 50       # bump under all four wheels at 50 km/h

The car is the SR-18 baseline in fullcar/fullcar.py, baseline_full_car_case().
Change the car there (or build your own FullCarCase in a script, see README).
"""

import argparse
import math
import multiprocessing
import sys
from pathlib import Path
from dataclasses import replace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from quartercar.config import GRAVITY, KPH_TO_M_S, RoadParams

from fullcar import (
    FLAT, SHORT, LateralParams, baseline_full_car_case, evaluate_full_car,
    full_car_modes, steady_state_cornering,
)
from fullcar import units
from fullcar.fullcar_plotting import plot_full_car, plot_textbook


def ride(case, speed_kph):
    """Constant speed (hold speed), the baseline's aero."""

    drive = replace(case.drive, mode="hold speed", initial_speed=None, run_time=0.0)
    return replace(case, drive=drive, road=replace(case.road, speed=speed_kph * KPH_TO_M_S))


def scenario(name, args):
    base = baseline_full_car_case()

    if name == "launch":
        return base, "75 m launch from rest, 1200 N (team baseline)"

    if name == "brake":
        bias = base.drive.brake_bias if args.bias is None else args.bias / 100
        drive = replace(base.drive, tractive_force=-abs(args.force), initial_speed=args.speed * KPH_TO_M_S,
                        run_time=6.0, brake_bias=bias)
        return replace(base, drive=drive), (f"braking {abs(args.force):.0f} N from {args.speed:.0f} km/h, "
                                            f"brake bias {bias * 100:.0f} % front")

    if name == "bump":
        case = ride(base, args.speed)
        return case, f"bump under all four wheels at {args.speed:.0f} km/h"

    if name == "one-side-bump":
        case = ride(base, args.speed)
        case = replace(case, road_right=RoadParams(profile=FLAT, speed=case.road.speed))
        return case, f"bump under the LEFT wheels only at {args.speed:.0f} km/h (roll + pitch)"

    if name == "ditch":
        case = ride(base, args.speed)
        case = replace(case, road=replace(case.road, profile="ditch", height=0.02, length=0.25))
        return case, f"20 mm deep, 250 mm wide hole under all wheels at {args.speed:.0f} km/h"

    if name == "corner":
        case = ride(base, args.speed)
        case = replace(
            case,
            road=RoadParams(profile=FLAT, speed=case.road.speed),
            lateral=LateralParams(acceleration=args.g * GRAVITY, start=0.1, ramp_time=0.3),
        )
        return case, f"{args.g:.2f} g left turn (ramped in over 0.3 s) at {args.speed:.0f} km/h"

    raise SystemExit(f"unknown scenario '{name}'")


SCENARIOS = {
    "launch": "team baseline: 75 m launch from rest at 1200 N (pitch, squat, wheel slip, aero)",
    "brake": "braking from --speed km/h with --force N and --bias % front (dive, load transfer)",
    "bump": "12.7 mm bump under all four wheels at --speed km/h (bounce + pitch)",
    "one-side-bump": "the same bump under the left wheels only (roll, pitch and warp)",
    "ditch": "a 20 mm sharp-edged hole under all wheels at --speed km/h",
    "corner": "steady left turn of --g lateral g (roll, lateral load transfer, LLTD)",
    "modes": "natural frequencies and damping of the 7 linear modes (no simulation)",
    "textbook": "recompute the textbook chapter's Examples 171 - 174 (plot)",
}


def print_modes(car):
    print(f"\n{'mode':<14s}{'frequency':>11s}{'damping':>10s}")
    for m in full_car_modes(car):
        zeta = "over" if m["damping_ratio"] is None else f"{m['damping_ratio']:.2f}"
        print(f"{m['name']:<14s}{m['frequency']:>8.2f} Hz{zeta:>10s}")


def print_results(evaluation, case):
    r = evaluation.result
    limits = case.limits

    print(f"\n{'':<26s}" + "".join(f"{n:>10s}" for n in SHORT) + f"{'limit':>12s}")

    def row(label, key, scale, unit, limit=None):
        values = [getattr(evaluation.corner_metrics[n], key) * scale for n in SHORT]
        text = f"{label:<26s}" + "".join(f"{v:>10.1f}" for v in values)
        if limit is not None:
            text += f"{limit * scale:>9.1f} {unit}"
        else:
            text += f"{'':>9s} {unit}"
        print(text)

    row("compression travel", "max_compression", 1000, "mm", limits.max_compression)
    row("rebound travel", "max_rebound", 1000, "mm", limits.max_rebound)
    row("min ride height", "min_ride_height", 1000, "mm", limits.min_ride_height)
    row("peak body accel", "max_body_acceleration", 1 / GRAVITY, "g", limits.max_body_acceleration)
    row("min tire load", "min_contact_force", 1, "N")
    row("tire load lost", "max_tire_load_loss", 100, "%")
    row("tire air time", "air_time", 1000, "ms", limits.max_air_time)

    print(f"\npeak pitch {math.degrees(evaluation.max_pitch):.2f} deg, "
          f"peak roll {math.degrees(evaluation.max_roll):.2f} deg, "
          f"end speed {r.speed[-1]:.1f} m/s after {r.position[-1]:.1f} m")

    if abs(r.lateral_acceleration[-1]) > 1e-9:
        ay = r.lateral_acceleration[-1]
        hand = steady_state_cornering(case.car, case.drive, ay)
        print(f"roll {math.degrees(evaluation.final_roll):.2f} deg "
              f"({math.degrees(evaluation.roll_gradient):.2f} deg/g), "
              f"lateral load transfer front {evaluation.front_load_transfer:.0f} N, "
              f"rear {evaluation.rear_load_transfer:.0f} N, LLTD {100 * evaluation.lltd:.1f} % front")
        print(f"   hand calculation: roll {math.degrees(hand['roll']):.2f} deg, "
              f"front {hand['front']:.0f} N, rear {hand['rear']:.0f} N, LLTD {100 * hand['lltd']:.1f} %"
              "  (no aero; model includes it)")

    print("\nPASS: every corner within the limits" if evaluation.passed
          else "\nFAIL: " + ", ".join(evaluation.failed))


def main():
    parser = argparse.ArgumentParser(
        description="Start the full-car app, or run one scenario without it.",
        epilog="scenarios:\n" + "\n".join(f"  {k:<15s}{v}" for k, v in SCENARIOS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("scenario", nargs="?", choices=SCENARIOS,
                        help="leave out to start the app")
    parser.add_argument("--speed", type=float, default=50.0, help="km/h (ride, corner and brake scenarios)")
    parser.add_argument("--g", type=float, default=1.5, help="lateral acceleration, g (corner)")
    parser.add_argument("--force", type=float, default=3000.0, help="braking force, N whole car (brake)")
    parser.add_argument("--bias", type=float, default=None,
                        help="brake bias, %% front (brake; default the baseline's 75)")
    parser.add_argument("--plot", help="PNG to save (default fullcar_<scenario>.png)")
    parser.add_argument("--units", choices=units.SYSTEMS, default=None,
                        help="units of the app and the saved plot (app default imperial; "
                             "plots from a scenario default to metric, like the printout)")
    args = parser.parse_args()

    if args.units is not None:
        units.set_system(args.units)

    if args.scenario is None:
        from fullcar.gui.fullcar_app import main as start_app
        start_app()
        return

    path = args.plot or f"fullcar_{args.scenario}.png"

    if args.scenario == "modes":
        print("SR-18 baseline, linear 7-DOF modes:")
        print_modes(baseline_full_car_case().car)
        return

    if args.scenario == "textbook":
        plot_textbook(path)
        print(f"saved {path}")
        return

    if args.units is None:
        units.set_system("metric")      # the printout below is in SI-style units

    case, title = scenario(args.scenario, args)

    print(f"SR-18 full car: {title}")
    evaluation = evaluate_full_car(case)
    print_results(evaluation, case)

    plot_full_car(evaluation, f"SR-18 full car: {title}", path)
    print(f"\nsaved {path}")


if __name__ == "__main__":

    # Needed for the sweep's worker processes on Windows (and frozen builds)
    multiprocessing.freeze_support()

    main()
