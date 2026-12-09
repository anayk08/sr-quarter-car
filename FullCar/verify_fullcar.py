"""
Checks of the full-car model: against the quarter car, the half car, the
textbook (Jazar & Marzbani, Vehicle Vibrations, ch. 12) and hand calculations.

    python verify_fullcar.py                          # every check that needs nothing else
    python verify_fullcar.py --halfcar PATH/TO/HalfCar    # also compare with the half car

Each line prints PASS or FAIL with the worst difference found.
"""

import argparse
import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from quartercar.config import GRAVITY, CornerParams, DamperSettings, DesignCase, RoadParams, SimSettings
from quartercar.model import simulate

from fullcar import (
    FLAT, SHORT, FullCarCase, FullCarParams, LateralParams, LongitudinalParams,
    baseline_full_car_case, half_car_baseline_full_car_case, evaluate_full_car, full_car_matrices, full_car_modes,
    simulate_full_car, steady_state_cornering,
)
from fullcar import textbook
from fullcar.fullcar import FullCarModel

FAILED = []


def report(name, error, tolerance, unit="of peak"):
    ok = error <= tolerance
    if not ok:
        FAILED.append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<62s} {error:.2e} {unit} (limit {tolerance:.0e})")


def relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-12))


# Tight solver for the comparisons (the models' own defaults are for speed)
TIGHT = dict(rtol=1e-9, atol=1e-12)


def ride_case(case, **changes):
    """A case at constant road speed (hold speed), no aero."""

    drive = replace(case.drive, mode="hold speed", initial_speed=None, run_time=0.0,
                    lift_area=0.0, drag_area=0.0)
    return replace(case, drive=drive, **changes)


# ---------------------------------------------------------------------------
# 1. FOUR QUARTER CARS
# ---------------------------------------------------------------------------

def check_quarter_cars():
    print("\n1. Four quarter cars: independent inertias, left = right, no bars, no aero")

    base = baseline_full_car_case()

    # Front and rear deliberately different (springs, nonlinear dampers,
    # masses). Left and right must match: a rigid body has only bounce, pitch
    # and roll, so it can only copy four quarter cars that need no chassis
    # warp, i.e. a car that is the same left and right on the same road.
    front = replace(base.car.front_left, damper=DamperSettings(LSC_ratio=0.5, LSR_ratio=0.8))
    rear = replace(base.car.rear_left, spring_rate=base.car.rear_left.spring_rate * 0.85,
                   damper=DamperSettings(HSC_ratio=0.4, LSR_ratio=1.3, HSR_ratio=0.6))

    car = replace(
        base.car,
        front_left=front, front_right=front, rear_left=rear, rear_right=rear,
        pitch_inertia=None, roll_inertia=None,                       # independent
        front_arb=0.0, rear_arb=0.0, front_roll_centre=0.0, rear_roll_centre=0.0,
    )

    sim = SimSettings(method="LSODA", **TIGHT)
    case = ride_case(replace(base, car=car, sim=sim))
    full = simulate_full_car(case)

    delay = car.wheelbase / case.road.speed

    for name, params, result in zip(SHORT, car.corners, full.corners):
        # The rear tires reach the bump wheelbase / speed later. Each quarter
        # car runs to the same end time as the full car, so both have the
        # same output samples.
        if name[0] == "F":
            road, settle = case.road, sim.settle_time + delay
        else:
            road, settle = replace(case.road, start_time=case.road.start_time + delay), sim.settle_time

        quarter = simulate(DesignCase(corner=params, road=road,
                                      sim=replace(sim, method="RK45", settle_time=settle)))

        error = max(relative(quarter.sprung_displacement, result.sprung_displacement),
                    relative(quarter.unsprung_displacement, result.unsprung_displacement),
                    relative(quarter.contact_force - quarter.static_tire_load,
                             result.contact_force - result.static_tire_load))
        report(f"{name} corner = quarter car (body, wheel, tire load)", error, 1e-5)


# ---------------------------------------------------------------------------
# 2. HALF CAR
# ---------------------------------------------------------------------------

def load_half_car(path):
    """Import HalfCar/halfcar/halfcar.py on its own (not the half-car app package)."""

    file = Path(path) / "halfcar" / "halfcar.py"

    if not file.exists():
        file = Path(path) / "halfcar.py"

    if not file.exists():
        return None

    spec = importlib.util.spec_from_file_location("halfcar_model", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def check_half_car(path):
    print("\n2. Two half cars: same road both sides, no lateral load")

    halfcar = load_half_car(path) if path else None

    if halfcar is None:
        print("  skip  (run with --halfcar PATH/TO/HalfCar to compare with the half car)")
        return

    half = halfcar.baseline_half_car_case()
    full = half_car_baseline_full_car_case()      # the same car as the half car's baseline

    sim_h = replace(half.sim, **TIGHT)
    sim_f = replace(full.sim, **TIGHT)

    cases = {
        "baseline 75 m launch (aero, slip, pitch)": (half, full),
        "braking from 20 m/s": (
            replace(half, drive=replace(half.drive, tractive_force=-3000.0, initial_speed=20.0, run_time=3.0)),
            replace(full, drive=replace(full.drive, tractive_force=-3000.0, initial_speed=20.0, run_time=3.0)),
        ),
        "hold speed over the bump (aero)": (
            replace(half, drive=replace(half.drive, mode="hold speed", initial_speed=None, run_time=0.0)),
            replace(full, drive=replace(full.drive, mode="hold speed", initial_speed=None, run_time=0.0)),
        ),
    }

    for name, (h, f) in cases.items():
        r = halfcar.simulate_half_car(replace(h, sim=sim_h))
        s = simulate_full_car(replace(f, sim=sim_f))
        n = min(len(r.time), len(s.time))
        error = max(
            relative(r.heave[:n], s.heave[:n]),
            relative(r.pitch[:n], s.pitch[:n]),
            relative(r.speed[:n], s.speed[:n]),
            relative(r.front.contact_force[:n], s.corners[0].contact_force[:n]),
            relative(r.rear.contact_force[:n], s.corners[3].contact_force[:n]),
            relative(r.front_slip[:n], s.slip[0, :n]) if np.abs(r.front_slip).max() > 1e-9 else 0.0,
        )
        report(f"{name}", error, 1e-5)


# ---------------------------------------------------------------------------
# 3. THE TEXTBOOK
# ---------------------------------------------------------------------------

def textbook_as_full_car(book):
    """The chapter's nominal car (12.43) as a FullCarParams."""

    l, wf, wr = book.l, book.w_f, book.w_r

    masses = (
        book.m * book.a2 / l * book.b2 / wf,     # FL: puts the CG b1 from the left wheel
        book.m * book.a2 / l * book.b1 / wf,
        book.m * book.a1 / l * book.b4 / wr,
        book.m * book.a1 / l * book.b3 / wr,
    )

    def corner(mass, unsprung, k, c, kt):
        ratio = c / (2 * math.sqrt(k * mass))
        return CornerParams(
            sprung_mass=mass, unsprung_mass=unsprung, spring_rate=k, motion_ratio=1.0,
            tire_spring_rate=kt, tire_damping_ratio=0.0,
            damper=DamperSettings(LSC_ratio=ratio, HSC_ratio=ratio, LSR_ratio=ratio, HSR_ratio=ratio),
            static_ride_height=0.15,
        )

    corners = [
        corner(masses[0], book.m_f, book.k_f, book.c_f, book.k_tf),
        corner(masses[1], book.m_f, book.k_f, book.c_f, book.k_tf),
        corner(masses[2], book.m_r, book.k_r, book.c_r, book.k_tr),
        corner(masses[3], book.m_r, book.k_r, book.c_r, book.k_tr),
    ]

    return FullCarParams(*corners, wheelbase=l, front_track=wf, rear_track=wr,
                         pitch_inertia=book.I_y, roll_inertia=book.I_x)


def check_textbook():
    print("\n3. Textbook (Jazar & Marzbani ch. 12)")

    book = textbook.TextbookCar()

    # Example 174: the book's printed natural frequencies
    f, _ = textbook.natural_frequencies(book)
    report("Example 174 natural frequencies, chapter's [m], [k]",
           float(np.abs(f - textbook.EXAMPLE_174_HZ).max()), 1.5e-3, "Hz (book prints 3 decimals)")

    f, _ = textbook.natural_frequencies(replace(book, I_y=2500.0))
    report("Example 174 with Iy = 2500 (12.72)",
           float(np.abs(f - textbook.EXAMPLE_174_IY2500_HZ).max()), 1.5e-3, "Hz")

    # Our matrices of the same car give the same modes
    car = textbook_as_full_car(book)
    ours = sorted(m["frequency"] for m in full_car_modes(car))
    report("full_car_modes of the same car = Example 174",
           float(np.abs(np.array(ours) - textbook.EXAMPLE_174_HZ).max()), 1.5e-3, "Hz")

    # ... and the same matrices, term by term (theta flips sign: book + = nose down)
    M, K, C = full_car_matrices(car)
    flip = np.diag([1, 1, -1, 1, 1, 1, 1])
    for label, ours_m, book_m in (("[m]", M, textbook.mass_matrix(book)),
                                  ("[k]", K, textbook.stiffness_matrix(book)),
                                  ("[c]", C, textbook.damping_matrix(book))):
        report(f"{label} = the chapter's {label} (12.20 - 12.30)",
               relative(book_m, flip @ ours_m @ flip), 1e-12, "of largest entry")

    # With antiroll bars: our bar term = the chapter's k_R terms
    bars = replace(book, k_Rf=20000.0, k_Rr=10000.0)
    K_bars = full_car_matrices(replace(car, front_arb=20000.0, rear_arb=10000.0))[1]
    report("[k] with antiroll bars = the chapter's (k_Rf, k_Rr)",
           relative(textbook.stiffness_matrix(bars), flip @ K_bars @ flip), 1e-12, "of largest entry")

    # Example figures: peaks the plots show
    t, x = textbook.example_171_step()
    report("Example 171 step: body bounce peak 0.149 m at 0.33 s (Fig 12.4)",
           abs(x[0].max() - 0.149) + abs(t[np.argmax(x[0])] - 0.332), 2e-3, "m + s")

    t, x = textbook.example_173_one_side_bump()
    report("Example 173 one-side bump: x2 peak 0.114 m, x4 0.108 m (Fig 12.8)",
           abs(x[4].max() - 0.1136) + abs(x[6].max() - 0.1078), 2e-3, "m")

    # Our nonlinear model with the book's car = the book's linear model, for
    # an input small enough that the tires never lift and the damper is
    # linear: a 10 mm bump under the right wheels only (rolls and pitches)
    speed = 10.0
    road = RoadParams(profile="bump", speed=speed, height=0.010, length=0.5, start_time=0.05)

    case = FullCarCase(
        car=car,
        road=RoadParams(profile=FLAT, speed=speed),
        road_right=road,
        sim=SimSettings(method="LSODA", settle_time=1.0, **TIGHT),
        drive=LongitudinalParams(mode="hold speed", lift_area=0.0, drag_area=0.0, cg_height=0.5),
    )
    result = simulate_full_car(case)

    model = FullCarModel(case)

    def book_input(time):
        y, rate = np.zeros(4), np.zeros(4)
        for i in range(4):
            z, slope = model.roads[i].height(speed * time - model.offsets[i])
            y[i], rate[i] = z, slope * speed
        return y, rate

    breaks = sorted({(k + model.offsets[i]) / speed for i in range(4) for k in model.kinks[i]})
    t_book, x_book = textbook.simulate(book, book_input, result.time[-1], breakpoints=breaks,
                                       samples=len(result.time))

    ours = np.array([result.heave, result.roll, -result.pitch,
                     *[c.unsprung_displacement for c in result.corners]])
    labels = ("bounce x", "roll phi", "pitch theta", "x1", "x2", "x3", "x4")
    worst = max(relative(x_book[k], ours[k]) for k in range(7))
    which = labels[int(np.argmax([relative(x_book[k], ours[k]) for k in range(7)]))]
    report(f"nonlinear full car = chapter's linear model, one-side bump (worst: {which})", worst, 1e-4)


# ---------------------------------------------------------------------------
# 4. HAND CALCULATIONS
# ---------------------------------------------------------------------------

def check_hand():
    print("\n4. Hand calculations")

    base = baseline_full_car_case()

    # Steady cornering, with bars and roll centres, both directions
    car = replace(base.car, front_arb=6000.0, rear_arb=3000.0,
                  front_roll_centre=0.04, rear_roll_centre=0.08)

    for ay in (1.5 * GRAVITY, -1.0 * GRAVITY):
        case = ride_case(replace(base, car=car), road=RoadParams(profile=FLAT, speed=15.0),
                         lateral=LateralParams(acceleration=ay, start=0.05, ramp_time=0.2))
        case = replace(case, sim=replace(case.sim, settle_time=3.0, **TIGHT))
        e = evaluate_full_car(case)
        hand = steady_state_cornering(car, case.drive, ay)
        error = max(abs(e.final_roll - hand["roll"]) / abs(hand["roll"]),
                    abs(e.front_load_transfer - hand["front"]) / abs(hand["front"]),
                    abs(e.rear_load_transfer - hand["rear"]) / abs(hand["rear"]))
        report(f"steady cornering {ay / GRAVITY:+.1f} g: roll, load transfer F / R", error, 1e-4, "relative")

    # Total lateral load transfer = m_s a_y h / t summed over axles (no unsprung)
    ay = 1.0 * GRAVITY
    hand = steady_state_cornering(car, base.drive, ay)
    total = hand["front"] * car.front_track + hand["rear"] * car.rear_track
    report("load transfer moment = ms a_y h (with roll centres and tires)",
           abs(total - car.sprung_mass * ay * base.drive.cg_height) / total, 1e-12, "relative")

    # Pure roll stiffness of a bar: K_arb * phi
    M, K, _ = full_car_matrices(replace(car, front_arb=6000.0))
    K0 = full_car_matrices(replace(car, front_arb=0.0))[1]
    report("antiroll bar adds exactly K_arb to the roll stiffness", abs((K - K0)[1, 1] - 6000.0) / 6000.0,
           1e-12, "relative")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--halfcar", help="folder of the half-car tool (HalfCar/), to compare with it")
    args = parser.parse_args()

    print("Full-car model checks")

    check_quarter_cars()
    check_half_car(args.halfcar)
    check_textbook()
    check_hand()

    print()
    if FAILED:
        print(f"{len(FAILED)} check(s) FAILED: " + "; ".join(FAILED))
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
