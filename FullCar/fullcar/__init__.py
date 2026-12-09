"""
FSAE full-car model: the four quarter-car corners under one body that
heaves, pitches and rolls, with the half car's longitudinal dynamics and a
cornering (lateral) load.

    from fullcar import baseline_full_car_case, simulate_full_car
    result = simulate_full_car(baseline_full_car_case())

Start the app with:    python run_fullcar.py   (or python -m fullcar)
Run a scenario with:   python run_fullcar.py --help
Check the model with:  python verify_fullcar.py
"""

from .fullcar import (
    BUMP_SIDES,
    CORNERS,
    DRIVE_MODES,
    SHORT,
    FLAT,
    FullCarCase,
    FullCarModel,
    FullCarParams,
    FullCarResult,
    LateralParams,
    LongitudinalParams,
    baseline_full_car_case,
    half_car_baseline_full_car_case,
    full_car_matrices,
    full_car_modes,
    simulate_full_car,
    steady_state_cornering,
)
from .fullcar_metrics import FullCarEvaluation, FullCarMetrics, evaluate_full_car
from .registry import FULL_CAR, ModelRegistry
from .sweep import SweepAxis, run_sweep

__all__ = [
    "BUMP_SIDES", "CORNERS", "DRIVE_MODES", "SHORT", "FLAT", "FULL_CAR", "ModelRegistry",
    "FullCarEvaluation", "FullCarMetrics", "SweepAxis", "run_sweep",
    "FullCarCase", "FullCarModel", "FullCarParams", "FullCarResult",
    "LateralParams", "LongitudinalParams",
    "baseline_full_car_case", "half_car_baseline_full_car_case", "evaluate_full_car",
    "full_car_matrices", "full_car_modes",
    "simulate_full_car", "steady_state_cornering",
]
