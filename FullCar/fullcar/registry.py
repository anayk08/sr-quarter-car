"""
Model registry: everything the GUI needs to know about one model, in one object.
"""

# ---------------------------------------------------------------------------
# MODEL REGISTRY
#
#   The GUI (forms, road editor, app) never imports a model's tables
#   directly. It is handed a ModelRegistry and reads them from there:
#
#     QUARTER_CAR   DesignCase, parameters.py tables, evaluate_design
#     FULL_CAR      baseline_full_car_case(), fullcar_parameters.py tables, evaluate_full_car
#
#   (The half car's registry, with the half car swapped for the full car.)
#
#   Adding another model = building another ModelRegistry; the form, the
#   sweep and the app take it unchanged.
#
#   evaluate must be a module-level function: big sweeps send it to worker
#   processes, so it has to pickle.
#
#   check_case (optional) finds input problems that need more than one
#   value, as {form key: message}; the setup form marks those boxes red.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------

from dataclasses import dataclass
from typing import Callable, Optional

from quartercar.config import DesignCase
from .fullcar import baseline_full_car_case
from .fullcar_metrics import DEFAULT_FULL_CAR_RANK_METRIC, FULL_CAR_RANK_METRICS, evaluate_full_car
from .fullcar_parameters import (
    DEFAULT_SWEEP_ROWS_FC,
    DERIVED_FC,
    PARAMETERS_FC,
    SECTIONS_FC,
    SWEEP_VARIABLES_FC,
    check_case_fc,
    road_tire_radius,
)
from quartercar.metrics import DEFAULT_RANK_METRIC, RANK_METRICS
from .parameters import DEFAULT_SWEEP_ROWS, DERIVED, PARAMETERS, SECTIONS, SWEEP_VARIABLES
from .sweep import SweepAxis, evaluate_design


# ---------------------------------------------------------------------------
# 2. MODEL REGISTRY
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelRegistry:
    """Everything the GUI needs to know about one model (tables, evaluation, road radius)."""

    name: str                      # "quarter car" / "half car" / "full car"
    case_factory: Callable         # () -> default case
    parameters: list
    sections: list
    derived: list
    sweep_variables: dict
    default_sweep_rows: list
    rank_metrics: dict
    default_rank_metric: str
    evaluate: Callable             # module-level, case -> Evaluation-like
    road_tire_radius: Callable     # case -> radius used to build/validate the road
    sweep_help: str                # help note under the sweep rows
    paired: bool = False           # True -> form shows front/rear columns
    check_case: Optional[Callable] = None   # case -> {form key: message}

    @property
    def parameter_by_key(self):
        """Key -> ParamSpec (for scripts and checks that set inputs by key)."""

        return {spec.key: spec for spec in self.parameters}

    def axis(self, key, start, stop, step):
        """SweepAxis that looks its key up in this model's sweep variables."""

        return SweepAxis(key, start, stop, step, variables=self.sweep_variables)


# ---------------------------------------------------------------------------
# 3. QUARTER CAR
# ---------------------------------------------------------------------------

def _corner_radius(case):
    """Tire radius the quarter-car road is built with."""

    return case.corner.tire_radius


QUARTER_CAR = ModelRegistry(
    name="quarter car",
    case_factory=DesignCase,
    parameters=PARAMETERS,
    sections=SECTIONS,
    derived=DERIVED,
    sweep_variables=SWEEP_VARIABLES,
    default_sweep_rows=DEFAULT_SWEEP_ROWS,
    rank_metrics=RANK_METRICS,
    default_rank_metric=DEFAULT_RANK_METRIC,
    evaluate=evaluate_design,
    road_tire_radius=_corner_radius,
    sweep_help=(
        "damping scale multiplies all four damping ratios from the setup tab "
        "(keeps their balance). Road height, length and pitch only apply to "
        "the preset cards."
    ),
)


# ---------------------------------------------------------------------------
# 4. FULL CAR
# ---------------------------------------------------------------------------

FULL_CAR = ModelRegistry(
    name="full car",
    case_factory=baseline_full_car_case,
    parameters=PARAMETERS_FC,
    sections=SECTIONS_FC,
    derived=DERIVED_FC,
    sweep_variables=SWEEP_VARIABLES_FC,
    default_sweep_rows=DEFAULT_SWEEP_ROWS_FC,
    rank_metrics=FULL_CAR_RANK_METRICS,
    default_rank_metric=DEFAULT_FULL_CAR_RANK_METRIC,
    evaluate=evaluate_full_car,
    road_tire_radius=road_tire_radius,
    sweep_help=(
        "damping scale multiplies all four damping ratios of every corner from the "
        "setup tab (front / rear damping scale: one axle; keeps their balance). "
        "Front / rear inputs set both wheels of that axle. Road height, length and "
        "pitch only apply to the preset cards; tractive force only to the tractive "
        "force drive mode."
    ),
    paired=True,
    check_case=check_case_fc,
)
