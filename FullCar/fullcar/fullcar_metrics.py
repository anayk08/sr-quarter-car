"""
Key numbers and pass / fail of one full-car run.
"""

# ---------------------------------------------------------------------------
# FULL-CAR METRICS
#
#   Every corner is judged exactly like a quarter car: compute_metrics and
#   check_constraints run unchanged on each of the four corners (their
#   sprung values are the body AT THAT CORNER: heave + pitch + roll).
#   A setup passes only if all four corners pass.
#
#   Body numbers only the full car has:
#     max_roll, max_pitch            rad, peak |angle|
#     final_roll                     rad, at the end of the run (steady cornering)
#     roll_gradient                  rad per m/s^2 of lateral acceleration
#     lateral_load_transfer          N gained by the outer wheels, front / rear,
#                                    at the end of the run
#     lltd                           front share of the lateral load transfer
# ---------------------------------------------------------------------------


from dataclasses import dataclass

import numpy as np

from quartercar.constraints import check_constraints, is_feasible
from quartercar.metrics import compute_metrics

from .fullcar import SHORT, simulate_full_car


@dataclass
class FullCarEvaluation:
    result: object
    corner_metrics: dict              # "FL" -> Metrics
    corner_checks: dict               # "FL" -> [ConstraintCheck]
    passed: bool

    max_roll: float
    max_pitch: float
    final_roll: float
    roll_gradient: float              # rad / (m/s^2), nan without lateral load
    front_load_transfer: float        # N, end of run
    rear_load_transfer: float
    lltd: float                       # nan without lateral load

    @property
    def failed(self):
        """Names of the failed limits, e.g. ['FR compression travel']."""

        return [f"{corner} {check.label}"
                for corner, checks in self.corner_checks.items()
                for check in checks if not check.passed]


def evaluate_full_car(case, result=None):
    """Simulate (unless a result is given), then measure and check it."""

    result = result or simulate_full_car(case)

    metrics, checks = {}, {}

    for name, corner in zip(SHORT, result.corners):
        metrics[name] = compute_metrics(corner)
        checks[name] = check_constraints(metrics[name], case.limits)

    # Lateral load transfer at the end of the run: half the right-left
    # difference of the contact forces on each axle
    contact = np.array([c.contact_force[-1] for c in result.corners])
    reference = np.array([c.static_tire_load for c in result.corners])
    change = contact - reference
    ay = result.lateral_acceleration[-1]
    sign = 1.0 if ay >= 0 else -1.0                  # + a_y: right wheels are outer

    front = sign * 0.5 * (change[1] - change[0])
    rear = sign * 0.5 * (change[3] - change[2])

    has_lateral = abs(ay) > 1e-9

    return FullCarEvaluation(
        result=result,
        corner_metrics=metrics,
        corner_checks=checks,
        passed=all(is_feasible(c) for c in checks.values()),
        max_roll=float(np.abs(result.roll).max()),
        max_pitch=float(np.abs(result.pitch).max()),
        final_roll=float(result.roll[-1]),
        roll_gradient=float(result.roll[-1] / ay) if has_lateral else float("nan"),
        front_load_transfer=float(front),
        rear_load_transfer=float(rear),
        lltd=float(front / (front + rear)) if has_lateral and front + rear else float("nan"),
    )
