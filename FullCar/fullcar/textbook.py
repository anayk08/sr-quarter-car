"""
The textbook full car: Jazar & Marzbani, Vehicle Vibrations (Springer 2024),
chapter 12 "Full Car Vibrating Model", written out equation by equation.

This is the linear 7-DOF model exactly as the chapter gives it. It is the
reference the SR full car (fullcar.py) is checked against, and a quick way to
see what each term of the equations does.
"""

# ---------------------------------------------------------------------------
# THE CHAPTER'S MODEL (eqs 12.18 - 12.31)
#
#   [m] x'' + [c] x' + [k] x = F            (12.18)
#
#   x = [x, phi, theta, x1, x2, x3, x4]     (12.19)
#       x      body bounce (up)
#       phi    body roll   (left side up)
#       theta  body pitch  (NOSE DOWN in the chapter: body at the front axle
#                           = x - a1 theta)
#       x1..x4 wheel hop: 1 front left, 2 front right, 3 rear left,
#                         4 rear right
#
#   Body at each corner (the spring / damper deflection is this minus x_i):
#       1  x + b1 phi - a1 theta        2  x - b2 phi - a1 theta
#       3  x + b3 phi + a2 theta        4  x - b4 phi + a2 theta
#
#   Antiroll bars (k_Rf, k_Rr, c_Rf, c_Rr, N*m/rad) resist
#       phi - (x1 - x2) / w_f   and   phi - (x3 - x4) / w_r
#   The antipitch bar (k_P, c_P) resists
#       theta + ((x1 - x2) / 2 + (x3 - x4) / 2) / l
#
#   Road input F = [0, 0, 0, kt_f y1, kt_f y2, kt_r y3, kt_r y4]   (12.31)
#   (plus ct * y' when the tires have damping; 0 in all the examples)
#
# Equations (12.20) - (12.30) are typed in below term by term, so this file
# can be read next to the book.
# ---------------------------------------------------------------------------


import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class TextbookCar:
    """Table 12.1 of the chapter. Defaults = the examples' nominal car (12.43)."""

    m: float = 1344.0        # kg, body
    m_f: float = 42.0        # kg, each front wheel
    m_r: float = 50.0        # kg, each rear wheel
    I_x: float = 1800.0      # kg*m^2, roll
    I_y: float = 2100.0      # kg*m^2, pitch

    a1: float = 1.4          # m, CG to front axle
    a2: float = 1.47         # m, CG to rear axle
    b1: float = 0.8652       # m, CG to front left wheel
    b2: float = 0.9085       # m, CG to front right wheel
    b3: float = 0.8852       # m, CG to rear left wheel
    b4: float = 0.9285       # m, CG to rear right wheel

    k_f: float = 22000.0     # N/m
    k_r: float = 25000.0
    c_f: float = 1630.0      # N*s/m
    c_r: float = 1900.0
    k_tf: float = 250000.0   # N/m, tires
    k_tr: float = 250000.0
    c_tf: float = 0.0
    c_tr: float = 0.0

    k_Rf: float = 0.0        # N*m/rad, antiroll bars
    k_Rr: float = 0.0
    c_Rf: float = 0.0
    c_Rr: float = 0.0
    k_P: float = 0.0         # antipitch bar
    c_P: float = 0.0

    @property
    def l(self):
        return self.a1 + self.a2

    @property
    def w_f(self):
        return self.b1 + self.b2

    @property
    def w_r(self):
        return self.b3 + self.b4


def mass_matrix(car):
    """[m], eq (12.20)."""

    return np.diag([car.m, car.I_x, car.I_y, car.m_f, car.m_f, car.m_r, car.m_r])


def _matrix(car, kf, kr, ktf, ktr, kRf, kRr, kP):
    """
    [k] (12.26) - (12.30), or [c] (12.21) - (12.25) with damping rates passed
    in: the two matrices have the same form.
    """

    a1, a2, b1, b2, b3, b4 = car.a1, car.a2, car.b1, car.b2, car.b3, car.b4
    l, wf, wr = car.l, car.w_f, car.w_r

    k = np.zeros((7, 7))

    # (12.27)
    k[0, 0] = 2 * kf + 2 * kr
    k[0, 1] = k[1, 0] = (b1 - b2) * kf + (b3 - b4) * kr
    k[0, 2] = k[2, 0] = 2 * (a2 * kr - a1 * kf)
    k[1, 1] = (b1**2 + b2**2) * kf + (b3**2 + b4**2) * kr + kRf + kRr

    # (12.28)
    k[1, 2] = k[2, 1] = a1 * (b2 - b1) * kf + a2 * (b3 - b4) * kr
    k[1, 3] = k[3, 1] = -b1 * kf - kRf / wf
    k[1, 4] = k[4, 1] = b2 * kf + kRf / wf
    k[1, 5] = k[5, 1] = -b3 * kr - kRr / wr
    k[1, 6] = k[6, 1] = b4 * kr + kRr / wr

    # (12.29)
    k[2, 2] = 2 * a1**2 * kf + 2 * a2**2 * kr + kP
    k[2, 3] = k[3, 2] = a1 * kf + kP / (2 * l)
    k[2, 4] = k[4, 2] = a1 * kf - kP / (2 * l)
    k[2, 5] = k[5, 2] = -a2 * kr + kP / (2 * l)
    k[2, 6] = k[6, 2] = -a2 * kr - kP / (2 * l)

    # First row / column (12.26)
    k[0, 3] = k[3, 0] = -kf
    k[0, 4] = k[4, 0] = -kf
    k[0, 5] = k[5, 0] = -kr
    k[0, 6] = k[6, 0] = -kr

    # (12.30)
    p = kP / (4 * l**2)
    k[3, 3] = kf + kRf / wf**2 + p + ktf
    k[3, 4] = k[4, 3] = -kRf / wf**2 - p
    k[4, 4] = kf + kRf / wf**2 + p + ktf
    k[5, 5] = kr + kRr / wr**2 + p + ktr
    k[5, 6] = k[6, 5] = -kRr / wr**2 - p
    k[6, 6] = kr + kRr / wr**2 + p + ktr

    # Antipitch coupling front <-> rear wheels (12.26)
    k[3, 5] = k[5, 3] = p
    k[3, 6] = k[6, 3] = -p
    k[4, 5] = k[5, 4] = -p
    k[4, 6] = k[6, 4] = p

    return k


def stiffness_matrix(car):
    """[k], eqs (12.26) - (12.30)."""

    return _matrix(car, car.k_f, car.k_r, car.k_tf, car.k_tr, car.k_Rf, car.k_Rr, car.k_P)


def damping_matrix(car):
    """[c], eqs (12.21) - (12.25)."""

    return _matrix(car, car.c_f, car.c_r, car.c_tf, car.c_tr, car.c_Rf, car.c_Rr, car.c_P)


def natural_frequencies(car):
    """
    Natural frequencies (Hz, lowest first) and mode shapes of A = [m]^-1 [k]
    (12.55) - (12.64). Each shape is scaled so its largest entry is 1.
    """

    A = np.linalg.solve(mass_matrix(car), stiffness_matrix(car))

    values, vectors = np.linalg.eig(A)
    order = np.argsort(values.real)

    frequencies = np.sqrt(values.real[order]) / (2 * np.pi)
    shapes = vectors.real[:, order]
    shapes = shapes / shapes[np.argmax(np.abs(shapes), axis=0), range(7)]

    return frequencies, shapes


# ---------------------------------------------------------------------------
# TIME RESPONSE (section 12.2)
# ---------------------------------------------------------------------------

def simulate(car, road, end_time, breakpoints=(), samples=2001):
    """
    Solve (12.18) for a road input.

    road(t) -> (y, y_dot), two arrays of 4: the road under wheels 1..4 and
    its rate. breakpoints = times where the input jumps (the solver restarts
    there). Starts at rest at x = 0.

    Returns (time, x) with x of shape (7, samples), in the order of (12.19).
    """

    M, C, K = mass_matrix(car), damping_matrix(car), stiffness_matrix(car)
    tire_k = np.array([car.k_tf, car.k_tf, car.k_tr, car.k_tr])
    tire_c = np.array([car.c_tf, car.c_tf, car.c_tr, car.c_tr])

    M_inv = np.linalg.inv(M)

    def equations(t, state, edge):
        x, v = state[:7], state[7:]
        y, y_dot = road(min(max(t, edge[0]), edge[1]))
        F = np.zeros(7)
        F[3:] = tire_k * y + tire_c * y_dot                    # (12.31)
        return np.concatenate([v, M_inv @ (F - C @ v - K @ x)])

    time = np.linspace(0.0, end_time, samples)
    states = np.zeros((14, samples))

    edges = [0.0] + sorted(b for b in breakpoints if 0 < b < end_time) + [end_time]
    state = np.zeros(14)

    for start, stop in zip(edges[:-1], edges[1:]):
        nudge = 1e-9 * (stop - start)
        edge = (start + nudge, stop - nudge)
        solution = solve_ivp(equations, [start, stop], state, args=(edge,), method="RK45",
                             rtol=1e-8, atol=1e-11, max_step=1e-3, dense_output=True)
        inside = (time >= start) & (time <= stop)
        states[:, inside] = solution.sol(time[inside])
        state = solution.y[:, -1]

    return time, states[:7]


def example_171_step(car=None, Y=0.1):
    """Example 171: a step of Y under all four wheels at t = 0 (12.42). Fig 12.4."""

    car = car or TextbookCar()

    def road(t):
        return np.full(4, Y if t > 0 else 0.0), np.zeros(4)

    return simulate(car, road, 1.0)


def example_172_lagged_step(car=None, Y=0.1, v=10.0):
    """Example 172: front wheels hit a step at t = 0, rear at t0 = l / v (12.45 - 12.49). Fig 12.6."""

    car = car or TextbookCar()
    t0 = car.l / v

    def road(t):
        front = Y if t > 0 else 0.0
        rear = Y if t > t0 else 0.0
        return np.array([front, front, rear, rear]), np.zeros(4)

    return simulate(car, road, 1.0, breakpoints=(t0,))


def example_173_one_side_bump(car=None, Y=0.1, q=math.pi / 10, v=5.0):
    """
    Example 173: a sine-square bump of height Y and length q under the RIGHT
    wheels only (12.50 - 12.53). Figs 12.8 - 12.10.

    The book prints v = 10 m/s (12.53), but its figures were made at 5 m/s:
    at 5 m/s every peak and its time match Figs 12.8 - 12.10 (x2 0.114 m at
    0.05 s, x4 0.108 m at 0.63 s, rear wheels reach the bump at l / v =
    0.57 s); at 10 m/s the rear wheels would hit it at 0.29 s. So 5 m/s is
    the default here.
    """

    car = car or TextbookCar()
    omega = v * math.pi / q
    t0 = car.l / v
    length = q / v

    def bump(t):
        if 0 <= t <= length:
            return Y * math.sin(omega * t) ** 2, Y * omega * math.sin(2 * omega * t)
        return 0.0, 0.0

    def road(t):
        y2, y2_dot = bump(t)
        y4, y4_dot = bump(t - t0)
        return np.array([0.0, y2, 0.0, y4]), np.array([0.0, y2_dot, 0.0, y4_dot])

    return simulate(car, road, 1.0, breakpoints=(length, t0, t0 + length))


# Example 174 (12.66) and its Iy = 2500 variant (12.72), as printed
EXAMPLE_174_HZ = (0.985, 1.255, 1.476, 11.805, 11.812, 12.809, 12.813)
EXAMPLE_174_IY2500_HZ = (0.985, 1.241, 1.368, 11.805, 11.811, 12.809, 12.813)


if __name__ == "__main__":
    f, _ = natural_frequencies(TextbookCar())
    print("Example 174 natural frequencies (Hz):", np.round(f, 3))
    print("book:                                ", EXAMPLE_174_HZ)
    f, _ = natural_frequencies(replace(TextbookCar(), I_y=2500.0))
    print("with Iy = 2500:                      ", np.round(f, 3))
    print("book:                                ", EXAMPLE_174_IY2500_HZ)
