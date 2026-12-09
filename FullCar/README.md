# SR-18 Full Car modeling tool

A desktop app for the whole car: four quarter-car corners under one body that
**bounces, pitches and rolls**, moving forward. It is the half car with both
sides, so it keeps everything the half car does (pitch, aero, launch, braking,
wheel slip) and adds **roll, antiroll bars, roll centres, one-sided bumps and
a cornering load** (lateral load transfer, roll gradient, LLTD). It has the
same layout, views, road editor and sweep as the quarter-car and half-car
apps, in green so the three windows are never mixed up.

Built the same way as the half car: `quartercar/` is the quarter-car package
the half car ships with, **unmodified**, and every corner of the full car is
one of its corners (spring, 4-way damper, lift-off tire, road). The full
car's own code is in `fullcar/`; the app's window, form, road editor and
sweep in `fullcar/gui/` are the half car's, with the full car plugged in.

Every equation is in this file and in `fullcar/fullcar.py`, and
`verify_fullcar.py` checks the model against the quarter car, the half car,
the textbook (Jazar & Marzbani, *Vehicle Vibrations*, ch. 12) and hand
calculations.

## Setup

Needs Python 3.9 or newer. The python.org installers for Windows and macOS
include Tkinter. (On macOS, use the python.org Python: Apple's built-in
`/usr/bin/python3` has an old Tk whose windows never appear. Homebrew's
Python needs `brew install python-tk`.)

```
pip install -r requirements.txt
python run_fullcar.py
```

`python -m fullcar` also starts it. On Linux, install Tk first
(`sudo apt install python3-tk`). `python verify_fullcar.py` runs the model
checks (no window).

## Using the app

Same as the half-car app; what the green app shows:

**Units.** The **imperial / metric** switch at the top right of the
parameters panel changes every number in the app at once: inputs, derived
values, results, charts, the sweep and its ranking table, and the CSV
export. Imperial (the default) is in, lb, lbf, lbf/in, lbf·ft/deg and
**mph**; metric is mm, kg, N, N/mm, Nm/deg and km/h. Distance along
the road is in ft or m. Switching converts what is in the boxes, so the
setup stays the same: switching back and forth never changes a value.
g, deg, Hz, s, %, %F and ratios are the same in both, and so are ClA and
CdA (m², as the aero team quotes them).

**Names follow the team's design reviews**: CoNL (aero balance, %F),
ClA / CdA, torque split (%F), brake bias (%F), RCH, track width, ride height
(to undertray), LSC / HSC / LSR / HSR, LLTD (%F). Every input has a tooltip.

**Weight** is set as on the scales: **total weight (with driver)** and
**weight distribution (%F)**, plus the unsprung mass per corner. The corner
sprung masses follow (shown below them). Changing an unsprung mass keeps
the total weight and %F, as it would on the scales.

**Tire pressure** (8 / 10 / 12 psi) fills in the tire spring rates measured
at that pressure (412 / 493 / 548 lbf/in, SR-18 Inboard DDR). Typing
another rate sets it to *custom*.

| Area | Full-car version |
|---|---|
| setup tab | Chassis (wheelbase, front / rear track width, CG height, pitch and roll inertia: blank = the corner masses as points), roll (ARB and RCH, front / rear), weight (total, %F, unsprung), then every corner input as a front / rear pair (each sets the left **and** right wheel), tire pressure, aero (ClA, CdA, CoNL), drive & tire (including the **torque split** and **brake bias**, both %F), cornering (lateral g, when it starts, ramp time) and the road. Derived values: CG position, inertias, longitudinal load transfer, roll stiffness front / rear, roll gradient and LLTD (hand calculation), bounce / pitch / roll and wheel hop / tramp frequencies, modal damping, aero loads and sink, traction limit, steady-state roll and load transfer at the cornering g. |
| road section | **road feature under**: both sides, left side or right side. One side only rolls and warps the car; the other side drives on a flat road. |
| sweep tab | Front / rear springs, ARBs, damping scales, motion ratios, RCH, track widths, CG height, lateral g, wheelbase, ClA, CoNL, tractive force, total weight, weight %F, torque split, brake bias, every other corner input per axle. |
| road view | The car from behind (both rear corners, body, CG height, roll centre, bar, which wheels the bump is under, the cornering push) over a top view (wheels, tracks, CG, a / b). |
| response view | 3 x 3: heave + pitch + roll, suspension travel, body acceleration, ride height, tire load (each for all four corners: front blue, rear orange, left solid, right dashed), lateral load transfer front / rear with a_y (or aero when driving straight), speed + longitudinal accel, wheel slip, damper curves. The worst corner of each panel is labelled. |
| results | Spring rate F / R, min ride height F / R and body accel F / R (worse wheel of each axle), worst travel, peak roll / pitch with the LLTD and roll gradient when cornering. The summary line names the wheel with the least load and the drive / turn. |
| sweep / ranking | Ranks by the worst corner, one axle, peak roll or pitch, roll gradient, LLTD, lateral load transfer front / rear, or the half car's longitudinal numbers. |

All four corners are judged against the same design limits; a setup passes
only if all four do (failed limits are named "FL ...", "FR ...", ...).

A typical cornering study: drive mode *hold speed*, run time 0, initial
speed blank, lateral acceleration 1.2 g, ramp starts at 0.1 s; run it, then
sweep the front and rear anti-roll bars and rank by LLTD or roll gradient.

A braking study: drive mode *tractive force*, tractive force -3000 N (or
-675 lbf), initial speed 60 km/h (37 mph), run time 2 s; sweep the brake
bias from 65 to 85 %F and look at the wheel slip and pitch (dive).

## Without the app (command line)

```
python run_fullcar.py --help       # lists the scenarios
python run_fullcar.py launch       # runs one: prints results, saves fullcar_launch.png
python run_fullcar.py launch --units imperial   # the saved plot in imperial
```

The printout is in SI-style units (mm, N, km/h), and so is the saved plot
unless `--units imperial` is given.

### Scenarios

| Command | What it runs |
|---|---|
| `python run_fullcar.py launch` | team baseline: 75 m launch from rest at 1200 N (pitch, squat, slip, aero) |
| `python run_fullcar.py brake --speed 50 --force 3000 --bias 65` | braking with 65 %F brake bias (default: the baseline's 75 %F): dive, load transfer to the front |
| `python run_fullcar.py bump --speed 50` | 12.7 mm bump under all four wheels (bounce + pitch) |
| `python run_fullcar.py one-side-bump` | the same bump under the left wheels only (roll, pitch, warp) |
| `python run_fullcar.py ditch` | 20 mm sharp-edged hole under all wheels |
| `python run_fullcar.py corner --g 1.5` | steady left turn: roll, roll gradient, lateral load transfer, LLTD |
| `python run_fullcar.py modes` | the 7 natural frequencies and damping ratios |
| `python run_fullcar.py textbook` | recomputes the textbook chapter's Examples 171-174 |

Each run prints every corner against the design limits (the quarter car's
limits, checked on all four corners), then PASS or the failed limits, and
saves a 3 x 3 plot. Example (corner):

```
                                  FL        FR        RL        RR       limit
compression travel               1.6       6.9       2.1       5.9     25.4 mm
min ride height                 22.4      11.6      21.5      10.8      0.0 mm
...
roll 0.98 deg (0.66 deg/g), lateral load transfer front 380 N, rear 473 N, LLTD 44.5 %F
   hand calculation: roll 0.98 deg, front 380 N, rear 473 N, LLTD 44.5 %F
PASS: every corner within the limits
```

To change the car, edit `baseline_full_car_case()` in `fullcar/fullcar.py`,
or build a case in your own script:

```python
from dataclasses import replace
from fullcar import baseline_full_car_case, evaluate_full_car, LateralParams

case = baseline_full_car_case()
case = replace(case, car=replace(case.car, front_arb=8000.0))          # N*m/rad
case = replace(case, lateral=LateralParams(acceleration=1.5 * 9.81))   # m/s^2
result = evaluate_full_car(case)
print(result.passed, result.failed, result.lltd)          # LLTD = front share
```

## Model

**Coordinates.** Body bounce `z`, roll `phi` and pitch `theta` at the CG,
four wheel hops `zu1..zu4`, plus the half car's speed and wheel spins.
Wheels are numbered as in the textbook: **1 FL, 2 FR, 3 RL, 4 RR**.
20 states:

```
y = [x, v, z, vz, phi, p, theta, q, zu1, vu1, zu2, vu2, zu3, vu3, zu4, vu4, w1, w2, w3, w4]
```

**Signs.** Same as the quarter and half car: z up, measured from the parked
static equilibrium (gravity drops out), suspension travel `zs - zu` (+ =
rebound). `theta` + = nose up, `phi` + = left side up. Lateral acceleration
`a_y` + = the car accelerates to its left (a left turn; the right tires gain
load).

**Geometry.** Corner `i` is at `x_i` (+a front, -b rear) and `y_i` (+ left)
from the CG, so the body there moves

```
zs_i = z + x_i theta + y_i phi
```

In the app the corner sprung masses come from the total weight, %F and the
unsprung masses (each axle's sprung mass split equally left / right). The
CG is where every corner carries its own sprung mass:
`a = L ms_rear / ms` and, on each axle, `y_left = t ms_right / ms_axle`.
The corner preloads then balance the body's weight exactly, as in the
quarter and half car (and as the textbook places the CG with b1..b4).

**Forces at corner i** (+ = pulls the body down, pushes the wheel up):

```
F_i     = spring_i + damper_i + arb_i            spring = wheel_rate (zs_i - zu_i)
                                                 damper = the quarter car's 4-way damper
arb     antiroll bar, roll stiffness K_arb (N m/rad at the wheels):
          arb_L = K_arb / t^2 (d_L - d_R),  arb_R = -arb_L,  d = zs - zu
          (a pure roll phi gives a moment K_arb phi)
DF_i    downforce on the body: front beta DF / 2 per wheel, rear (1 - beta) DF / 2
G_i     roll-centre (geometric) load transfer, straight into the wheels:
          m_axle a_y h_rc / t per axle, + on the inner wheel, - on the outer
tire_i  the quarter car's lift-off tire: static load - contact force
```

**Equations of motion:**

```
m   v'          = sum Fx_i - D                        (m = whole car)
ms  z''         = - sum (F_i + DF_i)
Iyy theta''     = - sum x_i (F_i + DF_i) + M_long
Ixx phi''       = - sum y_i (F_i + DF_i) + M_lat
mu_i zu_i''     =   F_i - tire_i + G_i
I_w omega_i'    =   T_i - Fx_i R_i

M_long = (ms v' + D) (h - R)                           (the half car's pitch moment)
M_lat  = a_y (ms h - ms_f h_rc,f - ms_r h_rc,r)        (body inertia about the roll axis)
```

**Longitudinal** (the half car's, per wheel): slip
`kappa_i = (omega_i R - v) / max(|v|, 1 m/s)`, tire force
`Fx = mu Fz tanh(C_kappa kappa / mu)` with `Fz` the corner's tire load, so
load transfer and bumps change the grip; drive torque `F_drive R / 4` on
every wheel; drag `0.5 rho CdA v^2`, downforce `0.5 rho ClA v^2`. Drive
modes "hold speed" (the drive cancels the drag) and "tractive force"
(constant force, negative = braking).

**Lateral** (`LateralParams`): a lateral acceleration ramped in from a start
time. This is a ride and load-transfer input: it gives roll, roll gradient
and the lateral load transfer of each axle. It is not a handling model:
there is no yaw, steering or slip angle (that is the bicycle model).

**Linear model.** `full_car_matrices(car)` gives `[m]`, `[k]`, `[c]` of the
7-DOF ride model, `q = [z, phi, theta, zu1, zu2, zu3, zu4]`, built corner by
corner (`k_i a_i a_i^T`, `a_i = d(zs_i - zu_i)/dq`). `full_car_modes(car)`
gives the 7 modes, named bounce / pitch / roll and front / rear hop
(wheels together) or tramp (wheels opposite).

**Steady cornering by hand** (`steady_state_cornering`). Per axle,
suspension roll stiffness `Ks = k_wheel t^2 / 2 + K_arb`, tire
`Kt = k_tire t^2 / 2`, axle roll `psi`:

```
body   M_lat = sum Ks (phi - psi)
axle   Kt psi = Ks (phi - psi) + G t
=>     phi = (M_lat + sum Ks G t / (Ks + Kt)) / sum Ks Kt / (Ks + Kt)
load transfer of an axle = Kt psi / t   (elastic Ks (phi - psi) / t + geometric G)
LLTD = front / (front + rear)
```

**Solver.** The half car's scheme: LSODA, the run is split wherever any of
the four tires reaches a corner of its road, at the drive start and at the
lateral ramp, so the solver can never step over a road feature.

### The textbook model

`fullcar/textbook.py` is chapter 12 of Jazar & Marzbani typed in term by
term: the matrices (12.20)-(12.31) with antiroll and antipitch bars, natural
frequencies (12.55)-(12.64), and Examples 171-174. Our `full_car_matrices`
gives exactly the chapter's `[m]`, `[k]` and `[c]` for the same car (its
pitch is + nose down, ours + nose up; nothing else differs).

One thing found while checking it: **Example 173 prints v = 10 m/s, but its
figures were made at 5 m/s.** At 5 m/s every peak and its time matches Figs
12.8-12.10 (x2 0.114 m at 0.05 s, x4 0.108 m at 0.63 s); at 10 m/s the rear
wheels would hit the bump at 0.29 s, not 0.6 s. The example here uses 5 m/s.

## Checks (`python verify_fullcar.py`)

| Check | Result |
|---|---|
| Car the same left and right, same road, independent inertias = four quarter cars | 7e-8 of peak |
| Same road both sides = two half cars (needs `--halfcar PATH/TO/HalfCar`): launch, braking, hold speed with aero | 2e-8 of peak |
| Chapter's matrices: Example 174 natural frequencies, and with Iy = 2500 | within the book's 3 decimals |
| Our `[m]`, `[k]`, `[c]` = the chapter's (also with antiroll bars) | 2e-16 |
| Examples 171 and 173: peaks of Figs 12.4 and 12.8 | match |
| Nonlinear full car with the book's car = the chapter's linear model, bump under the right wheels only | 4e-9 of peak |
| Steady cornering +1.5 g and -1.0 g with bars and roll centres = hand calculation | 2e-10 |
| Load-transfer moment = ms a_y h; bar adds exactly K_arb | exact |

## The baseline car

`baseline_full_car_case()` is SR-18 as presented in the SR-18 design reviews
(Suspension Overall PDR, Suspension Inboard DDR, Brakes DDR, Aero Overall
CDR). The docstring gives the deck and slide for every value.

| | | source |
|---|---|---|
| mass | 641.9 lb with driver, 52.3 % front | Brakes DDR calculator, Inboard DDR (ARB) |
| unsprung | 12.10 kg front, 12.35 kg rear, per corner (in-hub) | Suspension PDR, SR-18 estimate |
| wheelbase, tracks | 60.25 in; 48 in front, 47 in rear | Inboard DDR goals |
| CG height | 11.35 in (from the SR-16 CG, to be measured) | Brakes DDR, Inboard DDR (ARB) |
| springs, motion ratio | 458 / 515 lbf/in, 0.90 / 0.83 | Inboard DDR (SSB baseline, ARB) |
| tire | 8 psi: 412 lbf/in; 16 in R20; mu 1.40 | Inboard DDR (SSB); half car sheet |
| roll center heights | 1.079 in front, 1.842 in rear | Inboard DDR (kinematics) |
| ARB | rear 600 Nm/deg, no front bar (see below) | sized for the ARB's 39 % nominal LLTD |
| ride height | 1 in to the undertray, static + driver; limit 0 (scrape) | Inboard DDR |
| aero | ClA 4.01, CdA 1.38, CoNL 45.5 % front | Aero CDR, SR18_Baseline_V3_wpullrod |
| drive | AWD, 30 / 70 torque split | Inboard DDR anti-squat FBD, PDR test plan |
| brake bias | 75 % front | Brakes DDR FEA load case (others use 71 and 77 %) |

Kept from the half car's baseline (not in the reviews): damping 4650 N s/m
per axle (linear), pitch inertia Iyy 250 kg m^2, tire slip stiffness, and the
launch run (75 m at 1200 N from rest).

**Not from a deck (replace when the numbers exist):**

| Value | Used | Why |
|---|---|---|
| ARB rates | rear 600 Nm/deg, front 0 | No bar rate in the decks. 600 rear gives the ARB DDR's 39 % LLTD with rigid tires (the hand-calc method). Put in the ARB calculator's rates. |
| roll inertia Ixx | 30 kg m^2 | typical FSAE sprung-mass value |

The half car's older baseline (241.6 kg sprung, 205 / 250 lbf/in wheel
rates, ClA 4.86) is still in the code as `half_car_baseline_full_car_case()`,
because verify_fullcar.py compares the full car with the half car on the same car.

With the SR-18 values: pitch 2.8 Hz, bounce 3.7 Hz (the SSB slide gives
3.73 Hz ride at 8 psi), roll 6.3 Hz, wheel hop 17 Hz. Ride rate 195 / 191 lbf/in
(SSB minimum 182). Roll gradient 0.66 deg/g: 1.40 deg at 2.14 g, inside the
1.6 deg limit.

**Things the runs show (worth a look, not model errors):**

- **LLTD is 44.5 % front, not 39 %.** The model puts the tires (412 lbf/in at
  8 psi) in series with the springs and bar. Soft tires pull the split back
  towards 50 %. With rigid tires the same bars give 39 %. The ARB DDR saw the
  same thing ("couldn't reach 36 % LLTD with rear compliance estimates").
- The **baseline launch** lifts the front tires off the default 12.7 mm road
  bump for about 10 ms (tire air time limit 0). The half car's baseline did
  the same.
- Ideal brake bias at the grip limit (mu 1.4, 11.35 in CG) is about 79 %
  front by hand calculation. That agrees with the 75-77 % in the decks.

## Assumptions and limits

- Rigid body: no chassis torsion (warp is resisted only by the springs).
- Small angles. No product of inertia Ixy: unequal left / right corner
  masses give a CG off the centreline but no Ixy coupling (the textbook's
  model has none either).
- Lateral load as an input, not from steering: no yaw, sideslip or tire
  slip angles; the unsprung masses' own lateral load transfer is neglected.
- The roll centres are fixed points (no jacking from roll centre migration).
- The longitudinal side as in the half car, except that the drive torque
  split and brake bias are inputs (the half car splits equally): simplified tire (one mu, one slip stiffness, no load sensitivity),
  fixed aero coefficients, no anti-squat / anti-dive geometry (the DDR's
  26 % anti-squat, 20 % anti-dive are not modelled).
- Everything the quarter car assumes about each corner: linear spring, no
  bump stops, point-contact tire (rigid-wheel path for holes).

## Files

```
run_fullcar.py          start the app; with a scenario name: run it without the app
verify_fullcar.py       model checks (quarter car, half car, textbook, hand calcs)
requirements.txt
fullcar/
  fullcar.py            the model: parameters, equations of motion, simulation,
                        linear matrices and modes, steady-cornering hand calc,
                        team baseline
  fullcar_metrics.py    key numbers, pass / fail and rank metrics (all four corners)
  fullcar_parameters.py the app's inputs, sweep variables and derived values
  units.py              imperial / metric: every number shown goes through it
  fullcar_plotting.py   road sketch and response view (also saved as PNG)
  textbook.py           Jazar & Marzbani ch. 12, equation by equation
  registry.py           everything the app needs about the model (FULL_CAR)
  parameters.py, plotting.py, sweep.py
                        the half car's shared tables, plots and sweep engine
                        (plotting.py: + the green palette)
  gui/                  the half car's window, form, road editor and widgets
                        (theme.py: + the green palette), and fullcar_app.py
quartercar/             the quarter-car package the half car ships with, unmodified
```
