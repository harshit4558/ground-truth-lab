# Same outside, different inside: a robot flips two bowling pins

Two toy pins (20 cm, 300 g, 5 cm base) look and weigh the same. A 200 g steel weight sits low in pin A (balance point 6 cm above the
base) and higher in pin B (9 cm). A simulated Franka FR3 feels each pin, plans a throw for what it felt, and flips it so that it lands
standing on a target 67 cm from the arm. A demonstration (exploratory, 2026-12-27), not a pre-registered study.

**No learned world model is used.** The robot plans in a physics simulator (MuJoCo), the same one the throws are then run in, so model
error is not tested. Nothing here uses the faulty water solver in `../bottle_flip`.

## Version 3 (2026-12-27): a straight throw, seen from the side

Version 2 let go to the side of the target and the hand flew on with the pin for up to 39 cm. Now only joints 2, 4 and 6 (shoulder,
elbow, wrist) move, in the vertical plane through the base and the target (`line.py`, then `refine.py`, `away.py`). The hand lets
go 46.2 cm (A) and 48.4 cm (B) from the target's centre, which is 1 m from the base (the tuning aimed for 50 cm), and then moves on
towards it by 2.3 / 3.7 cm; it also rises about 30 cm. In the air the pins turn 252 / 222 degrees and their balance points travel
40 / 45 cm. Throws: `plans/line_a.json`, `plans/line_b.json`. 200 throws each, solid fingers, errors not used in tuning:

| | pin A | pin B |
|---|---|---|
| throw planned for A | 108/200 stand (54%) | 0/200 |
| throw planned for B | 1/200 (0.5%) | 122/200 (61%) |

`sensitivity.py`, of 40 (A / B; uncertain by about 15 points): bounce setting 0, 0.1, 0.2, 0.3: 29/29, 23/27, 10/15, 4/3; friction 0.35,
0.65: 23/26, 24/27; finger speed 0.05 m/s: 1/27, 0.1 to 0.3 m/s: 23/27; let go 5 ms early 1/1, 5 ms late 32/26; half the time step
22/25; balance point 3 mm lower 7/10, higher 21/17. So at the real Franka hand's listed finger speed (0.05 m/s) throw A fails.

Independent review (fresh reviewer, files only): repeated the rates (57/100, 62/100, swapped 0/100, 1/100), limits (torque at most
85%, speed 88%), clearances, gravity, spin and rest. Not met or not modelled: jerk and torque-rate limits (joint 6 acceleration jumps
by 19 rad/s2 at the release). Text errors it found, all corrected in `compose.py`: "about 50 cm" (now measured per throw), "5 ms early or
late" (only early is true), old rates, replays that started after the swing or stopped while pin B still rocked.

## Version 2 (2026-12-27): the pin flies across a gap

The target is 1 m from the arm's base and 20 cm high; the fingers let go about 50 cm (horizontally) from its centre. The planner was
given both distances, chosen after a short scan (gaps 40-60 cm, distances 0.65-1.0 m) as the ones that suited both pins. The pin's
balance point travels 43 cm (A) and 48 cm (B) in the air, turning 227 and 208 degrees: more than a half-turn, not a full flip.
Throws: `plans/far_a.json`, `plans/far_b.json`. 200 throws each, solid fingers, errors not used in tuning (release time 2 ms, one
standard deviation, and the others listed under Limits):

| | pin A | pin B |
|---|---|---|
| throw planned for A | 134/200 stand (67%) | 0/200 |
| throw planned for B | 0/200 | 120/200 (60%) |

How often each throw works on its own pin when one assumption changes (`sensitivity.py`, 40 throws each, uncertain by about 15 points):

| changed | A | B |
|---|---|---|
| bounce setting 0 / 0.1 / 0.2 / 0.3 | 32 / 25 / 14 / 9 | 24 / 17 / 12 / 5 |
| friction 0.35 / 0.65 | 17 / 26 | 17 / 17 |
| each finger opens at 0.05 / 0.1 / 0.2 / 0.3 m/s | 25 / 25 / 25 / 25 | 17 / 17 / 17 / 17 |
| release 5 ms early / late | 3 / 17 | 3 / 4 |
| half the time step | 25 | 17 |
| true balance point 3 mm lower / higher | 8 / 23 | 11 / 25 |

Finger speed does not matter in this model because the pin leaves along the fingers. But the grip is assumed to vanish in an instant;
drag from rubber pads and the real gripper's delay are not modelled. Release timing is the weak point: without other errors A stands
only from 2 ms early to 2 ms late, B from 2 ms early to on time. A feeling error of 3 mm, realistic for a real sensor, costs many landings.

In all filmed motion: torque at most 82% of the limit (hand included), speed 97%, acceleration 9.5 of 10 rad/s2. At release the
acceleration jumps by 12 rad/s2 and the torque by up to 31 N m (torque-rate limits are not met). Tuning and `away.py` use only the felt balance
points; the landing maps that guide the first search were made at the true ones.

**Independent review of version 2** (fresh reviewer): reproduced the table on other seeds (own throws 191/300 and 181/300, swapped 0/150
twice), found the filmed motion, clearances, release and time step sound, and asked for no new frames. Corrected on its advice: the
gripper sentence, the claim that the distances were fixed before any planning, one-sided wording on timing, and the drawn attempts (they
were not aimed at the target one by one, so good throws were shown red). Swapped-pin runs at true values were not used for tuning. **Everything below describes version 1** (commit 676fbea,
target 67 cm from the arm, throws `plans/throw_a.json` and `throw_b.json`).

## Results

Feeling (`feel.py`): lift, tilt both ways, shake; wrist force and torque with assumed noise (0.2 N, 0.010 N m, constant offsets). The
estimator knows the outside and its own motion, not the weight, balance point or inertia. 40 repeats per pin: typical error about 0.5 mm.
In the video the pins are felt as 60.7 mm (true 60) and 90.5 mm (true 90); the throws were planned for 60.7 and 90.4 mm.
This is a best case: the first review measured 2-3 mm errors with a 3% torque scale error, sensor drift or a 2 mm grip error.

The simulated readings come from the same equations the estimator fits, with the arm's motion known exactly and the hand's own weight
removed, so this shows consistency, not robustness. The noise level assumes a separate force sensor at the wrist.

**What the robot is told:** how the pins are built (300 g in total, a 200 g steel weight of known size on the axis). It feels only where
the weight sits; the inertia used for planning follows from that. The inertia it feels directly is about 25-30% too low and is not used.

Throwing (`trials.py`, solid fingers, round 20 cm tabletop, 200 throws each, random errors not used in tuning):

| | pin A | pin B |
|---|---|---|
| throw planned for A | 139/200 stand (70%) | 0/200 |
| throw planned for B | 0/200 | 178/200 (89%) |

The second review repeated the table on other seeds: own throws 342/500 (A) and 179/200 (B), swapped 0/200 and 0/200.
No pin touched a finger after the first 10 ms. Landings are 0.4-0.6 cm from the target centre on average.
The video shows these throws without random errors; A stands, B falls with A's throw, B stands with its own.

How the rates change (own throw on own pin):

| changed (bounce: 200 throws at 0.1, 60 at the others; rows of 40 are uncertain by about 15 points) | A | B |
|---|---|---|
| bounce setting 0 / 0.1 / 0.2 / 0.3 (measured rebound about 0.15 / 0.25 / 0.33 / 0.40) | 83 / 70 / 45 / 17% | 88 / 89 / 85 / 70% |
| each finger opens at 0.05 / 0.1 / 0.2 / 0.3 m/s (of 40) | 0 / 26 / 26 / 26 | 0 / 33 / 33 / 33 |
| release 5 ms early / late (of 40) | 24 / 2 | 3 / 27 |
| half the time step (of 40) | 24 | 33 |
| true balance point 3 mm lower / higher (of 40) | 27 / 28 | 18 / 30 |

## Limits

- Assumed, not measured: friction 0.5 +- 0.05, bounce setting 0.1 +- 0.05, rolling resistance 0.5 mm, and the random errors (release
  time 2 ms, joints 0.0015 rad, grip height 1 mm).
- The gripper is idealised: rigid grip, then each finger opens at 0.3 m/s. A Panda-era data sheet (2018) gives 0.05 m/s for the Franka
  hand, and at that speed **both throws fail**. The pin turning between the fingers before release is not modelled.
- Planning is offline and takes minutes. Position, speed, acceleration and torque limits hold in all filmed motion (torque at most 60%,
  second review). Jerk and torque-rate limits are not met: acceleration jumps by up to 17 rad/s2 and torque by up to 31 N m at release.
  The torque check inside `away.py` leaves out the hand's mass.
- The random errors assume that the average bounce and friction are known exactly. Pin A's throw is the fragile one.
- The pin turns by about 180 degrees in free flight (182 A, 187 B); the arm does the rest. It is a half-turn, not a full flip.
- Reaching and carrying are planned motions; feeling, throwing, flight and landing are simulated. After release the arm follows its
  planned path exactly; the pin can bounce off the fingers but does not push the arm.
- The green and red paths in the video are 14 throws the tuner really tried, picked at random, shown before the final small aim change.

## Target and planning

The target (67 cm from the arm, 53 degrees) is fixed in `sim.py`. `plan.py` started from random throws with the felt balance points;
the landing maps it uses as a guide were made at the true 60 and 90 mm,
with the earlier contact model. `refine.py` tunes on landings with random errors (seeds
10,000-10,099), `away.py` turns the throw to the target and picks the arm's motion after release so that it
clears the flight of both pins at their true balance points (this does not change the pin's path), `trials.py` tests on seeds from 70,000.

## Review record (2026-12-27)

A first independent review of an earlier version reproduced its table and found the physics sound, but found these faults:

- Pin B passed through a finger after release. Fixed: fingers are solid in `sim.py`, and `away.py` keeps the hand clear.
- The target was computed from the landings, although the video said it was chosen first. Fixed: it is now fixed before planning.
- The drawn "tried" throws were random changes, not real candidates. Fixed.
- Dependence on bounce, finger speed and sensor errors was missing. Added above; the video names the idealised gripper and
  sensor, the finger speed, and the assumed bounce and friction.

While fixing these, a further fault was found: MuJoCo's disc-on-disc contact was unreliable for nearly flat landings on the round
tabletop. The base edge is now 48 small balls: same verdict on round table and endless plane in 400 of 400 drops, and 390 of 400
against the former solid base on the plane. Older tables in the git history used the earlier models.

A second independent review (fresh reviewer, final version) reproduced the table, found limits, clearances, release, contact model and
continuity of the filmed motion sound, and asked for no new frames. It asked for these text changes, all made: say that the throws fail
at the real hand's speed, say what the robot is told about the pins, correct the torque figure (55% was wrong), rename the plotted
torque, call the drawn paths final adjustments, and disclose the use of true values in `away.py`. Left as is: the drawn neck overlaps
the drawn fingers by up to 1 mm while held.

Files: `pin.py`, `land_map.py`, `plan.py` (search), `refine.py` (tuning), `away.py`, `feel.py`, `sim.py`, `trials.py`, `sensitivity.py`,
`story.py`, `texture.py`, `render.py` (Blender), `compose.py` (layout). Arm limits and models come from `../bottle_flip`.
