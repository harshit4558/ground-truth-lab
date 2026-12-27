# Same outside, different inside: a robot flips two bowling pins

Two toy pins (20 cm, 300 g, 5 cm base) look and weigh the same. A 200 g steel weight sits low in pin A (balance point 6 cm above the
base) and higher in pin B (9 cm). A simulated Franka FR3 feels each pin, plans a throw for what it felt, and flips it so that it lands
standing on a target 67 cm from the arm. A demonstration (exploratory, 2026-12-27), not a pre-registered study.

**No learned world model is used.** The robot plans in a physics simulator (MuJoCo), the same one the throws are then run in, so model
error is not tested. Nothing here uses the faulty water solver in `../bottle_flip`.

## Results

Feeling (`feel.py`): lift, tilt both ways, shake; wrist force and torque with assumed noise (0.2 N, 0.010 N m, constant offsets). The
estimator knows the outside and its own motion, not the weight, balance point or inertia. 40 repeats per pin: typical error about 0.5 mm.
In the video the pins are felt as 60.7 mm (true 60) and 90.4 mm (true 90).

Throwing (`sim.py`, round 20 cm tabletop, 200 throws each with random errors not used in tuning; throws planned from the felt values):

| | pin A | pin B |
|---|---|---|
| throw planned for A | 145/200 stand | 0/200 |
| throw planned for B | 7/200 | 144/200 |

An earlier set of 200 on an endless table gave 134, 138, 10 and 0. The video shows the throws without random errors; all three
outcomes (A stands, B falls with A's throw, B stands with its own) are what those runs gave.

## Limits

- Assumed, not measured: friction 0.5 +- 0.05, bounce about 0.25, rolling resistance 0.5 mm, and the random errors (release time 2 ms,
  joints 0.0015 rad, grip height 1 mm). Other values change the rates.
- The grip is rigid and opens at once; the fingers' opening is drawn. Contact between the leaving pin and the fingers is not simulated.
- Reaching and carrying are planned motions; feeling, throwing, flight and landing are simulated. Motors stay below 40% of their limits.
- Checks: 99.99% of the angular momentum is kept in flight; the fast check used for tuning gave the full simulation's verdict in 30 of 30.

Files: `pin.py`, `land_map.py`, `plan.py` (search), `refine.py` (tuning on landings), `feel.py`, `sim.py`, `story.py`, `texture.py`,
`render.py` (Blender), `compose.py` (layout). Arm limits and models come from `../bottle_flip`.
