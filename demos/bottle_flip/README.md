# Bottle flip preview (D-162)

A simulated Franka FR3 swings, releases and lands a bottle of water. This is a preview for a video, not Phase 0 evidence,
and no learned world model is involved.

- `fluid.c`, `bottle.py`: free-surface water on a grid (Navier-Stokes, no particles), solved together with the bottle.
  `check_fluid.py`: known-answer checks (still water, slosh frequency, momentum in free fall).
- `plan_throw.py`: throw search inside Franka's published joint limits (90% of joint speed, hand at most 2.85 m/s).
- `throw.py`: arm driven by motor torques, water pushing back on the hand, release, flight, landing.
- `models/` (not in git): `franka_fr3_v2` from google-deepmind/mujoco_menagerie, commit 0b8773ab, Apache-2.0.

Simplified: rigid grip that opens instantly; free-slip walls; no surface tension or air; assumed contact stiffness,
damping and friction. The bottle can pass through the arm after release (not checked yet).

Result (3.2 mm grid, 40 mm of water, friction 0.35): `plans/throw_c.json` landed and came to rest at five of five touchdown
angles from 11 deg short to 1 deg short of upright (table 0.39 to 0.76 m above the robot's base). It fell at 14 deg or more
short and at 2 deg or more past. It was chosen from several searches; similar throws fell at every angle tested, and 60 mm of
water has not been landed. An earlier coarse-grid landing (`plans/throw_a.json`) did not survive a repeat.
