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

First result (4.2 mm grid): `plans/throw_a.json` with 45 mm of water landed on a table 0.68 m above the robot's base, and fell
on three other table heights. With 60 mm of water it fell on the four heights that finished. Not yet repeated on a finer grid.
