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

Results (3.2 mm grid, 40 mm of water, friction 0.35), `plans/throw_c.json`:

- First run, with a grip angle the real gripper could not hold: at rest upright at 5 of 5 touchdown angles from 11 to 1 deg
  short of upright; fell at 14 deg or more short and at 2 deg or more past.
- Same throw with joint 7 turned so that the fingers can hold the bottle: 1 of 5 at rest upright (7 deg short), 1 still rocking
  after 1.5 s, 3 fell. The flight itself differed (12 deg less turn at the top), so small differences grow and decide the landing.
- So the arm can land the flip, but not reliably. The throw was picked from several searches; 60 mm has not been landed.

The table is placed where the bottle comes round, after the flight is known; the robot does not aim at a fixed table yet, and
the amount of water is given to it. `runs/video/bottle-flip-clip1.mp4` (not in git) shows the 7 deg landing. The fingers'
opening is drawn; the simulation releases at once. Files: `export_scene.py`, `render.py` (Blender), `finish.py` (labels).
