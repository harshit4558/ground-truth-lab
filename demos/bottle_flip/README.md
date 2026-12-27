# Bottle flip preview (D-162)

> **KNOWN FAULT (2026-12-27): the flips and landings below are not valid physics yet.** Found while checking the video.
> 1. In free flight at 13.5 rad/s with 40 mm of water the solver loses angular momentum, which must stay constant: about 100%
>    is left after 0.3 s, then 83 / 59 / 52% at 0.4 / 0.5 / 0.6 s (3.2 mm grid; same with half the time step; 91 / 77 / 63% at
>    4.2 mm). In the filmed throw 26% is left at the end. At 3 rad/s nothing is lost in 0.6 s. The earlier check stopped
>    at 0.3 s and missed this.
> 2. About 1 s after landing the water's kinetic energy grows by itself (0.002 to 0.051 J) and it jumps up in a still bottle.
>
> **Update, same day:** fault 1 is corrected in `fluid.c`: each step restores the water's momentum and its angular momentum about its own
> mass centre, which the grid loses, as a rigid motion added before the pressure solve. Same test (40 mm, 13.5 rad/s): 97-100% kept over
> 0.6 s, was 67% (4.2 mm grid). Turned angle at 0.6 s: 341 deg (4.2 mm grid), 347 (half the time step), 333 (3.2 mm). The total size of
> the corrections is 0.5-0.7 of the angular momentum, so the splash's details still depend on the grid. Fault 2 is not corrected. Still
> water and slosh were checked again (weight exact, slosh frequency -0.7%); no throw has been redone.
>
> So every landing, and the finding that 0.1 mm of water decides the landing, must be redone after the solver is fixed. The
> water estimate comes from slow handling, where the solver matched slosh theory within 3%, but it uses the same solver for the
> bottle and for the comparison simulations, so it also has to be repeated.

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

## Feeling the water (2026-12-27)

`feel.py` lifts, tilts and shakes the bottle with the water simulated; `estimate.py` works out the water height from simulated
wrist force and torque (assumed noise: the lab's "expected" force level, 0.010 N m torque). The estimator knows the bottle's
shape, its own motion and simulations of six other heights (15, 24, 33, 48, 60, 75 mm, coarser grid); it is not given the height
or the empty bottle's weight. One bottle was tested (40 mm). After lifting / tilting / shaking, 60 repeats with new noise
and empty weights: typical error 4.2 / 1.3 / 0.9 mm; the 95% range held the truth in 93 / 95 / 97% of repeats.

Same throw, same fixed table (`same_table.py`): landed at 40 and 42 mm; missed the table at 25, 38 and 39.9 mm; fell at 55 mm.
At 39.9, 40 and 40.1 mm the release is almost the same, but the turn after 0.85 s is +84, -5 and +36 deg. So the landing is
decided by details of the splash (or of its numerical solution) that a 1 mm estimate cannot resolve, and the estimate does
NOT explain the landing. A throw that keeps landing over a range of water heights is still to be found.

`story.py` joins reach, handling and throw in one take, `render.py` draws it, `compose.py` adds the readings and the estimate.

## A throw that depends on the water (2026-12-27, corrected water)

`recipe.py` changes one planned throw by the water height. Everything on a 3.2 mm grid, 26 g bottle, table at 1.28 m; one simulated
flip per case; "landed" = at rest upright 1.2 s after touchdown. Pass mark each time: all 4 with the right guess and at least 7 of
8 with a guess 1 mm off.

- Version 1: 1 of 4 test flips landed (no pass mark was set).
- Version 2 (37-43 mm): right guess 4 of 4, 1 mm off 6 of 8. **Missed the pass mark.**
- Version 3 (40-44 mm): right guess 4 of 4, 1 mm off 6 of 8. **Missed the pass mark.** Both falls: guess 1 mm too high (43.25 for 42.25,
  44 for 43). Bottles of 44, 44.5 and 45 mm thrown with the 40 mm throw all fell (3 of 3).

Limits: these tests only fixed the table's height, not its place; the landing spot moves by about 20 cm between 40 and 44 mm. The grip
angle in `throw_a.json` is 10 deg off what the fingers can hold; `throw_d.json` has the same bottle motion with a holdable grip.

Turning joint 1 (the arm's base) moves the landing spot without changing the flip: the spots for 40-44 mm lie 0.45-0.50 m from the
base, so one table can serve them all (not simulated together yet; the arm's distance to the table is still to be checked).

**Feeling the water, repeated with the corrected water** (four bottles: 40.4, 41.3, 42.2, 43.6 mm; the robot knows neither the water nor
the empty bottle's weight; 25-40 noisy repeats each):
- Reference simulations on the coarse 4.2 mm grid: typical error 1.2-1.8 mm. On the same 3.2 mm grid as the test bottle, every 2 mm of
  water: 0.6-1.2 mm, empty bottle 3-5 g. The 95% range held the truth in 45-95% of repeats, so it is too confident for some bottles.
- Without sensor noise the tilt alone gives the water within 0.15 mm (0.24 mm with other noise settings), but adding the shake moves
  the answer by up to 1 mm: the splash differs between simulations. Next: more tilting, no use of the shake.
- With four times as many readings of the same motion, by the end of the tilt: 0.5-0.6 mm (estimate, not simulated as a longer motion).
- The test bottle and the references come from the same simulator, so a real robot would do worse.

**Longer tilting (both ways, twice; the shake is not used):** four new bottles (40, 41, 43, 44.3 mm), references every 3.5 mm, water and
empty weight (16-40 g) both unknown, 40 noisy repeats each: water within 0.3-0.35 mm (typical error; all 160 within 1 mm), empty
bottle within 1.2-1.4 g, the 95% range held the truth in 92-100%. Same simulator for bottle and references, so a best case.

**The empty bottle's weight matters as much as the water.** The recipe for a 26 g bottle, thrown with a 20 g or 32 g bottle (40 and 42 mm of
water): 0 of 4 landed; touchdown 10-13 deg short with 20 g, 14-16 deg past with 32 g. So the recipe has to use both.

## The landing contact is not right yet (2026-12-27, evening)

New goal: a low flip that starts and lands on the same table (`plan_low.py`, `plans/low_a.json`: table 0.28 m, mass centre rises about
0.9 m, half of the motor torque). In a sweep of 35 low flips (5 fillings, 7 wrist angles, 3 table heights, stiff contact below) landings were scattered:
bottles 1-2 deg from upright fell, one 21 deg short stayed up. Cause: the contact between bottle and table, not the throw.

- Every landing reported above used 1e5 N/m at each of the 24 rim points, 2.4e6 N/m in total. Patent tests of 500 ml PET bottles give
  324 N at 2.9 mm and 396 N at 2.3 mm: 1.1-1.7e5 N/m, so the simulated bottle was 14-21 times too stiff.
- With 5e3 N/m per point and 4 N s/m a third-full bottle dropped with a 2 deg lean from only 5 cm still topples. The same drop with
  the water frozen solid (separate code, same contact law) topples too, so the water solver is not the cause: the first edge to
  touch throws the bottle back up and leaves it turning at 7-8 rad/s before the other edge arrives.
- Stiffness from pressing on the whole bottle says little about one edge of the base. This needs a measurement on a real bottle
  (how often it stays up when dropped with a small lean, and how high it bounces). **Until then no landing here, including the
  clip `runs/video/bottle-flip-landed.mp4`, should be shown as realistic.** Flights are not affected.
- `pebbles.py` has its own assumed contact values and needs the same check.

### Contact matched to filmed flips (2026-12-27, night)

- Source: arXiv 2502.12946 (over 200 filmed flips, 400 frames/s): at 0.3-0.33 full the lowest point keeps about 0.2 of its speed
  (fig. 5a); flips that stood touched down from about 33 deg short to 2 deg past upright (fig. 5b, read off the plot).
- Rule fixed before running: damping is chosen only from that bounce ratio; landing angles are the test. Result: 5e3 N/m and
  18 N s/m per point, now the default in `bottle.py`. The spring value comes from the press tests above; friction is still assumed.
- Test (`runs/bottle_flip/scripts/real_match.py`, 55 mm water, 2.5 m/s down, 0.5 m/s sideways, 7 rad/s): stands at -20, -10 and
  0 deg; falls at -45, -33, -28, +5, +12, +20, +30. Real bottles also stand at -28 (public video) and about -33, so the match is partial and
  the simulated bottle is harder to land there. Water starts level in this test, not spread out as after a real flip. The -20 deg
  case was also the one used to choose the damping.
- Low throw `low_a`, 3.2 mm grid, tables 0.27/0.28/0.29 m: 50 mm water landed 9 of 9 (wrist -2, 0, +2). 115 mm landed 2 of 3 at
  wrist +4 (the third was still rocking at 5 deg) and 0 of 9 at 0, +6 and +8: too narrow. Swapped: the 115 mm bottle fell 3 of 3 with
  wrist 0; the 50 mm bottle landed 1 of 3 with wrist +6.
- `pebbles.py` now uses the same force law per point (small time step on the table). No filmed pebble flips were found to check it.
- `bottle-flip-landed.mp4` still uses the old contact and should not be shown.

### Paused here (2026-12-27, owner's request)

Same low throw `low_a`, changed only by wrist (degrees added to joint 7) and speed factor; tables 0.27/0.28/0.29 m, 3.2 mm water grid.
Landed out of 3 tables, for one throw per bottle:

| bottle | wrist 0, speed 1.0 (A) | wrist +24, speed 1.0 (B) | wrist +20, speed 0.84 (C) |
|---|---|---|---|
| A: water 50 mm, 31 % of the volume | 3 | 0 (48 deg too far, landing not run) | 0 |
| B: 200 pebbles, 74 mm pile | 1 (20 deg short, looks lucky) | 3 | 0 |
| C: water 120 mm, 74 % | 0 | 0 (57 deg too far, landing not run) | 3 |

- Margins: A 9 of 9 for wrist -2..+2; B 9 of 9 for wrist 18..30 (12 and 36 fall). **C's margin is not known**: its check (wrist
  16, 18, 22, 24; speed 0.83, 0.85) was stopped by the pause: `runs/bottle_flip/marginC/in.list`, `one.sh`.
- C at speed 0.92 was too sensitive (wrist +12 landed, +8 and +16 fell) and A landed with nearly the same throw: not used.
- `pebbles.py`: the first table of each run used stale positions (false kick); fixed, results above are from after the fix.
- Next: C's margin; bottle D (own shape, held at the base, lands on the cap); redo `feel.py` for this throw and table; tell pebbles
  from water by feel; estimate -> throw as one sequence, also on fill levels not used before; one long table; stills for approval.
