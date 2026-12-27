"""The throw as a function of the water height: start from one planned throw, change swing speed and wrist angle.

Version 2 (2026-12-27). Version 1 landed 1 of 4 test flips: it aimed at the edge of the landing range. This one aims for
touchdown about 4 deg past upright, also when the guess is 1 mm off; fitted to touchdown angles measured at whole
millimetres from 36 to 44 (3.2 mm grid, 26 g bottle, table at 1.28 m).
Test fixed before running: guesses 37.5, 38.5, 40.5, 42.5 mm, true height 1 mm less, equal, 1 mm more (12 flips).
Pass: all 4 with the right guess and at least 7 of the 8 others at rest upright.
python recipe.py TRUE_MM GUESS_MM GRID_MM OUT.txt   throws a bottle holding TRUE_MM with the recipe for GUESS_MM"""

import json
import sys
from pathlib import Path

import numpy as np

TABLE = 1.28
WATER = [37, 38, 39, 40, 41, 42, 43]  # mm
SPEED = [0.953, 0.958, 1.0, 1.0, 1.0, 1.0, 1.0]  # share of the planned joint speeds
WRIST = [0.0, 0.0, 0.0, 0.0, 3.0, 6.0, 8.0]  # degrees added to joint 7 at release


def throw_for(water):
    if not WATER[0] <= water <= WATER[-1]:
        raise ValueError(f"no recipe for {water} mm of water")
    x = np.array(json.loads((Path(__file__).parent / "plans/throw_a.json").read_text())["x"])
    x[7:14] *= np.interp(water, WATER, SPEED)
    x[6] += np.radians(np.interp(water, WATER, WRIST))
    return x


if __name__ == "__main__":
    import throw as T

    true, guess, h = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]) / 1e3
    th = T.Throw(throw_for(guess), true / 1e3, h)
    th.swing()
    out = f"water {true:g} mm, thrown for {guess:g} mm: "
    hit = T.touchdowns(th, [TABLE])
    if hit:
        a, s = hit[TABLE]
        r = T.land((true / 1e3, h, s, float(th.b.volume0), 1.2, False))
        out += f"{a - 360:+.1f} deg, end tilt {r['end_tilt']:.1f}, spin {r['end_spin']:.1f}, "
        out += f"torque {100 * th.peak.max():.0f}%, {'LANDED' if r['landed'] else 'not landed'}"
    else:
        out += "never reached the table"
    Path(sys.argv[4]).write_text(out + "\n")
