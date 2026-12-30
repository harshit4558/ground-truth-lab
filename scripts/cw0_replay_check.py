"""P0-CW4, step 0: does our set-up reproduce the released friction Development clips? Positions and pictures."""

import json
import sys
from io import BytesIO
from pathlib import Path

import lance
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cw0_pusht import World, as_released  # noqa: E402

CW = Path(__file__).resolve().parents[1] / "runs/contextworld"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
d = lance.dataset(str(CW / "data/components/pusht-contact-friction/development"))
cols = ["episode_idx", "step_idx", "physics_state", "action", "hidden_contact_friction", "goal_state"]
t = d.to_table(columns=cols).to_pydict()
o = np.lexsort((np.array(t["step_idx"]), np.array(t["episode_idx"]))).reshape(-1, 20)
o = o[np.linspace(0, len(o) - 1, n).astype(int)]
P, A, F, G = (np.array(t[c], float) for c in ("physics_state", "action", "hidden_contact_friction", "goal_state"))
w, other = World("T"), World("T")
gap, pix, shown = [], [], []
for rows in o:
    w.set_friction(F[rows[0]].item())
    p = P[rows[0]]
    w.install(p[0:2], p[6:8], p[10], p[2:4])
    out = []
    for k, r in enumerate(rows):
        s = w.state()
        out.append(max(np.abs(s[:2] - P[r][:2]).max(), np.abs(s[4:6] - P[r][6:8]).max(), 50 * abs(s[8] - P[r][10])))
        if k in (0, 5, 10, 15) and len(pix) < 80:
            real = np.asarray(Image.open(BytesIO(d.take([int(r)], columns=["pixels"])["pixels"][0].as_py())))
            pix.append(float((np.abs(real.astype(int) - as_released(w.render(G[r][2:5]))).max(-1) > 2).mean()))
        if k in (0, 5, 10, 15) and len(shown) < 200:
            now = (s[:2], s[4:6], s[8], G[r][2:5])
            shown.append((now, w.render(G[r][2:5]), other.draw(*now)))
        w.step(A[r])
    gap.append(out)
gap = np.array(gap)
# A picture must depend only on the state: the same from the live simulator, from a stored state, and in any order.
wrong = sum(bool((live != stored).any()) for _, live, stored in shown)
wrong += sum(bool((other.draw(*now) != live).any()) for now, live, _ in shown[::-1])
res = {
    "clips": len(o),
    "median_worst_gap_px512": float(np.median(gap.max(1))),
    "share_clips_within_0.01": float((gap.max(1) < 0.01).mean()),
    "worst_gap_by_step": np.round(gap.max(0), 4).tolist(),
    "pictures": len(pix),
    "pictures_identical": float(np.mean(np.array(pix) == 0)),
    "worst_share_of_different_pixels": max(pix),
    "own_pictures_checked": 2 * len(shown),
    "own_pictures_that_depend_on_drawing_order": wrong,
}
print(json.dumps(res, indent=1))
(CW / "cw0").mkdir(parents=True, exist_ok=True)
(CW / "cw0/replay_check.json").write_text(json.dumps(res))
