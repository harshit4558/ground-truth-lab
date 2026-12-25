"""E0c-0 re-analysis (deviation 2, `joint_screen.md` §1.11): the frozen integrity checks compared pair members as
indices against frozen files that store them as names. This script imports the frozen study module unchanged,
replaces only the member comparison (index → name), and re-runs the analysis on the saved raw results.

Run from the repo root:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_joint_screen_reanalyse.py
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path

import p0_joint_screen as SC

_norm_orig = SC._norm


def _members_as_names(x, names):
    if isinstance(x, dict) and "members" in x and x["members"] and isinstance(x["members"][0], int):
        return {**x, "members": [names[k] for k in x["members"]]}
    return x


def _patched_s_integrity(res):
    res2 = []
    for r in res:
        r2 = dict(r)
        for m in ("default", "robust"):
            x = dict(r[m])
            if r["draw"] == "orig":  # frozen E0b-T and E0b-G store member names; E0b-J (g3) stores indices
                x["pair8"] = [_members_as_names(p, r["names"]) for p in x["pair8"]]
            r2[m] = x
        res2.append(r2)
    return _orig_s_integrity(res2)


def _patched_part_e(eres, sres):
    eres2 = []
    for r in eres:
        r2 = dict(r)
        r2["pair8"] = [_members_as_names(p, r["names"]) for p in r["pair8"]]  # frozen v2/M12 store names
        eres2.append(r2)
    return _orig_part_e(eres2, sres)


_orig_s_integrity, _orig_part_e = SC.s_integrity, SC.part_e


def main():
    SC.check_freeze()
    pre_sha = hashlib.sha256(SC.prereg_text().encode()).hexdigest()
    parts = {n: pickle.loads((SC.WORK / f"part_{n}.pkl").read_bytes()) for n in ("S", "K", "E")}
    frozen_sha = hashlib.sha256(Path(SC.__file__).read_bytes()).hexdigest()
    for p in parts.values():
        assert p["prereg_sha"] == pre_sha and p["script_sha"] == frozen_sha
    k = SC.part_k(parts["K"]["res"])
    s_int = _patched_s_integrity(parts["S"]["res"])
    s = SC.part_s(parts["S"]["res"])
    e = _patched_part_e(parts["E"]["res"], parts["S"]["res"])
    o = SC.outcome(k, s_int, s, e)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": 0.0, "study": True, "prereg_sha": pre_sha,
            "script_sha": frozen_sha, "reanalysis": "deviation 2: member names in integrity checks",
            "reanalysis_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **o}  # fmt: skip
    SC.check_freeze()
    (SC.OUT / "joint_screen_results.json").write_text(
        json.dumps({"meta": meta, "K": k, "S_integrity": s_int, "S": s, "E": e}, indent=1, default=float)
    )
    md = SC.write_md(o, k, s_int, s, e, meta).replace(
        "(wall clock 0.0 min)", "(re-analysis of the 14:28 run, deviation 2)"
    )
    (SC.OUT / "joint_screen_results.md").write_text(md)
    print(o, len(s_int), len(e["integrity_mismatch"]))


if __name__ == "__main__":
    main()
