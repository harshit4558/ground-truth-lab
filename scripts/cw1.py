"""Stages CW1 and CW2 on the GPU machine. Rules: reports/cw/prereg_cw1_cw2.md. Nothing here opens a Test split.

usage: python scripts/cw1.py WORK COMMAND [options]      (in the ContextWorld environment)

  prepare   --root CONTEXTWORLD_DATA --h5 PUSHT.h5   build the stores (pictures, commands, held-out marks)
  eye       --seed 1                                 train one eye, then encode every picture with it
  eye-test                                           clue and place tests: raw pictures first, then the three eyes
  train     --task T --version B --seed 1 --lr X     one predictor (needs a passed eye test)
  search                                             four learning rates, version A on friction, seed 1
  score     --task T --version B --seed 1 --root R   Development (official scorer and our count) and the harder sets
  confidence --version D --base B                    the confidence test, friction
  compare   --version B --base B0                    CW2: is a part shown to help?
  report    --task T                                 table of all scored runs, and the CW1 decision for friction
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from gt.cw import data, readout, score, train  # noqa: E402
from gt.cw.model import Config  # noqa: E402

TASKS = {"friction": "pusht-contact-friction", "damping": "pusht-motion-damping"}
OFFICIAL = {"friction": "contact_friction", "damping": "motion_damping"}
SEEDS, RATES = (1, 2, 3), (5e-5, 1e-4, 3e-4, 1e-3)
STRONGER = 3  # how often the eye-test readout may be made stronger on the raw pictures
HARDER = ("exam_same", "exam_direction", "exam_strength", "exam_contact", "history", "friction", "all")


class Work:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def store(self, name: str) -> data.Store:
        return data.Store(self.folder / "stores" / name)

    def training(self) -> list[data.Store]:
        """The eye sees both tasks. Its ContextWorld half is drawn evenly from friction and damping."""
        return [self.store("friction"), self.store("damping"), self.store("original"), self.store("original")]

    def eye(self, seed: int) -> Path:
        return self.folder / f"eyes/s{seed}/eye.pt"

    def grids(self, seed: int, name: str) -> Path:
        return self.folder / f"grids/s{seed}_{name}.npy"

    def run(self, task: str, version: str, seed: int, tag: str = "short") -> Path:
        """tag: the recipe. "short", "short-halved" (the one repeat at half the learning rate) or "long"."""
        return self.folder / f"runs/{tag}/{task}_{version}_s{seed}"

    def read(self, name: str) -> dict:
        return json.loads((self.folder / name).read_text())

    def write(self, name: str, value: dict) -> None:
        file = self.folder / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(value, indent=1))


def cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("training runs only on the approved GPU machine")
    torch.backends.cuda.matmul.allow_tf32 = True
    return torch.device("cuda")


def scoring_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"  # scoring trains nothing, so it may run anywhere


def status(run: Path) -> dict | None:
    file = run / "status.json"
    return json.loads(file.read_text()) if file.exists() else None


def prepare(w: Work, a) -> None:
    """Stores that are complete are kept, so this can be run again after an interruption."""
    stores = w.folder / "stores"
    for name, task in TASKS.items():
        for split, folder in (("training", name), ("development", f"{name}_dev")):
            if not (stores / folder).exists():
                data.prepare_contextworld(a.root, task, split, stores / folder)
    if not (stores / "original").exists():
        data.prepare_original(a.h5, stores / "original", a.workers)


def eye(w: Work, a) -> None:
    device, folder = cuda(), w.eye(a.seed).parent
    if not w.eye(a.seed).exists() and (status(folder) or {}).get("status") != "failed":
        print(train.train_eye(w.training(), folder, a.seed, device), flush=True)
    if (status(folder) or {}).get("status") == "failed":
        raise SystemExit("this eye failed, which counts as a failed eye test: run eye-test to record it")
    ready = train.load_eye(w.eye(a.seed), device)
    (w.folder / "grids").mkdir(exist_ok=True)
    for name in ("friction", "damping", "original"):
        if not w.grids(a.seed, name).exists():
            data.encode_store(ready, w.store(name), w.grids(a.seed, name), device)


def predict(model, x: torch.Tensor, layout, device: torch.device, batch: int = 128) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([model(layout(x[s : s + batch].to(device))).float().cpu() for s in range(0, len(x), batch)])


def _eye_test(w: Work, seed: int | None, device: torch.device, a) -> dict:
    """One full test. seed None = the raw pictures. The readout, its steps and its limits are the same for all."""
    clue, place = {}, {}
    # Raw pictures stay small in memory (8-bit) and change layout only on the GPU, one batch at a time.
    cells = readout.raw_cells if seed is None else torch.Tensor.float

    def history(x: torch.Tensor) -> torch.Tensor:
        return cells(x.flatten(0, 1)).unflatten(0, (len(x), 3)).flatten(1, 2)

    for name in TASKS:
        store = w.store(name)
        held, lab = store.clips(held=True), store.labels()
        numbers = store.windows[held]
        if seed is None:
            with ThreadPoolExecutor(8) as pool:
                x = store.pictures(numbers.ravel(), pool)
        else:
            x = torch.from_numpy(np.load(w.grids(seed, name), mmap_mode="r")[numbers.ravel()])
        channels = 192 if seed is None else x.shape[1]
        clips = x.unflatten(0, (len(held), 4))[:, :3]
        fitting = readout.split_scenes(lab["scene"][held])

        one, two = np.flatnonzero(fitting), np.flatnonzero(~fitting)
        y = torch.from_numpy((lab["hidden"][held] == lab["hidden"][held].max()).astype(np.float32))
        torch.manual_seed(0)
        m = readout.ClueReadout(3 * channels, a.width)
        readout.fit(m, lambda k, c=clips, y=y, i=one: (history(c[i[k]].to(device)), y[i[k]].to(device)), len(one),
                    torch.nn.functional.binary_cross_entropy_with_logits, device, a.steps, 0)  # fmt: skip
        out = predict(m, clips[two], history, device)
        clue[name] = float(((out > 0) == (y[two] > 0.5)).float().mean())

        one, two = (np.flatnonzero(np.repeat(part, 4)) for part in (fitting, ~fitting))
        turns = readout.QUARTERS[name]
        target = torch.from_numpy(readout.pose_targets(lab["pose"][held].reshape(-1, 3), turns))
        torch.manual_seed(0)
        m = readout.PlaceReadout(channels, a.width)
        readout.fit(m, lambda k, x=x, y=target, i=one: (cells(x[i[k]].to(device)), y[i[k]].to(device)), len(one),
                    readout.place_loss, device, a.steps, 0)  # fmt: skip
        place[name] = readout.place_errors(predict(m, x[two], cells, device).numpy(), target[two].numpy(), turns)
    return {"clue": clue, "place": place, "pass": readout.verdict(clue, place)}


def eye_test(w: Work, a) -> None:
    """The readout is settled on the raw pictures first. If too weak, --width or --steps go up, never the limits."""
    if (w.folder / "eye_test/result.json").exists():
        raise SystemExit("the eyes were already tested once; the first result stands")
    broken = [s for s in SEEDS if (status(w.eye(s).parent) or {}).get("status") == "failed"]
    if broken:
        w.write("eye_test/result.json", {"pass": False, "failed_eyes": broken})
        raise SystemExit(f"eye test failed: the eyes of seeds {broken} did not finish with valid numbers")
    device, setting = cuda(), f"w{a.width}_n{a.steps}"
    tries = {f.stem for f in (w.folder / "eye_test").glob("raw_*.json")} | {f"raw_{setting}"}
    if len(tries) > 1 + STRONGER:
        raise SystemExit(f"{STRONGER} stronger readouts were already tried: stop and report")
    raw = _eye_test(w, None, device, a)
    w.write(f"eye_test/raw_{setting}.json", raw)
    print("raw pictures", setting, raw, flush=True)
    if not raw["pass"]:
        raise SystemExit("this readout is too weak on the raw pictures: make it stronger, then run this again")
    out = {"readout": {"width": a.width, "steps": a.steps}, "raw": raw}
    for s in SEEDS:
        out[f"s{s}"] = _eye_test(w, s, device, a)
        print("eye", s, out[f"s{s}"], flush=True)
    out["pass"] = all(out[f"s{s}"]["pass"] for s in SEEDS)
    w.write("eye_test/result.json", out)


def _train(w: Work, task: str, version: str, seed: int, lr: float, folder: Path, steps: int) -> dict:
    if not w.read("eye_test/result.json")["pass"]:
        raise SystemExit("the eye test has not passed")
    stores = [w.store(task), w.store("original")]
    sources = [data.GridClips(s, w.grids(seed, n)) for s, n in zip(stores, (task, "original"), strict=True)]
    scale = data.push_scale(stores)
    out = train.train_predictor(Config(version), sources, w.eye(seed), folder, seed, lr, scale, cuda(), steps=steps)
    print(task, version, seed, lr, out, flush=True)
    return out


def rate_in_use(w: Work, tag: str) -> float:
    """The chosen learning rate, or half of it for everything that follows the one repeat at half the rate."""
    halved = tag == "short-halved" or (w.folder / "runs/short-halved").exists()
    if halved and tag == "short":
        raise SystemExit("the learning rate was halved for all versions: use --tag short-halved")
    return w.read("search.json")["chosen"] * (0.5 if halved else 1)


def train_one(w: Work, a) -> None:
    if (a.tag == "long") != (a.steps != train.SHORT["steps"]):
        raise SystemExit("--steps belongs to --tag long, and only to it")
    lr = rate_in_use(w, a.tag)
    _train(w, a.task, a.version, a.seed, lr, w.run(a.task, a.version, a.seed, a.tag), a.steps)


def search(w: Work, a) -> None:
    """Chosen by the prediction error on held-out training pairs, never by accuracy."""
    out = {}
    for lr in RATES:
        folder = w.folder / f"search/lr{lr:g}"  # a finished rate is not trained again after an interruption
        r = status(folder) or _train(w, "friction", "A", 1, lr, folder, a.steps)
        out[f"{lr:g}"] = r["held_out_error"] if r["status"] == "finished" else float("inf")
    if min(out.values()) == float("inf"):
        raise SystemExit("every learning rate failed: stop and report")
    w.write("search.json", {"held_out_error": out, "chosen": float(min(out, key=out.get))})


def _dev(w: Work, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Development pairs from our store: pictures [pairs, 2, 4, ...] and commands [pairs, 2, 3, 5, 2]."""
    s = w.store(f"{task}_dev")
    lab = s.labels()
    order = np.lexsort((lab["mode"], lab["pair"])).reshape(-1, 2)
    if (lab["pair"][order[:, 0]] != lab["pair"][order[:, 1]]).any():
        raise ValueError("pairs are incomplete")
    x = s.pictures(s.windows[order].ravel()).permute(0, 2, 3, 1).numpy()
    return x.reshape(len(order), 2, 4, 224, 224, 3), s.pushes[order]


def _harder(file: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(file)
    e, raw = np.r_[0, np.cumsum(d["jpeg_len"])], d["jpeg"].tobytes()
    x = np.stack([data.picture(raw[i:j]) for i, j in zip(e[:-1], e[1:], strict=True)])
    c = d["cmds"].reshape(-1, 1, 3, 5, 2)
    return x.reshape(len(c), 2, 4, 224, 224, 3), np.repeat(c, 2, 1)


def score_set(own: score.Scorable, x: np.ndarray, c: np.ndarray) -> tuple[dict, dict]:
    """Headline numbers and the table per pair for one set of pairs."""
    n = len(x)
    past, moves = x[:, :, :3].reshape(-1, 3, 224, 224, 3), c.reshape(-1, 3, 5, 2)
    p = own.rollout(past, moves)[:, 0]
    t = own.encode(x[:, :, 3].reshape(-1, 224, 224, 3))
    table = score.pair_scores(p.reshape(n, 2, -1), t.reshape(n, 2, -1))
    seen = score.pair_scores(own.drawn(p).reshape(n, 2, -1),
                             x[:, :, 3].reshape(n, 2, 112, 2, 112, 2, 3).mean((3, 5), dtype=np.float32)
                             .transpose(0, 1, 4, 2, 3).reshape(n, 2, -1) / 255)  # fmt: skip
    copy = own.encode(x[:, :, 1].reshape(-1, 224, 224, 3)).reshape(n, 2, -1)
    out = {
        "accuracy": 100 * table["accuracy"].mean(),
        "history": 100 * table["history"].mean(),
        "nre": score.nre(table),
        "nre_in_pictures": score.nre(seen),
        "copy_trick": [100 * score.pair_scores(copy, t.reshape(n, 2, -1))[k].mean() for k in ("accuracy", "history")],
    }
    if not own.model.cfg.plain:
        b = own.blank(past, moves).reshape(n, 2, -1).astype(np.float64)
        gap = np.square(np.diff(t.reshape(n, 2, -1).astype(np.float64), axis=1)).mean()
        out["blank_history_difference"] = float(np.sqrt(np.square(np.diff(b, axis=1)).mean() / gap))
        if out["blank_history_difference"] > 1e-4:
            raise SystemExit(f"wiring mistake: without history the two worlds still differ, {out}")
    return {k: v if isinstance(v, list) else float(v) for k, v in out.items()}, table


def same_as_official(ours: dict, table: dict, official: dict) -> bool:
    """Our count against the official one. They round differently (64 and 32 bit), so decisions that are practically
    ties may flip; those pairs are counted, and only as many differences as there are such pairs are accepted."""
    ties = int((table["margin"] < 1e-4).sum())
    allowed = 100 * ties / len(table["margin"]) + 0.01
    return (
        abs(ours["accuracy"] - 100 * official["correct_future_rate"]) <= allowed
        and abs(ours["history"] - 100 * official["correct_history_rate"]) <= allowed
        and abs(ours["nre"] - official["latent_response"]["normalized_response_error"]) <= 0.001 * max(1, ours["nre"])
    )


def score_run(w: Work, a) -> None:
    run = w.run(a.task, a.version, a.seed, a.tag)
    name = f"scores/{a.tag}/{run.name}"
    file = w.folder / name
    file.parent.mkdir(parents=True, exist_ok=True)
    if status(run)["status"] == "failed":
        w.write(f"{name}.json", {"failed": True})
        np.savez(f"{file}.npz", accuracy=np.full(256, 0.5), history=np.full(256, 0.5))
        return
    device = scoring_device()
    own = score.Scorable(run / "model.pt", device)
    out, tables = {}, {}
    sets = {"development": _dev(w, a.task)}
    for h in HARDER if a.task == "friction" and not a.quick else ():
        sets[h] = _harder(a.harder / f"{h}.npz")
    for key, (x, c) in sets.items():
        out[key], tables[key] = score_set(own, x, c)
    parts = {f"{s}_{k}": tables[s][k] for s in HARDER if s in tables for k in ("accuracy", "history")}
    np.savez(f"{file}.npz", **tables["development"], **parts)
    paths = [ROOT / "src", ROOT / "scripts", ROOT / "runs/contextworld/repo"]
    subprocess.run(
        [sys.executable, "-m", "contextworld.benchmarks.external_model_cli", "--benchmark-root", str(a.root),
         "--evaluation-split", "development", "--task", OFFICIAL[a.task], "--adapter", "cw_own_adapter:OwnModelAdapter",
         "--checkpoint", str(run / "model.pt"), "--model-name", run.name, "--device", device,
         "--output", f"{file}_official.json"],
        check=True, env=os.environ | {"PYTHONPATH": os.pathsep.join(map(str, paths))},
    )  # fmt: skip
    m = json.loads(Path(f"{file}_official.json").read_text())["result"]["metrics"]
    out["official"] = [100 * m["correct_future_rate"], 100 * m["correct_history_rate"],
                       m["latent_response"]["normalized_response_error"]]  # fmt: skip
    out["our_count_agrees"] = same_as_official(out["development"], tables["development"], m)
    w.write(f"{name}.json", out)
    print(run.name, json.dumps(out, indent=1), flush=True)
    if not out["our_count_agrees"]:
        raise SystemExit("our count does not match the official scorer: find out why before using these scores")


def confidence(w: Work, a) -> None:
    """Version D (--version) against its base (--base): is the stated confidence about friction right?"""
    d = np.load(a.confidence)
    n = len(d["half"])
    e, raw = np.r_[0, np.cumsum(d["jpeg_len"])], d["jpeg"].tobytes()
    x = np.stack([data.picture(raw[i:j]) for i, j in zip(e[:-1], e[1:], strict=True)]).reshape(2 * n, 3, 224, 224, 3)
    c = np.zeros((2 * n, 3, 5, 2), np.float32)
    c[:, :2] = np.repeat(d["cmds"].reshape(n, 1, 2, 5, 2), 2, 1).reshape(2 * n, 2, 5, 2)
    y, pairs = np.tile([0, 1], n), np.repeat(np.arange(n), 2)
    fit, no_clue = np.repeat(d["half"] == 0, 2), np.repeat(d["group"] == 0, 2)
    answers, blind = {}, np.full(int((~fit).sum()), 0.5)
    for name in (a.version, a.base):
        answers[name] = []
        for s in SEEDS:
            run = w.run("friction", name, s, a.tag)
            if status(run)["status"] == "failed":  # a failed seed knows nothing and cannot meet a condition
                answers[name].append(None)
                continue
            own = score.Scorable(run / "model.pt", scoring_device())
            z, width = own.code(x, c)
            width = width if own.model.cfg.belief else None
            r = readout.FrictionReadout(z[fit], y[fit], pairs[fit], None if width is None else width[fit])
            answers[name].append(r(z[~fit], None if width is None else width[~fit]))
    base = [blind if p is None else p for p in answers[a.base]]
    result = readout.confidence_test(answers[a.version], base, y[~fit], pairs[~fit], no_clue[~fit])
    w.write(f"confidence_{a.version}_against_{a.base}.json", result)
    print(json.dumps(result, indent=1))


def tables_of(w: Work, task: str, version: str, tag: str, key: str = "accuracy") -> np.ndarray | None:
    """[seeds, units] for one version, or None if a seed is not scored yet. A unit is a pair; in damping, a scene."""
    files = [w.folder / f"scores/{tag}/{task}_{version}_s{s}" for s in SEEDS]
    if not all(Path(f"{f}.json").exists() for f in files):
        return None
    rows = []
    for f in files:
        result, saved = json.loads(Path(f"{f}.json").read_text()), np.load(f"{f}.npz")
        if result.get("failed"):  # a failed run counts as 50 % everywhere
            rows.append(np.full(256, 0.5))
        elif not result["our_count_agrees"]:
            raise SystemExit(f"{f.name}: our count does not match the official scorer, so its scores are not used")
        elif key not in saved:
            raise SystemExit(f"{f.name}: {key} was not scored; run score again without --quick")
        else:
            rows.append(saved[key])
    table = np.stack(rows)
    if TASKS[task] not in data.LINKED:
        return table
    lab = w.store(f"{task}_dev").labels()
    names, first = np.unique(lab["pair"], return_index=True)  # the scorer goes through the pairs in this order
    return score.by_scene(table, lab["scene"][first])


def report(w: Work, a) -> None:
    tables = {}
    for version in sorted(
        {f.stem[len(a.task) + 1 : -3] for f in (w.folder / f"scores/{a.tag}").glob(f"{a.task}_*.npz")}
    ):
        table = tables_of(w, a.task, version, a.tag)
        if table is None:
            print(version, "is not complete yet")
            continue
        tables[version] = table
        files = [w.folder / f"scores/{a.tag}/{a.task}_{version}_s{s}.json" for s in SEEDS]
        rows = [json.loads(f.read_text()).get("official", "failed") for f in files]
        print(f"\n{version}: accuracy (mean, low, high)", score.interval(table), "official per seed:", rows)
        if a.task == "friction" and not a.quick:
            harder = {h: tables_of(w, a.task, version, a.tag, f"{h}_accuracy") for h in HARDER}
            print("  harder sets, accuracy:", {h: score.interval(v) for h, v in harder.items()})
            print("  drawing style and memory of the push:", score.push_checks(table, harder))
    if a.task == "friction" and a.tag != "long" and {"A", "B"} <= set(tables):
        runs = {v: [status(w.run("friction", v, s, a.tag)) for s in SEEDS] for v in ("A", "B")}
        print(
            "\nCW1:",
            json.dumps(score.cw1_decision({v: tables[v] for v in ("A", "B")}, runs, a.tag == "short-halved"), indent=1),
        )


def any_failed(w: Work, version: str, tag: str) -> bool:
    files = (w.folder / f"scores/{tag}/{t}_{version}_s{s}.json" for t in TASKS for s in SEEDS)
    return any(json.loads(f.read_text()).get("failed", False) for f in files)


def compare(w: Work, a) -> None:
    """CW2: does --version help over --base? Both tasks, three seeds, the rules of section 5."""
    new, old = ({t: tables_of(w, t, v, a.tag) for t in TASKS} for v in (a.version, a.base))
    if any(v is None for v in [*new.values(), *old.values()]):
        raise SystemExit("not every run is scored yet")
    # A failed run of the older version, or of a part that is being added, means "not shown" (section 5).
    failed = any_failed(w, a.base, a.tag) or (a.version not in ("A", "B") and any_failed(w, a.version, a.tag))
    result = score.compare(new, old, failed=failed)
    if "+belief" in a.version and "+belief" not in a.base:
        result["keep_belief"] = score.keep_belief(new, old, failed=failed)
    w.write(f"compare/{a.tag}_{a.version}_against_{a.base}.json", result)
    print(json.dumps(result, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    folder = lambda s: Path(s).resolve()  # noqa: E731  (the official scorer wants absolute paths)
    p.add_argument("work", type=folder)
    commands = {"prepare": prepare, "eye": eye, "eye-test": eye_test, "train": train_one, "search": search,
                "score": score_run, "confidence": confidence, "report": report, "compare": compare}  # fmt: skip
    p.add_argument("command", choices=commands)
    p.add_argument("--root", type=folder)
    p.add_argument("--h5", type=folder)
    p.add_argument("--harder", type=Path, default=ROOT / "runs/contextworld/cw0/hard_v4")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--task", choices=TASKS, default="friction")
    p.add_argument("--version")
    p.add_argument("--base", help="the version that D is compared with")
    p.add_argument("--confidence", type=folder, default=ROOT / "runs/contextworld/cw2/confidence_v1/confidence.npz")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int)
    p.add_argument("--tag", choices=("short", "short-halved", "long"), default="short", help="the recipe")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--quick", action="store_true", help="score Development only")
    a = p.parse_args()
    a.steps = a.steps or (3000 if a.command == "eye-test" else train.SHORT["steps"])
    t = time.time()
    commands[a.command](Work(a.work), a)
    print(f"{a.command}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
