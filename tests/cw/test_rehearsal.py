"""Rehearsal of scripts/cw1.py from the eye to the CW1 decision, so that mistakes show up here and not on a paid GPU.

Everything is made up and tiny: pictures of a moving square, networks of a few thousand numbers, a few steps, no
ContextWorld data. The official scorer is left out here (it needs the Development files).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gt.cw import data, readout, train
from gt.cw.model import Config

cw1 = pytest.importorskip("cw1")


def scene(x: float) -> np.ndarray:
    p = np.full((224, 224, 3), 255, np.uint8)
    p[90:130, int(x) : int(x) + 40] = (110, 130, 200)
    return p


def make(folder, scenes, split):
    rng, w = np.random.default_rng(3), data.Writer(folder)
    n = 4 * scenes  # two pairs of two worlds
    for i in range(n):
        x, step = rng.uniform(20, 60), 8 + 8 * (i % 2)
        w.windows.append([w.add_picture(data.jpeg(scene(x + k * step))) for k in range(4)])
        w.pushes.append(np.full((3, 5, 2), x / 100))
    numbers = np.arange(n) // 4
    held = (numbers % 2 == 0) & (split == "training")
    pose = np.tile([200.0, 250.0, 0.0], (n, 4, 1))
    w.close(held, {"split": split}, pose=pose, hidden=np.arange(n) % 2.0, mode=np.arange(n) % 2,
            pair=np.array([f"p-{i // 2:06d}" for i in range(n)]), scene=numbers)  # fmt: skip


@pytest.fixture
def small(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    for name in cw1.TASKS:
        make(tmp_path / f"stores/{name}", 6, "training")
        make(tmp_path / f"stores/{name}_dev", 128, "development") if name == "damping" else None
    make(tmp_path / "stores/original", 6, "training")
    monkeypatch.setattr(cw1, "cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(train, "SAMPLE", 8)
    monkeypatch.setattr(train, "EYE", {"steps": 3, "batch": 4, "lr": 1e-3})
    monkeypatch.setattr(train, "SHORT", {"steps": 4, "batch": 4})
    real = train.Eye
    monkeypatch.setattr(train, "Eye", lambda **k: real(**({"widths": (8, 8, 16), "depth": (1, 1, 1)} | k)))
    tiny = {"width": 32, "plain_layers": 1, "first_layers": 1, "correction_layers": 1}
    monkeypatch.setattr(cw1, "Config", lambda name: Config(name, **tiny))
    monkeypatch.setattr(train, "held_out_error", lambda *a: {"held_out_error": 0.9})
    return cw1.Work(tmp_path)


def options(**k):
    base = {"task": "friction", "version": "A", "base": None, "seed": 1, "steps": 4, "tag": "short", "width": 8,
            "quick": True}  # fmt: skip
    return SimpleNamespace(**(base | k))


def test_from_the_eye_to_the_decision(small, monkeypatch, capsys):
    for s in cw1.SEEDS:
        cw1.eye(small, options(seed=s))
    with pytest.raises(FileNotFoundError):
        cw1.search(small, options())  # no predictor before the eye test
    with pytest.raises(SystemExit, match="too weak on the raw pictures"):
        cw1.eye_test(small, options(steps=2))
    loose = {"clue": 0.0, "place_median": 1e9, "place_90": 1e9, "turn_median": 1e9}
    monkeypatch.setattr(readout, "LIMITS", loose)
    cw1.eye_test(small, options(steps=2, width=16))
    assert small.read("eye_test/result.json")["pass"]
    with pytest.raises(SystemExit, match="already tested once"):
        cw1.eye_test(small, options(steps=2, width=16))

    cw1.search(small, options())
    (small.folder / "search.json").unlink()
    cw1.search(small, options())  # finished rates are not trained again
    chosen = small.read("search.json")["chosen"]
    assert chosen in cw1.RATES
    for v in ("A", "B"):
        for s in cw1.SEEDS:
            cw1.train_one(small, options(version=v, seed=s))
    cw1.train_one(small, options(version="B", tag="short-halved"))
    assert small.read("runs/short-halved/friction_B_s1/settings.json")["lr"] == chosen / 2
    with pytest.raises(SystemExit, match="use --tag short-halved"):
        cw1.train_one(small, options(version="B"))
    cw1.train_one(small, options(version="B", tag="long", steps=6))
    assert small.read("runs/long/friction_B_s1/settings.json")["lr"] == chosen / 2  # the halved rate stays in use
    with pytest.raises(SystemExit, match="belongs to --tag long"):
        cw1.train_one(small, options(version="B", steps=6))

    rng = np.random.default_rng(0)
    for task in cw1.TASKS:
        for v, rate in (("A", 0.5), ("B", 0.75)):
            for s in cw1.SEEDS:
                name = f"scores/short/{task}_{v}_s{s}"
                small.write(f"{name}.json", {"official": [100 * rate, 60, 1], "our_count_agrees": True})
                np.savez(small.folder / f"{name}.npz", accuracy=(rng.random((256, 2)) < rate).mean(1))
    capsys.readouterr()
    cw1.report(small, options())
    text = capsys.readouterr().out
    assert '"pass": true' in text.split("CW1:")[1]
    cw1.compare(small, options(version="B", base="A"))
    assert small.read("compare/short_B_against_A.json")["helps"]
    assert cw1.tables_of(small, "damping", "B", "short").shape == (3, 128)  # scenes, not pairs

    with pytest.raises(SystemExit, match="without --quick"):
        cw1.report(small, options(quick=False))  # a set that was not scored is never shown as 50 %
    small.write("scores/short/damping_A_s2.json", {"failed": True})
    cw1.compare(small, options(version="B", base="A"))
    assert not small.read("compare/short_B_against_A.json")["helps"]
    small.write("scores/short/damping_A_s2.json", {"official": [50, 60, 1], "our_count_agrees": False})
    with pytest.raises(SystemExit, match="does not match the official scorer"):
        cw1.compare(small, options(version="B", base="A"))


def test_a_failed_eye_is_a_failed_eye_test(small):
    small.write("eyes/s2/status.json", {"status": "failed", "step": 3})
    with pytest.raises(SystemExit, match="counts as a failed eye test"):
        cw1.eye(small, options(seed=2))
    with pytest.raises(SystemExit, match=r"seeds \[2\]"):
        cw1.eye_test(small, options())
    assert small.read("eye_test/result.json") == {"pass": False, "failed_eyes": [2]}
