"""The whole path on made-up pictures (a square that is pushed along): store, eye, grids, predictor, scores.

The networks here are tiny, take a few steps and are thrown away. No ContextWorld picture is used.
"""

import json

import numpy as np
import pytest
import torch

from gt.cw import data, readout, score, train
from gt.cw.eye import Eye, eye_loss
from gt.cw.model import Config

CPU = torch.device("cpu")
TINY_EYE = {"widths": (8, 8, 16), "depth": (1, 1, 1)}
TINY = {"width": 32, "plain_layers": 1, "first_layers": 1, "correction_layers": 1}


def scene(x: float) -> np.ndarray:
    p = np.full((224, 224, 3), 255, np.uint8)
    p[90:130, int(x) : int(x) + 40] = (110, 130, 200)
    return p


def make_store(folder, clips, labelled):
    rng = np.random.default_rng(3)
    w = data.Writer(folder)
    for _ in range(clips):
        x, step = rng.uniform(20, 60), rng.uniform(5, 20)
        w.windows.append([w.add_picture(data.jpeg(scene(x + k * step))) for k in range(4)])
        w.pushes.append(np.full((3, 5, 2), step / 20))
    held = np.arange(clips) % 10 == 0
    w.close(held if labelled else held & False, {}, **({"pose": np.zeros((clips, 4, 3))} if labelled else {}))
    return data.Store(folder)


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    torch.set_num_threads(2)
    train.SAMPLE = 16
    root = tmp_path_factory.mktemp("cw")
    stores = [make_store(root / "task", 40, True), make_store(root / "original", 30, False)]
    done = train.train_eye(stores, root / "eye", 1, CPU, TINY_EYE, steps=6, batch=4)
    assert done["status"] == "finished"
    eye = train.load_eye(root / "eye/eye.pt", CPU)
    for s, n in zip(stores, ("task", "original"), strict=True):
        data.encode_store(eye, s, root / f"{n}.npy", CPU, 16)
    sources = [data.GridClips(s, root / f"{n}.npy") for s, n in zip(stores, ("task", "original"), strict=True)]
    return root, stores, sources


def run(work, name, folder, **recipe):
    root, stores, sources = work
    recipe = {"steps": 12, "batch": 8} | recipe
    cfg = Config(name, **TINY)
    return train.train_predictor(cfg, sources, root / "eye/eye.pt", folder, 1, 1e-3, data.push_scale(stores), CPU,
                                 **recipe)  # fmt: skip


def test_store_gives_back_what_went_in(work):
    _, (store, _), sources = work
    assert len(store) == 40 and store.held.sum() == 4
    x = store.pictures(store.windows[0])
    assert x.shape == (4, 3, 224, 224) and x.dtype == torch.uint8
    grids, pushes = sources[0].take(np.array([5, 7]))
    assert grids.shape == (2, 4, 16, 28, 28) and pushes.shape == (2, 3, 5, 2)
    eye = train.load_eye(work[0] / "eye/eye.pt", CPU)
    fresh = eye.encode(store.pictures(store.windows[7]))
    assert torch.allclose(grids[1].float(), fresh, atol=2e-2)


def test_grids_are_scaled(work):
    g = np.asarray(work[2][0].grids, np.float32)
    assert np.abs(g.mean((0, 2, 3))).max() < 0.5 and 0.5 < g.std((0, 2, 3)).mean() < 1.5


def test_training_never_draws_held_out_clips_and_repeats_itself(work):
    stores = work[1]
    drawn = [data.draw_clips(stores, 8, 1, s) for s in range(200)]
    assert not stores[0].held[np.concatenate([d[0] for d in drawn])].any()
    again = data.draw_clips(stores, 8, 1, 17)
    assert all((a == b).all() for a, b in zip(drawn[17], again, strict=True))
    assert any((a != b).any() for a, b in zip(drawn[17], data.draw_clips(stores, 8, 2, 17), strict=True))


def test_test_split_is_refused(tmp_path):
    with pytest.raises(ValueError, match="only the training and development"):
        data.prepare_contextworld(tmp_path, "pusht-contact-friction", "test", tmp_path / "x")


def test_development_is_never_trained_on(work, tmp_path):
    s = make_store(tmp_path / "dev", 3, True)
    (s.folder / "info.json").write_text(json.dumps({"split": "development"}))
    with pytest.raises(ValueError, match="not training data"):
        train.train_eye([s], tmp_path / "e", 1, CPU, TINY_EYE, steps=1)


def test_held_out_scenes_keep_damping_twins_together():
    a, b = "pmd-train-000006-forward", "pmd-train-000007-reverse"
    assert data.scene_of(a) == data.scene_of(b) != data.scene_of("pmd-train-000008-forward")
    assert data.scene_of("pcf-train-strat-p000003-a09") == 1
    share = np.mean([data.is_held("pusht-motion-damping", s) for s in range(16384)])
    assert 0.09 < share < 0.11


def test_eye_loss_counts_moved_pixels_ten_times():
    eye = Eye(**TINY_EYE)
    eye.forward = lambda x: torch.zeros_like(x)  # always draws black
    white, black = torch.full((1, 3, 224, 224), 255, dtype=torch.uint8), torch.zeros(1, 3, 224, 224, dtype=torch.uint8)
    half = white.clone()
    half[..., :112] = 0
    assert eye_loss(eye, half, half) == pytest.approx(0.5)
    assert eye_loss(eye, half, black) == pytest.approx(10 / 11)  # only the white half differs from the neighbour


def test_learning_rate_plan():
    r = [train.rate(s, 1000) for s in range(1000)]
    assert r[0] == pytest.approx(0.02) and max(r) == pytest.approx(1, abs=0.01) and r[-1] < 1e-4
    late = [train.rate(s, 1000, 250) for s in range(250, 1000)]
    assert late[0] < 0.02 and late[60] == pytest.approx(r[310]) and late[-1] < 1e-4


@pytest.mark.parametrize("name", ["A", "B0", "B+match+belief"])
def test_a_run_finishes_loads_and_scores(work, tmp_path, name):
    out = run(work, name, tmp_path / "r")
    assert out["status"] == "finished" and np.isfinite(out["held_out_error"]) and out["held_out_clips"] == 4
    rows = [json.loads(x) for x in (tmp_path / "r/log.jsonl").read_text().splitlines()]
    assert rows[0]["step"] == 0 and rows[-1]["step"] == 11
    if name != "A":
        assert ("error" in rows[0]) == (name == "B0")  # the split rule starts with the first guess alone
    own = score.Scorable(tmp_path / "r/model.pt")
    x = np.stack([scene(30 + 10 * k) for k in range(3)])[None].repeat(2, 0)
    x[1, 0] = scene(5)
    c = np.zeros((2, 3, 5, 2), np.float32)
    p = own.rollout(x, c)
    assert p.shape == (2, 1, 12544) and own.encode(x[:, 2]).shape == (2, 12544)
    assert own.drawn(p[:, 0]).shape == (2, 3 * 112 * 112)
    if name != "A":
        b = own.blank(x, c)
        assert np.allclose(b[0], b[1], atol=1e-5) and own.code(x, c)[0].shape[1] == (16 if "belief" in name else 32)
    with pytest.raises(ValueError, match="already finished"):
        run(work, name, tmp_path / "r")


def test_a_stopped_run_continues_to_the_same_result(work, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "SAVE_EVERY", 4)
    run(work, "B+belief", tmp_path / "whole")
    real, calls = train.update, []

    def power_cut(*a):
        calls.append(1)
        if len(calls) == 7:
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(train, "update", power_cut)
    with pytest.raises(KeyboardInterrupt):
        run(work, "B+belief", tmp_path / "cut")
    monkeypatch.setattr(train, "update", real)
    run(work, "B+belief", tmp_path / "cut")
    one, two = (torch.load(tmp_path / f"{n}/model.pt", weights_only=True)["state"] for n in ("whole", "cut"))
    assert all(torch.allclose(one[k], two[k], atol=1e-6) for k in one)


def test_a_run_no_better_than_nothing_moves_has_failed(work, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "held_out_error", lambda *a: {"held_out_error": 1.01})
    assert run(work, "A", tmp_path / "r")["status"] == "failed"


def test_invalid_numbers_mark_the_run_as_failed(work, tmp_path, monkeypatch):
    real = train.losses

    def broken(*a):
        loss, log = real(*a)
        return loss * float("nan"), log

    monkeypatch.setattr(train, "losses", broken)
    out = run(work, "A", tmp_path / "r")
    assert out["status"] == "failed" and not (tmp_path / "r/model.pt").exists()


def test_an_invalid_gradient_never_reaches_the_weights():
    p, q = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
    opt = train.optimiser([[p], [q]], 0.1)
    loss = p.sum() + (q * 0).sqrt().sum()  # finite, but its gradient for q is not
    assert torch.isfinite(loss) and np.isnan(train.update(opt, loss, [0.1, 0.1]))
    assert torch.equal(p, torch.ones(2)) and torch.equal(q, torch.ones(2))


def test_an_interrupted_store_is_built_again(tmp_path):
    w = data.Writer(tmp_path / "s")
    w.add_picture(b"half")
    w.file.flush()
    assert not (tmp_path / "s").exists()  # only complete stores get the final name
    assert len(make_store(tmp_path / "s", 3, False)) == 3
    with pytest.raises(FileExistsError):
        data.Writer(tmp_path / "s")


def test_original_data_reader(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "o.h5", "w") as f:
        f["ep_len"], f["ep_offset"] = np.array([23, 12, 16]), np.array([0, 23, 35])
        f["pixels"] = np.stack([scene(k) for k in range(51)])
        action = np.arange(102, dtype=np.float32).reshape(51, 2)
        action[[22, 34, 50]] = np.nan
        f["action"] = action
    data.prepare_original(tmp_path / "o.h5", tmp_path / "s", workers=2)
    s = data.Store(tmp_path / "s")
    assert s.windows.tolist() == [[0, 1, 2, 3], [1, 2, 3, 4], [8, 9, 10, 11]]  # the 12-step episode is too short
    assert s.pushes[1, 0, 0].tolist() == [10, 11] and s.pushes[2, 2, 4].tolist() == [98, 99]
    assert np.abs(s.pictures(np.array([1]))[0].permute(1, 2, 0).numpy().astype(int) - scene(5)).mean() < 2


def test_readouts_run():
    x = readout.raw_cells(torch.randint(0, 255, (2, 3, 224, 224), dtype=torch.uint8))
    assert x.shape == (2, 192, 28, 28)
    assert readout.ClueReadout(3 * 192, 16)(x.repeat(1, 3, 1, 1)).shape == (2,)
    out = readout.PlaceReadout(192, 16)(x)
    assert out.shape == (2, 4) and 0 < float(out[0, 0]) < 224
    t = readout.pose_targets(np.array([[256.0, 128.0, np.pi]]))
    assert np.allclose(t, [[112, 56, -1, 0]], atol=1e-6)
    e = readout.place_errors(np.array([[112.3, 56.4, -1, -0.01]]), t)
    turned = np.array([[10.0, 10.0, 0.3], [10.0, 10.0, 0.3 + np.pi / 2]])  # a square looks the same in both
    assert np.allclose(*readout.pose_targets(turned, 4)) and not np.allclose(*readout.pose_targets(turned))
    off = readout.place_errors(readout.pose_targets(turned + [0, 0, 0.01], 4), readout.pose_targets(turned, 4), 4)
    assert off["turn_median"] == pytest.approx(np.degrees(0.01), abs=1e-3)
    fine = {"place_median": 0.1, "place_90": 0.2, "turn_median": 0.1}
    assert readout.verdict({"friction": 0.99}, {"friction": fine, "damping": fine})
    assert not readout.verdict({"friction": 0.99}, {"friction": fine, "damping": fine | {"turn_median": 9.0}})
    assert e["place_median"] == pytest.approx(0.5) and e["turn_median"] == pytest.approx(0.573, abs=1e-3)
