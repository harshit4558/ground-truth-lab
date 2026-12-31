"""Scores and decision rules on made-up numbers with known answers."""

import numpy as np
import pytest

from gt.cw import readout, score


def table(rate, seeds=3, pairs=256, seed=0):
    return (np.random.default_rng(seed).random((seeds, pairs, 2)) < rate).mean(2)


def test_pair_scores_on_known_cases():
    t = np.zeros((4, 2, 8))
    t[:, 1] = 1.0
    p = t.copy()
    p[1] = 0.5 + 0.1 * (t[1] - 0.5)  # right direction, far too small
    p[2] = 0.3  # history ignored
    p[3] = 1 - t[3]  # swapped
    s = score.pair_scores(p, t)
    assert s["accuracy"].tolist() == [1, 1, 0.5, 0]
    assert s["history"].tolist() == [1, 1, 0, 0]
    assert np.allclose(s["missed"] / s["wanted"], [0, 0.81, 1, 4])


def test_pair_scores_match_the_official_formula():
    bd = pytest.importorskip("contextworld.benchmarks.bundle_development")
    rng = np.random.default_rng(0)
    t = rng.normal(size=(50, 2, 30))
    p = t + rng.normal(size=t.shape) * 1.2
    m = bd._paired_prediction_metrics(
        pair_ids=tuple(map(str, range(50))), predicted_first=p[:, 0], predicted_second=p[:, 1], target_first=t[:, 0],
        target_second=t[:, 1], first_label="a", second_label="b",
    )[0]  # fmt: skip
    s = score.pair_scores(p, t)
    assert s["accuracy"].mean() == pytest.approx(m["correct_future_rate"])
    assert s["history"].mean() == pytest.approx(m["correct_history_rate"])
    assert score.nre(s) == pytest.approx(m["latent_response"]["normalized_response_error"])


def test_cw1_rule():
    assert score.beats_guessing({"A": table(0.5), "B": table(0.7)})["pass"]
    assert not score.beats_guessing({"A": table(0.5), "B": table(0.6)})["pass"]


def test_a_real_gain_helps_and_noise_does_not():
    old = {"friction": table(0.6, seed=1), "damping": table(0.6, seed=2)}
    better = {"friction": table(0.75, seed=3), "damping": table(0.75, seed=4)}
    same = {"friction": table(0.6, seed=5), "damping": table(0.6, seed=6)}
    assert score.compare(better, old)["helps"] and score.keep_belief(better, old)
    assert not score.compare(same, old)["helps"] and score.keep_belief(same, old)
    assert not score.keep_belief(old, better)


def test_a_loss_on_one_task_blocks_a_gain_on_the_other():
    old = {"friction": table(0.6, seed=1), "damping": table(0.7, seed=2)}
    new = {"friction": table(0.9, seed=3), "damping": table(0.62, seed=4)}
    r = score.compare(new, old)
    assert r["rise"] > 2 and not r["conditions"]["no task falls by more than 3 points"] and not r["helps"]


def test_a_chance_level_task_is_left_out_only_if_both_versions_fail_there():
    old = {"friction": table(0.6, seed=1), "damping": table(0.5, seed=2)}
    new = {"friction": table(0.8, seed=3), "damping": table(0.5, seed=4)}
    r = score.compare(new, old)
    assert r["no_information"] == ["damping"] and r["helps"] and "rise of at least 4 points" in r["conditions"]
    new["damping"] = table(0.7, seed=5)
    assert score.compare(new, old)["no_information"] == []
    nothing = {"friction": table(0.5, seed=1), "damping": table(0.5, seed=2)}
    assert not score.compare(nothing, nothing)["helps"]


def test_thresholds_of_the_pre_registration():
    def percent(published):
        return round(100 * score.pairs_needed(published) / 256, 1)

    assert [percent(p) for p in (91.0, 92.77)] == [94.1, 95.7]
    assert [round(100 * score.pairs_needed(p, 128) / 128, 1) for p in (79.88, 81.84)] == [86.7, 88.3]


def make_belief(n, sure, rng):
    """Two noisy numbers about the friction; width says how noisy they are."""
    y = np.tile([0, 1], n // 2)
    width = rng.choice([0.2, 0.99], n) if sure is None else np.full(n, sure)
    evidence = 1 / width**2 - 1
    seen = np.where(y, 1, -1) + rng.normal(size=n) / np.sqrt(np.maximum(evidence, 1e-6))
    mean = seen * evidence / (1 + evidence)
    return y, np.c_[mean, np.zeros(n)], np.c_[width, np.ones(n)]


def test_curves_that_say_nothing_do_not_drown_the_one_that_knows():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    y, pairs = np.tile([0, 1], 300), np.repeat(np.arange(300), 2)
    x = np.c_[np.where(y, 0.95, -0.95) + 0.02 * rng.normal(size=600), 0.001 * rng.normal(size=(600, 15))]
    width = np.c_[np.full(600, 0.2), np.full((600, 15), 0.999)]
    p = readout.FrictionReadout(x[:300], y[:300], pairs[:300], width[:300])(x[300:], width[300:])
    assert readout.log_loss(p, y[300:]).mean() < 0.05


def test_a_failed_seed_does_not_stop_the_confidence_test():
    pytest.importorskip("sklearn")
    y, pairs = np.tile([0, 1], 200), np.repeat(np.arange(200), 2)
    good, blind = np.where(y, 0.9, 0.1), np.full(400, 0.5)
    good[:40] = 0.1 + 0.8 * (1 - y[:40])  # wrong 10 % of the time, as it says
    none = np.arange(400) < 0
    none[-2:] = True
    r = readout.confidence_test([good, None, good], [blind] * 3, y, pairs, none)
    assert r["slopes"][1] is None and r["conditions"]["slope between 0.7 and 1.4 in 2 of 3 seeds"]
    r = readout.confidence_test([good, None, None], [blind] * 3, y, pairs, none)
    assert not r["pass"]


def test_cw1_needs_stable_runs_too():
    good = {"status": "finished", "held_out_error": 0.4}
    tables = {"A": table(0.5), "B": table(0.7)}
    assert score.cw1_decision(tables, {"A": [good] * 3, "B": [good] * 3})["pass"]
    for bad in ({"status": "failed", "step": 9}, {"status": "finished", "held_out_error": 1.2}):
        r = score.cw1_decision(tables, {"A": [good, bad, good], "B": [good] * 3})
        assert r["beats_guessing"]["pass"] and not r["stable"]["A"] and not r["pass"]
        again = score.cw1_decision(tables, {"A": [good, bad, good], "B": [good] * 3}, halved=True)
        assert again["judged"] == ["B"] and again["pass"]  # after halving, B goes on alone
        assert not score.cw1_decision(tables, {"A": [good] * 3, "B": [good, bad, good]}, halved=True)["pass"]


def test_a_failed_older_run_is_never_a_gain():
    old = {"friction": table(0.8, seed=1), "damping": table(0.8, seed=2)}
    new = {t: v.copy() for t, v in old.items()}
    old["friction"][0] = 0.5  # one failed seed of the older version
    for t in new:
        new[t][:, :3] = 1.0  # a tiny gain in every seed
    assert score.compare(new, old)["helps"]  # this is what the rule has to prevent
    assert not score.compare(new, old, failed=True)["helps"]
    assert score.keep_belief(new, old) and not score.keep_belief(new, old, failed=True)


def test_linked_pairs_count_once():
    one = table(0.6, pairs=128)
    twins = np.repeat(one, 2, 1)
    scenes = np.repeat(np.arange(128), 2)
    assert np.allclose(score.by_scene(twins, scenes), one)
    width = [np.diff(score.interval(t)[1:])[0] for t in (twins, score.by_scene(twins, scenes))]
    assert 1.3 < width[1] / width[0] < 1.55  # treating twins as independent makes the interval too narrow


def test_push_checks():
    dev = table(0.8, seed=1)
    fine = score.push_checks(dev, {"exam_same": table(0.8, seed=2), "history": table(0.75, seed=3)})
    assert fine["may_say"] == "works out friction" and not fine["drawing_style_matters"]
    bad = score.push_checks(dev, {"exam_same": table(0.6, seed=2), "history": table(0.62, seed=3)})
    assert bad["may_say"] == "solves the released push" and bad["drawing_style_matters"]


def test_near_ties_may_differ_from_the_official_count_but_nothing_else():
    cw1 = pytest.importorskip("cw1")
    t = np.zeros((256, 2, 8))
    t[:, 1] = 1.0
    sure, tie = score.pair_scores(t, t), score.pair_scores(np.full_like(t, 0.3) + 1e-9 * t, t)
    ours = {"accuracy": 50.0, "history": 100.0, "nre": 1.0}
    theirs = {"correct_future_rate": 0.5, "correct_history_rate": 0.98,
              "latent_response": {"normalized_response_error": 1.0}}  # fmt: skip
    assert cw1.same_as_official(ours, tie, theirs) and not cw1.same_as_official(ours, sure, theirs)


def test_an_honest_belief_passes_and_a_bold_one_fails():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    y, x, w = make_belief(2000, None, rng)
    pairs = np.repeat(np.arange(1000), 2)
    a = np.repeat(rng.random(1000) < 0.5, 2)
    p = readout.FrictionReadout(x[a], y[a], pairs[a], w[a])(x[~a], w[~a])
    unsure = w[~a][:, 0] > 0.9
    blind = np.full((~a).sum(), 0.5)
    good = readout.confidence_test([p] * 3, [blind] * 3, y[~a], pairs[~a], unsure)
    assert good["pass"], good
    bold = np.where(p > 0.5, 0.999, 0.001)
    bad = readout.confidence_test([bold] * 3, [blind] * 3, y[~a], pairs[~a], unsure)
    assert not bad["pass"] and max(bad["slopes"]) < 0.7
