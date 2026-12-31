"""Wiring checks of our predictor on random numbers. Nothing here is trained on ContextWorld data."""

import pytest
import torch

from gt.cw.model import HEAD_START, Config, MatchTable, Predictor, Reader, count, losses

VERSIONS = ("A", "A+match", "B0", "B", "B+match", "B+belief", "B0+match+belief")
SMALL = {"width": 32, "plain_layers": 2, "first_layers": 2, "correction_layers": 1}


def clips(n=4, history=3, dim=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, history + 1, 16, 28, 28, generator=g), torch.randn(n, history, 5, dim, generator=g)


def awake(name, **more):
    """A small version with random output layers (they start at zero, which would hide wiring mistakes)."""
    torch.manual_seed(1)
    m = Predictor(Config(name, **SMALL, **more))
    for p in m.parameters():
        if not p.any():
            torch.nn.init.normal_(p, std=0.1)
    return m


def test_all_versions_have_the_same_size_within_5_percent():
    sizes = {v: count(Predictor(Config(v))) for v in VERSIONS}
    for v, n in sizes.items():
        assert abs(n / sizes["B"] - 1) < 0.05, (v, n, sizes["B"])
    assert sizes["B0"] == sizes["B"]


@pytest.mark.parametrize("name", ["C", "B1", "A+belief", "B+match+match", ""])
def test_unknown_versions_are_refused(name):
    with pytest.raises(ValueError):
        Config(name)


@pytest.mark.parametrize("name", VERSIONS)
def test_first_prediction_is_nothing_moves(name):
    g, a = clips()
    m = Predictor(Config(name, **SMALL))
    assert torch.equal(m(g[:, :3], a), g[:, 2])


@pytest.mark.parametrize("name", VERSIONS)
def test_history_matters_and_the_answer_is_never_an_input(name):
    g, a = clips()
    m = awake(name)
    other = g.clone()
    other[:, 0] += 1
    assert not torch.allclose(m(g[:, :3], a), m(other[:, :3], a))
    changed = g.clone()
    changed[:, 3] += 5  # the answer
    one, two = (losses(m, x, a, torch.ones(4), True, torch.Generator().manual_seed(0))[0] for x in (g, changed))
    assert one != two
    assert torch.equal(m(g[:, :3], a), m(changed[:, :3], a))


def test_blank_history_gives_both_worlds_the_same_prediction():
    g, a = clips()
    g[1, 2], a[1] = g[0, 2], a[0]  # a pair: same current picture and commands, another past
    m = awake("B+match")
    full, blank = m(g[:2, :3], a[:2]), m(g[:2, :3], a[:2], blank=True)
    assert not torch.allclose(full[0], full[1])
    assert torch.allclose(blank[0], blank[1], atol=1e-5)
    with pytest.raises(ValueError):
        awake("A")(g[:, :3], a, blank=True)


def test_split_rule_sends_no_signal_from_the_correction_to_the_first_guess():
    g, a = clips()
    w = torch.ones(4)

    def gradients(name, target=None):
        m = awake(name)
        losses(m, g, a if target is None else target, w, True, None)[0].backward()
        return m

    m = gradients("B")
    alone = awake("B")
    losses(alone, g, a, w, False, None)[0].backward()
    for p, q in zip(m.first.parameters(), alone.first.parameters(), strict=True):
        assert torch.allclose(p.grad, q.grad, atol=1e-6)  # exactly the signal it gets when it trains alone
    assert all(p.grad is None for p in [*alone.reader.parameters(), *alone.correction.parameters()])
    assert all(p.grad is not None for p in m.reader.parameters())
    joint = gradients("B0")
    assert any(not torch.allclose(p.grad, q.grad) for p, q in zip(joint.first.parameters(), m.first.parameters(),
                                                                  strict=True))  # fmt: skip
    assert [len(x) > 0 for x in m.parts()] == [True, True]
    assert sum(p.numel() for x in m.parts() for p in x) == count(m)
    assert HEAD_START == 0.25


def test_the_split_target_is_what_the_first_guess_got_wrong():
    g, a = clips()
    m = awake("B")
    loss, log = losses(m, g, a, torch.ones(4), True, None)
    whole = (m(g[:, :3], a) - g[:, 3]).square().mean()
    assert torch.isclose(log["error"], whole, rtol=1e-4)
    assert torch.isclose(loss, log["error"] + log["first"], rtol=1e-5)


def test_reader_never_sees_a_push_before_it_happened():
    g, a = clips(history=3)
    r = Reader(Config("B", **SMALL))
    seen = []
    r.look.register_forward_pre_hook(lambda _m, x: seen.append(x[0][:, 32:, 0, 0]))
    r(g[:, :3], a[:, :2])
    one, two = seen[0].reshape(4, 2, 20).unbind(1)
    assert not one[:, :10].any()  # at the first step the later push is missing, and the newest push is always last
    assert torch.equal(one[:, 10:], a[:, 0].flatten(1))
    assert torch.equal(two, a[:, :2].flatten(1))


def test_belief_multiplies_the_curves_of_the_steps():
    g, a = clips()
    r = Reader(Config("B+belief", **SMALL))
    code, b = r(g[:, :3], a[:, :2])
    assert code.shape == (4, 32) and torch.equal(code[:, :16], b["mean"])
    assert (b["width"] > 0).all() and (b["width"] < 1).all()  # evidence can only narrow the starting curve
    torch.nn.init.constant_(r.per_step.bias[12:], -40.0)
    torch.nn.init.zeros_(r.per_step.weight)
    _, nothing = r(g[:, :3], a[:, :2])
    assert torch.allclose(nothing["mean"][:, :12], torch.zeros(4, 12), atol=1e-6)
    assert torch.allclose(nothing["width"][:, :12], torch.ones(4, 12))
    d1, d2 = (r(g[:, :3], a[:, :2], torch.Generator().manual_seed(s))[0] for s in (1, 2))
    assert not torch.allclose(d1[:, :16], d2[:, :16]) and torch.equal(d1[:, 16:], d2[:, 16:])


def test_match_table_finds_a_shift():
    before = torch.randn(1, 16, 28, 28)
    after = torch.roll(before, (1, 2), (2, 3))  # one cell down, two to the right
    m = MatchTable()
    torch.nn.init.dirac_(m.look.weight)
    torch.nn.init.zeros_(m.look.bias)
    best = m(before, after)[0, :, 5:20, 5:20].argmax(0)
    assert (best == (3 + 1) * 7 + (3 + 2)).all()


@pytest.mark.parametrize("name", ["A", "B+match+belief"])
@pytest.mark.parametrize(("history", "dim"), [(3, 2), (7, 2), (3, 5)])
def test_rollout_fits_every_task_and_starts_with_the_one_step_prediction(name, history, dim):
    g, a = clips(2, history, dim)
    m = awake(name, history=history, action_dim=dim)
    long = torch.cat([a, a[:, :2]], 1)
    out = m.rollout(g[:, :history], long)
    assert out.shape == (2, 3, 16, 28, 28)
    assert torch.allclose(out[:, 0], m(g[:, :history], a), atol=1e-5)
