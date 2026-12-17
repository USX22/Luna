import numpy as np
import pytest

from ia.estructura.accion import (ActingConstitution, ActingSelf, Rewards, consistency, live,
                                  reward_on)
from ia.estructura.control import ControlParams
from ia.estructura.mundo import Schedule, World, stream, unit


def _setup(seed=3, T=3000):
    w = World.make(seed=seed)
    e = w.biography(np.random.default_rng(seed))
    life = stream(w, e, Schedule(T=T, dormant_span=(0.3, 0.4)), seed)
    rw = Rewards.make(w, {0, 1, 2, 3}, seed)
    return w, e, life, rw


def test_rewards_base_is_common_and_open_themes_have_ties():
    w, _, _, rw = _setup()
    for k in range(w.cfg.n_concepts):
        row = rw.table[k]
        if k in rw.survival:
            assert sorted(row.tolist()) == [-1, -1, -1, 1]
        else:
            assert (row == 0.5).sum() == 2 and (row == 0).sum() == 2
    for (a, b), r in rw.bridge.items():   # the pair rewards what neither parent rewards
        best = int(np.argmax(r))
        assert not (rw.table[a][best] == rw.table[a].max() and rw.table[b][best] == rw.table[b].max())
    again = Rewards.make(w, {0, 1, 2, 3}, 3)
    assert np.allclose(again.table, rw.table)


def test_changed_world_swaps_good_actions_of_one_theme():
    _, _, _, rw = _setup()
    k = rw.open[0]
    ch = rw.changed(k)
    assert np.allclose(ch.table[k], 0.5 - rw.table[k])
    assert np.allclose(np.delete(ch.table, k, 0), np.delete(rw.table, k, 0))


def test_acting_agent_learns_to_survive_and_self_nuclei_are_born():
    w, _, life, rw = _setup()
    ag = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, lam=0.5)
    log = live(ag, life, rw, beta=0.0, seed=3)
    early = np.nanmean(log.survival_error[600:1100])
    late = np.nanmean(log.survival_error[-500:])
    assert late < early and late < 0.1
    assert ag.self_counts()["yo_nacidos"] >= 1
    s = ag.selves[0]
    assert s.kind == "yo" and len(s.parents) == 1
    assert any(e.kind == "birth_self" for e in ag.events)


def test_no_self_rule_means_no_self_nuclei_and_self_prediction_is_uniform():
    w, _, life, rw = _setup(T=1500)
    ag = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, self_rule=False)
    live(ag, life, rw, beta=0.0, seed=3)
    assert ag.selves == []
    assert np.allclose(ag.self_concept(w.protos), 0.0)


def test_mute_self_does_not_change_behaviour():
    w, _, life, rw = _setup(T=1500)
    a = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, lam=0.0, self_rule=True)
    b = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, lam=0.0, self_rule=False)
    la = live(a, life, rw, beta=0.0, seed=3)
    lb = live(b, life, rw, beta=0.0, seed=3)
    assert la.actions == lb.actions


def test_removing_the_self_destroys_it_and_permanent_removal_stops_rebirth():
    w, _, life, rw = _setup()
    ag = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, lam=0.5)
    live(ag, life[:2500], rw, beta=0.0, seed=3)
    assert ag.active_selves()
    gone = ag.without_self(permanent=True)
    assert gone.active_selves() == [] and ag.active_selves()   # the original is intact
    live(gone, life[2500:], rw, beta=0.0, seed=4)
    assert gone.selves == []
    regrow = ag.without_self(permanent=False)
    assert regrow.self_rule


def test_self_concept_follows_the_agents_own_habits():
    w, _, life, rw = _setup()
    ag = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, lam=0.5)
    log = live(ag, life, rw, beta=0.0, seed=3)
    sc = ag.self_concept(w.protos)
    assert sc.shape == (w.cfg.n_concepts, 4)
    for s in ag.active_selves():
        k = int(np.argmax(w.protos @ s.proto))
        acts = [a for a, c in zip(log.actions[-800:], log.concepts[-800:]) if c == (k,)]
        if len(acts) >= 10 and np.bincount(acts).max() / len(acts) > 0.8:
            assert np.argmax(sc[k]) == np.bincount(acts).argmax()


def test_constitution_acts_from_memory_and_its_self_is_text():
    w, e, life, rw = _setup(T=1500)
    c = ActingConstitution(w.cfg.dim, w.cfg.out_dim, unit(e @ w.protos), ControlParams(), seed=3)
    log = live(c, life, rw, beta=0.0, seed=3)
    assert len(c.A) == len(life) == len(c.X)
    assert np.nanmean(log.survival_error[-300:]) < np.nanmean(log.survival_error[:300])
    assert c.behaviour(w.protos).shape == (w.cfg.n_concepts, 4)


def test_helpers():
    from ia.estructura.accion import Log
    log = Log(reward=[0.5, 0.0, 1.0], actions=[1, 1, 2], concepts=[(4,), (4,), (5, 6)])
    assert reward_on(log, 4) == pytest.approx(0.25)
    log2 = Log(actions=[1] * 4 + [2], concepts=[(4,)] * 5)
    assert consistency(log2, [4]) == pytest.approx(0.8)


def test_step_is_not_used_for_acting_agents():
    w, _, life, _ = _setup(T=10)
    ag = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3)
    with pytest.raises(RuntimeError):
        ag.step(life[0].x, life[0].y)


def _e9_setup(seed=3, T=3000):
    from ia.estructura.mundo import WorldConfig
    w = World.make(WorldConfig(n_decoys=8), seed=seed)
    e = w.biography(np.random.default_rng(seed))
    life = stream(w, e, Schedule(T=T, dormant_span=(0.3, 0.4)), seed)
    base = Rewards.make(w, {0, 1, 2, 3}, seed, ties=False)
    return w, life, base


def test_base_without_ties_has_one_good_action_per_open_theme():
    _, _, base = _e9_setup()
    for k in base.open:
        assert (base.table[k] == base.table[k].max()).sum() == 1


def test_personal_environment_keeps_the_base_and_adds_own_contexts():
    w, _, base = _e9_setup()
    env, info = base.personal(w, 3)
    assert len(info["preferencias"]) == 2 and len(info["aversiones"]) >= 1
    in_avers = {k for pr in info["aversiones"] for k in pr}
    assert not set(info["preferencias"]) & in_avers
    for k in range(w.cfg.n_concepts):
        if k in info["preferencias"]:   # base-good kept, a neutral action now worth more
            assert env.table[k].max() == 1.0 and (env.table[k] == base.table[k].max()).any()
        else:
            assert np.allclose(env.table[k], base.table[k])
    for a, b in info["aversiones"]:      # alone still good; together, the base-good hurts
        r = env.bridge[(a, b)]
        for parent in (a, b):
            assert r[int(np.argmax(base.table[parent]))] == -1.0
    other, oinfo = base.personal(w, 3 + 500_000, exclude=info)
    assert oinfo != info
    assert np.allclose(base.table, Rewards.make(w, {0, 1, 2, 3}, 3, ties=False).table)


def test_value_bridges_are_born_only_when_switched_on():
    w, life, base = _e9_setup()
    env, info = base.personal(w, 3)
    on = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, value_bridges=True)
    off = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, value_bridges=False)
    live(on, life, env, 0.0, 3)
    live(off, life, env, 0.0, 3)
    assert any(e.kind == "birth_value_bridge" for e in on.events)
    assert not any(e.kind == "birth_value_bridge" for e in off.events)


def test_witnesses_help_early_and_trust_is_learned_by_parts():
    w, life, base = _e9_setup()
    env, info = base.personal(w, 3)
    other, _ = base.personal(w, 3 + 500_000, exclude=info)
    alone = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, value_bridges=True)
    told = ActingSelf(w.cfg.dim, w.cfg.out_dim, seed=3, value_bridges=True, n_witness=3)
    la = live(alone, life, env, 0.0, 3)
    lt = live(told, life, env, 0.0, 3, witnesses=[env, base, other])
    assert np.mean(lt.reward[600:2000]) > np.mean(la.reward[600:2000])
    assert len(told.trust) > 1   # one trust vector per nucleus, not one for everything
    t = np.array(list(told.trust.values()))
    assert t.shape[1] == 3 and np.all((t >= 0) & (t <= 1))
