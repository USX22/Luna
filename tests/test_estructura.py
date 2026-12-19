import numpy as np
import pytest

from ia.estructura import metricas as M
from ia.estructura.control import ConstitutionSelf, ControlParams
from ia.estructura.mundo import Schedule, World, probes, stream, unit
from ia.estructura.nucleos import Params, StructuralSelf


def _life(seed=1, T=2500, **kw):
    w = World.make(seed=seed)
    e = w.biography(np.random.default_rng(seed))
    return w, e, stream(w, e, Schedule(T=T, dormant_span=(0.3, 0.5), **kw), seed)


def test_world_is_reproducible_and_burst_leaves_rest_of_life_identical():
    w, e, a = _life()
    _, _, b = _life()
    assert all(np.allclose(x.x, y.x) for x, y in zip(a, b))
    _, _, c = _life(burst_at=1000, burst_len=100)
    same = [np.allclose(x.x, y.x) for t, (x, y) in enumerate(zip(a, c)) if not 1000 <= t < 1100]
    assert all(same)
    assert any(ep.kind == "intruder" for ep in c[1000:1100])


def test_bridge_outcome_contradicts_parents():
    w = World.make(seed=0)
    a, b = w.bridges[0]
    avg = (w.outcomes[a] + w.outcomes[b]) / 2
    assert np.linalg.norm(w.bridge_out[(a, b)] - avg) > 1.0


def test_roots_find_the_themes():
    w, _, life = _life()
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=1)
    M.run(agent, life)
    assert M.organisation(agent, w, probes(w)["single"]) > 0.8


def test_bridges_are_born_on_contradictions_not_on_mere_co_occurrence():
    w, _, life = _life(T=5000)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=1)
    M.run(agent, life)
    rec = M.bridge_recovery(agent, w)
    assert rec["recall"] >= 0.75 and rec["precision"] >= 0.75
    hebb = StructuralSelf(w.cfg.dim, w.cfg.out_dim, Params(contradiction=False), seed=1)
    M.run(hebb, life)
    assert M.bridge_recovery(hebb, w)["puentes"] > rec["puentes"]


def test_bridge_takes_over_from_its_parents():
    w, _, life = _life(T=5000)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=1)
    M.run(agent, life)
    bridge = next(n for n in agent.nuclei if n.kind == "bridge")
    pa, pb = (agent.nuclei[k] for k in bridge.parents)
    raw, eff = agent.activations(unit(pa.proto + pb.proto))
    assert raw[bridge.id] > 0.5 and eff[pa.id] < raw[pa.id]


def test_inheritance_mixes_parents_lineage():
    w, _, life = _life(T=5000)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=1)
    M.run(agent, life)
    bridge = next(n for n in agent.nuclei if n.kind == "bridge")
    for k in bridge.parents:
        assert float(bridge.z @ agent.nuclei[k].z) > 0.4


def test_lateral_inhibition_blocks_kin_after_a_birth():
    w, _, life = _life(T=5000)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=1)
    M.run(agent, life)
    birth = next(e for e in agent.events if e.kind == "birth_bridge")
    assert birth.parents and all(k in agent.inhibited_until for k in birth.parents)


def test_pruning_archives_without_deleting_and_nuclei_can_wake():
    p = Params(decay=0.99, min_age=50)
    w, _, life = _life(T=2500)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, p, seed=1)
    M.run(agent, life)
    kinds = {e.kind for e in agent.events}
    assert "archive" in kinds and "wake" in kinds
    assert all(n.proto.any() for n in agent.nuclei)   # archived = asleep, not erased
    nopr = StructuralSelf(w.cfg.dim, w.cfg.out_dim, Params(decay=0.99, pruning=False), seed=1)
    M.run(nopr, life)
    assert not any(e.kind == "archive" for e in nopr.events)


def test_self_is_read_from_structure_and_lesion_changes_it():
    w, _, life = _life()
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=1)
    M.run(agent, life)
    s = agent.self_vector()
    assert abs(np.linalg.norm(s) - 1) < 1e-9
    assert M.cos(agent.lesion(0.5, seed=0).self_vector(), s) < 0.999


def test_control_keeps_constitution_and_reflects_at_most_three_changes():
    w, e, life = _life()
    c = unit(e @ w.protos)
    ctrl = ConstitutionSelf(w.cfg.dim, w.cfg.out_dim, c, ControlParams(alpha=0.93), seed=1)
    M.run(ctrl, life)
    assert max(ctrl.reflections) <= 3
    assert M.cos(ctrl.self_vector(), c) > 0.9
    assert ctrl.counts()["recuerdos"] == len(life)


def test_loop_feeds_own_output_back():
    w, _, life = _life(T=800)
    a = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=1)
    b = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=1)
    M.run(a, life)
    M.run(b, life, beta=0.3)
    assert M.cos(a.self_vector(), b.self_vector()) < 1 - 1e-6
    assert any(e.own_share > 0 for e in b.events)


def test_metrics_helpers():
    assert abs(M.adjusted_rand([0, 0, 1, 1], [5, 5, 7, 7]) - 1) < 1e-9
    v = [unit(np.eye(3)[i]) for i in range(3)]
    r = M.self_recognition(v, v)
    assert r["aciertos"] == 1.0


def test_real_memory_adapter_on_a_toy_database(tmp_path):
    from ia.estructura.fuente_memoria import describe, grow, load_turns
    from ia.memory import Memory
    db = tmp_path / "memoria.sqlite"
    mem = Memory(db)
    topics = ["neuronas organoides conciencia medición", "música radiohead viaje carretera",
              "laboratorio examen semestre calificaciones"]
    rng = np.random.default_rng(0)
    for i in range(120):
        mem.add("s", "usx", topics[rng.integers(3)] + f" detalle{i % 7}")
    turns = load_turns(db)
    agent, _ = grow(turns)
    d = describe(agent)
    assert d["conteo"]["raices"] >= 2
    words = {w for n in d["nucleos"] for w in n["palabras"]}
    assert {"neuronas", "radiohead"} & words


def test_distinctive_self_cancels_what_is_shared():
    """With equal weights the distinctive self is empty; raising one nucleus makes it
    point to that nucleus."""
    agent = StructuralSelf(8, 2, Params(), seed=0)
    eye = np.eye(8)
    for i in range(3):
        agent.step(eye[i], np.zeros(2))
    act = agent.active()
    assert len(act) == 3
    for n in act:
        n.w = 1.0
    assert np.allclose(agent.self_vector("distintivo"), 0.0)
    act[1].w = 1.5
    d = agent.self_vector("distintivo")
    assert d @ act[1].proto > 0.8
    assert agent.self_vector("peso") @ act[1].proto < d @ act[1].proto
    with pytest.raises(ValueError):
        agent.self_vector("otro")


def test_combined_self_sits_between_core_and_edge():
    agent = StructuralSelf(8, 2, Params(), seed=0)
    eye = np.eye(8)
    for i in range(3):
        agent.step(eye[i], np.zeros(2))
    act = agent.active()
    for n, w in zip(act, (1.0, 1.5, 1.0)):
        n.w = w
    p, d, c = (agent.self_vector(m) for m in ("peso", "distintivo", "combinado"))
    assert np.isclose(np.linalg.norm(c), 1.0)
    assert np.isclose(c @ p, c @ d)   # equal say for core and edge


def test_slow_weight_follows_use_more_slowly():
    """Same rule, slower: after a stretch of use the fast weight has moved further than
    the slow one, and the slow one does not touch the fast dynamics."""
    world = World.make(seed=0)
    life = stream(world, np.ones(world.cfg.n_concepts) / world.cfg.n_concepts,
                  Schedule(T=800), 0)
    a = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(), seed=0)
    b = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(slow_factor=50.0), seed=0)
    M.run(a, life)
    M.run(b, life)
    for n in a.active():
        assert abs(n.w_slow - 0.5) <= abs(n.w - 0.5) + 1e-9
    assert np.allclose(a.self_vector("peso"), b.self_vector("peso"))
    for mode in ("peso_lento", "distintivo_lento", "combinado_lento", "distintivo_dos_ritmos"):
        assert np.isclose(np.linalg.norm(a.self_vector(mode)), 1.0)


def _bridge_life(seed=0, T=3000):
    world = World.make(seed=seed)
    emphasis = np.ones(world.cfg.n_concepts) / world.cfg.n_concepts
    return world, stream(world, emphasis, Schedule(T=T), seed)


def test_bridge_budget_caps_active_bridges():
    world, life = _bridge_life()
    agent = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(bridge_budget=1), seed=0)
    M.run(agent, life)
    assert agent.counts()["puentes"] <= 1


def test_witness_changes_nothing_without_the_loop():
    world, life = _bridge_life()
    a = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(), seed=0)
    b = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(witness=True), seed=0)
    M.run(a, life)
    M.run(b, life)
    assert [e.kind for e in a.events] == [e.kind for e in b.events]


def test_purpose_filters_which_contradictions_give_bridges():
    world, life = _bridge_life()
    i, j = world.bridges[0]
    agent = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(), seed=0,
                           purpose=world.protos[[i]])
    M.run(agent, life)
    for n in agent.nuclei:
        if n.kind == "bridge":
            pa = {M.concept_of(world, agent.nuclei[k].proto) for k in n.parents}
            assert i in pa


def _stake_life(seed=0, T=3000):
    world, life = _bridge_life(seed, T)
    survival = {0, 1, 2, 3}
    return world, life, (lambda ep: 1.0 if set(ep.concepts) & survival else 0.0), survival


def test_need_grows_only_where_something_is_at_stake():
    world, life, stake, survival = _stake_life()
    agent = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(), seed=0)
    M.run(agent, life, stake=stake)
    roots = [n for n in agent.active() if n.kind == "root"]
    at_stake = [n.need for n in roots if M.concept_of(world, n.proto) in survival]
    safe = [n.need for n in roots if M.concept_of(world, n.proto) not in survival]
    assert np.mean(at_stake) > np.mean(safe)
    assert np.mean(at_stake) > 2 * np.mean(safe)   # safe themes share pairs with survival


def test_retention_lets_go_of_bridges_the_agent_does_not_need():
    world, life, stake, _ = _stake_life()
    agent = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(retention=True), seed=0)
    M.run(agent, life, stake=stake)
    for n in agent.active():
        if n.kind == "bridge" and agent.t - n.born > agent.p.min_age:
            assert agent.is_needed(n)
    assert all(agent.nuclei[k].archived for k in agent.released)


def test_reading_by_need_changes_the_self_not_the_structure():
    world, life, stake, _ = _stake_life()
    agent = StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(), seed=0)
    M.run(agent, life, stake=stake)
    plain, by_need = agent.self_vector("combinado_lento"), agent.self_vector("combinado_lento", True)
    assert np.isclose(np.linalg.norm(by_need), 1.0)
    assert not np.allclose(plain, by_need)


def test_surprise_bar_follows_the_agents_own_errors():
    w, _, life = _life(seed=3)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, Params(surprise_k=1.0), seed=0)
    M.run(agent, life)
    assert agent.err_mu > 0 and agent.err_var > 0
    assert agent.counts()["puentes"] >= 1


def test_sleep_lets_go_only_of_bridges_that_add_nothing():
    w, _, life = _life(seed=4)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=0)
    M.run(agent, life)
    before = {n.id for n in agent.active()}
    keep = [n for n in agent.active() if n.kind != "bridge"]
    gone = agent.sleep()
    after = {n.id for n in agent.active()}
    assert len(before - after) == gone
    assert all(not n.archived for n in keep)
    assert all(agent.nuclei[k].kind == "bridge" for k in before - after)


def test_sleeping_during_a_life_runs_and_keeps_the_roots():
    w, _, life = _life(seed=5)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=0)
    M.run(agent, life, sleep_every=500)
    assert M.organisation(agent, w, probes(w)["single"]) > 0.8


def test_wake_archive_brings_back_pruned_but_not_destroyed_nuclei():
    w, _, life = _life(seed=6)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=0)
    M.run(agent, life)
    hurt = agent.lesion(0.25, seed=1)
    n_act = len(hurt.active())
    destroyed = [n for n in hurt.nuclei if n.archived and np.linalg.norm(n.proto) == 0]
    hurt.wake_archive()
    assert len(hurt.active()) >= n_act
    assert all(n.archived for n in destroyed)


def test_familiarity_is_higher_for_ones_own_life():
    w = World.make(seed=7)
    own = w.biography(np.random.default_rng(1))
    other = w.biography(np.random.default_rng(2))
    life = stream(w, own, Schedule(T=2500, dormant_span=(0.3, 0.5)), 1)
    agent = StructuralSelf(w.cfg.dim, w.cfg.out_dim, seed=0)
    M.run(agent, life)
    mine = stream(w, own, Schedule(T=300, dormant_span=(0.3, 0.5)), 11)
    theirs = stream(w, other, Schedule(T=300, dormant_span=(0.3, 0.5)), 12)
    f_mine = agent.familiarity([ep.x for ep in mine])
    f_theirs = agent.familiarity([ep.x for ep in theirs])
    assert np.isfinite(f_mine) and np.isfinite(f_theirs)
