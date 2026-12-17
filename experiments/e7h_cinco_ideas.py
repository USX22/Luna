"""E7h: las cinco ideas, prerregistradas juntas (sección 18 de yo_estructural.md).

    python experiments/e7h_cinco_ideas.py               # 30 mundos nuevos x 6 vidas
    python experiments/e7h_cinco_ideas.py --semillas 2  # prueba rápida

Todas con el bucle encendido (beta 0.3), contra la referencia actual (presupuesto 4,
yo combinado lento) y contra la constitución.
  1) sorpresa: sin presupuesto; el umbral para que nazca un puente sale de la sorpresa
     propia del agente (media + 1 desviación de sus errores), no del número real.
  2) testigo_retencion: testigo y retención juntos.
  3) despertar: a la copia lesionada se le despierta el archivo (lo podado por desuso).
  4) sueno: cada 500 experiencias, una pausa sin entrada que repasa y poda puentes.
  5) autorreconocimiento: ¿siente más familiares huellas nuevas de su propia vida que
     de las vidas de otros agentes del mismo mundo?
Escribe evaluaciones/e7/e7h_<ts>.json y .md.
"""
from __future__ import annotations

import numpy as np

from ia.estructura import metricas as M
from ia.estructura.mundo import Schedule
from ia.estructura.nucleos import Params, StructuralSelf

from e7_yo_estructural import BETA, T, World, schedule, stream
from e7c_yo_distintivo import boot_ci
from e7f_lesion_proposito_testigo import BUDGET, N_BIOS, constitution
from e7g_proposito_necesidad import (MODE, LESION_AT, REF, end_bridges, main as run_main,
                                     mean_sd, summarise, survival_of)
import e7g_proposito_necesidad as G

SURPRISE_K = 1.0
SLEEP_EVERY = 500
TRACE = 300

# name -> (params, sleep_every)
AGENTS = {
    REF: (Params(bridge_budget=BUDGET), None),
    "sorpresa": (Params(surprise_k=SURPRISE_K), None),
    "testigo_retencion": (Params(bridge_budget=BUDGET, witness=True, retention=True), None),
    "sueno": (Params(bridge_budget=BUDGET), SLEEP_EVERY),
}
WAKE = "despertar"          # the reference agent's lesioned copy, archive woken
HURT_REF = "lesion_sola"    # the same copy without waking (its pair)
NAMES = (REF, "sorpresa", "testigo_retencion", "sueno", WAKE, HURT_REF, "constitucion")


def trace(world, emphasis, seed) -> list[np.ndarray]:
    sch = Schedule(T=TRACE, dormant=(), childhood=0)
    return [ep.x for ep in stream(world, emphasis, sch, seed)]


def const_familiarity(agent, xs) -> float:
    """The constitution's memory: how close each experience is to its nearest memory."""
    if len(agent.X) == 0:
        return 0.0
    return float(np.mean([np.max(agent.X @ x) for x in xs]))


def live(world, seed, b, survival, make, sleep_every, readers, wake=False):
    s = 1000 * seed + b
    emphasis = world.biography(np.random.default_rng(s))
    life = stream(world, emphasis, schedule(False), s)
    stake = (lambda ep: 1.0 if set(ep.concepts) & survival else 0.0)
    agent = make(s)
    kw = dict(beta=BETA, stake=stake, sleep_every=sleep_every)
    snaps, t = {}, 0
    for mark in (T - 1500, T - 1000, LESION_AT):
        M.run(agent, life[t:mark], **kw)
        t = mark
        snaps[mark] = readers(agent)
    hurt = agent.lesion(0.25, seed=s)
    woken, n_woken = None, 0
    if wake:
        woken = copy_of(hurt)
        n_woken = woken.wake_archive()
    for a in (agent, hurt) + ((woken,) if woken is not None else ()):
        M.run(a, life[t:], **kw)
    return emphasis, agent, snaps, hurt, woken, n_woken


def copy_of(agent):
    import copy
    return copy.deepcopy(agent)


def one_world(seed: int) -> dict:
    world = World.make(seed=seed)
    survival = survival_of(world, seed)
    out: dict = {}
    read = (lambda a: a.self_vector(MODE))
    for name, (params, sleep_every) in AGENTS.items():
        is_ref = name == REF
        acc = {"e": [], "c": [], "f": [], "r": []}
        hurt_f, woken_f, woken_r, n_w = [], [], [], []
        bridges, emph, agents = [], [], []
        for b in range(N_BIOS):
            emphasis, agent, snaps, hurt, woken, nw = live(
                world, seed, b, survival,
                lambda s: StructuralSelf(world.cfg.dim, world.cfg.out_dim, params, seed=s),
                sleep_every, read, wake=is_ref)
            final = read(agent)
            acc["e"].append(snaps[T - 1500]); acc["c"].append(snaps[T - 1000])
            acc["f"].append(final); acc["r"].append(M.cos(read(hurt), final))
            bridges.append(end_bridges(agent, world))
            if is_ref:
                hurt_f.append(read(hurt))
                woken_f.append(read(woken))
                woken_r.append(M.cos(read(woken), final))
                n_w.append(nw)
                emph.append(emphasis); agents.append(agent)
        br = {k: float(np.mean([x[k] for x in bridges])) for k in bridges[0]}
        out[name] = {"yo": summarise(acc["e"], acc["c"], acc["f"], acc["r"]), "puentes": br}
        if is_ref:
            out[HURT_REF] = {"yo": summarise(acc["e"], acc["c"], hurt_f, acc["r"])}
            out[WAKE] = {"yo": summarise(acc["e"], acc["c"], woken_f, woken_r),
                         "despertados_por_vida": float(np.mean(n_w))}
            out["autorreconocimiento"] = {"estructural": recognise(
                world, seed, emph, agents, lambda a, xs: a.familiarity(xs))}
    acc = {"e": [], "c": [], "f": [], "r": []}
    hurt_f, emph, agents = [], [], []
    for b in range(N_BIOS):
        emphasis, agent, snaps, hurt, _, _ = live(
            world, seed, b, survival, lambda s, b=b: constitution(
                world, world.biography(np.random.default_rng(s)), s),
            None, lambda a: a.self_vector())
        final = agent.self_vector()
        acc["e"].append(snaps[T - 1500]); acc["c"].append(snaps[T - 1000])
        acc["f"].append(final); acc["r"].append(M.cos(hurt.self_vector(), final))
        hurt_f.append(hurt.self_vector())
        emph.append(emphasis); agents.append(agent)
    out["constitucion"] = {"yo": summarise(acc["e"], acc["c"], acc["f"], acc["r"])}
    out["constitucion_lesionada"] = {"yo": summarise(acc["e"], acc["c"], hurt_f, acc["r"])}
    out["autorreconocimiento"]["constitucion"] = recognise(
        world, seed, emph, agents, const_familiarity)
    return out


def recognise(world, seed, emphases, agents, fam) -> dict:
    """Each agent sees a new trace of its own life and of every other life in the world;
    a pair is right when its own trace feels more familiar than the other's."""
    traces = [trace(world, e, 777_000 + 1000 * seed + i) for i, e in enumerate(emphases)]
    right, total = 0, 0
    for i, a in enumerate(agents):
        f = [fam(a, xs) for xs in traces]
        for j in range(len(agents)):
            if j != i:
                right += f[i] > f[j]
                total += 1
    return {"aciertos": right / total}


def decide(per_world: list[dict]) -> dict:
    def arr(c, group, key):
        return np.array([w[c][group][key] for w in per_world])
    res: dict = {}
    base = G.decide(per_world, conditions=("testigo_retencion", "sueno"), ref=REF)
    res.update({"2_testigo_retencion": base["testigo_retencion"], "4_sueno": base["sueno"]})
    # 1) surprise: no worse than the fixed budget (non-inferiority), recall kept, C1, C2
    s = G.decide(per_world, conditions=("sorpresa",), ref=REF)["sorpresa"]
    d = arr("sorpresa", "puentes", "espurios_final") - arr(REF, "puentes", "espurios_final")
    lo, hi = boot_ci(d)
    drop = s["B_puentes"]["caida_recall"]
    b_ok = bool(hi < 1.0 and drop <= 0.10)
    s["B_puentes"] = {"pasa": b_ok, "diferencia_espurios": float(d.mean()), "ic95": [lo, hi],
                      "caida_recall": drop, "regla": "no inferior: IC alto < 1 puente"}
    s["pasa"] = b_ok and s["C1"]["pasa"] and s["C2"]["pasa"]
    res["1_sorpresa"] = s
    # 3) waking the archive after a lesion
    m_w = arr(WAKE, "yo", "margen")
    m_h = arr(HURT_REF, "yo", "margen")
    m_c = arr("constitucion_lesionada", "yo", "margen")
    lo1, hi1 = boot_ci(m_w - m_h)
    lo2, hi2 = boot_ci(m_w - m_c)
    acc_w = float(arr(WAKE, "yo", "aciertos").mean())
    rec_w = float(arr(WAKE, "yo", "recuperada").mean())
    vuelve = bool(lo1 > 0)
    c1 = bool(lo2 > 0 and acc_w >= 0.95)
    c2 = bool(rec_w >= 0.90)
    res["3_despertar"] = {"pasa": vuelve and c1 and c2,
                          "vuelve_distincion": {"pasa": vuelve,
                                                "diferencia_margen": float((m_w - m_h).mean()),
                                                "ic95": [lo1, hi1]},
                          "C1_vs_constitucion_lesionada": {
                              "pasa": c1, "diferencia_margen": float((m_w - m_c).mean()),
                              "ic95": [lo2, hi2], "aciertos": acc_w},
                          "C2": {"pasa": c2, "recuperada": rec_w}}
    # 5) self-recognition by familiarity
    a_s = np.array([w["autorreconocimiento"]["estructural"]["aciertos"] for w in per_world])
    a_c = np.array([w["autorreconocimiento"]["constitucion"]["aciertos"] for w in per_world])
    lo5, hi5 = boot_ci(a_s - 0.5)
    lo6, hi6 = boot_ci(a_s - a_c)
    ok5 = bool(a_s.mean() >= 0.80 and lo5 > 0)
    res["5_autorreconocimiento"] = {
        "pasa": ok5, "aciertos": float(a_s.mean()), "ic95_sobre_azar": [lo5, hi5],
        "secundario_vs_constitucion": {"aciertos_constitucion": float(a_c.mean()),
                                       "diferencia": float((a_s - a_c).mean()),
                                       "ic95": [lo6, hi6]}}
    return res


_base_table = G.table


def table(per_world: list[dict], names) -> str:
    out = _base_table(per_world, names)
    a = [w["autorreconocimiento"] for w in per_world]
    out += ("\n\n| autorreconocimiento | estructural | constitución |\n|---|---|---|\n"
            f"| aciertos | {mean_sd([x['estructural']['aciertos'] for x in a])} | "
            f"{mean_sd([x['constitucion']['aciertos'] for x in a])} |")
    return out


if __name__ == "__main__":
    import os
    from pathlib import Path
    if os.environ.get("E7_SALIDA"):   # e.g. the smoke run, outside the repo
        G.OUT = Path(os.environ["E7_SALIDA"])
    G.table = table
    run_main(one_world, decide, NAMES + ("constitucion_lesionada",), "e7h", 700,
             "E7h: cinco ideas")
