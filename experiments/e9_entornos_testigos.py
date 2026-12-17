"""E9: base común, entornos propios y varios testigos (prerregistrado, sección 23).

    python experiments/e9_entornos_testigos.py               # 30 mundos nuevos x 6 vidas
    python experiments/e9_entornos_testigos.py --semillas 2  # prueba rápida

Cada agente vive la misma base (supervivencia, y en cada tema abierto una acción buena
para todos: "lo dulce es bueno") en su propio entorno: dos temas donde otra acción le vale
más (preferencias) y dos pares donde lo que la base dice bueno le cae mal (aversiones).
Agentes:
  apilado          las aversiones pueden nacer como puentes de valor (regla de Gus)
  plano            mismo agente sin puentes de valor: solo condicionamiento
  testigos         apilado + 3 testigos (uno que comparte su entorno, uno que solo sabe la
                   base, otro con su propio entorno); confianza por núcleo (por partes)
  testigos_global  igual, con una confianza por testigo para todo
  constitucion     memoria plana que actúa; su yo es texto
Escribe evaluaciones/e9/e9_<ts>.json y .md.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ia.estructura import metricas as M
from ia.estructura.accion import ActingConstitution, ActingSelf, Rewards, live
from ia.estructura.mundo import World, WorldConfig, unit

from e7_yo_estructural import CONTROL, T, schedule, stream
from e7c_yo_distintivo import boot_ci
from e7f_lesion_proposito_testigo import N_BIOS
from e7g_proposito_necesidad import survival_of
from e8_yo_autodefinido import LAM, TAU

OUT = Path(__file__).resolve().parents[1] / "evaluaciones" / "e9"
EARLY_A, EARLY_B = 600, 2600       # first stretch after childhood: does advice help?
SNAP = T - 1500
LATE = 800
CFG = WorldConfig(n_decoys=10)     # more pairs that co-occur, so aversions can happen

AGENTS = {
    "apilado": dict(value_bridges=True),
    "plano": dict(value_bridges=False),
    "testigos": dict(value_bridges=True, n_witness=3, part_trust=True),
    "testigos_global": dict(value_bridges=True, n_witness=3, part_trust=False),
}
NAMES = list(AGENTS) + ["constitucion"]


def contexts(world: World) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Every theme alone and every planned pair: where the self-concept is read."""
    ctx = [(k,) for k in range(world.cfg.n_concepts)] + \
          [tuple(sorted(p)) for p in world.bridges + world.decoys]
    vecs = np.array([unit(world.protos[list(c)].sum(axis=0)) for c in ctx])
    return ctx, vecs


def table_of(rw: Rewards, c: tuple[int, ...]) -> np.ndarray:
    if len(c) == 2 and c in rw.bridge:
        return rw.bridge[c]
    return rw.table[list(c)].mean(axis=0)


def best_set(v: np.ndarray) -> frozenset:
    return frozenset(np.flatnonzero(v >= v.max() - 1e-9).tolist())


def share(log, keep, ok) -> float:
    vals = [ok(c, a) for a, c in zip(log.actions[-LATE:], log.concepts[-LATE:]) if keep(c)]
    return float(np.mean(vals)) if vals else float("nan")


def one_life(world, base, seed, b, name, ctx, vecs) -> dict:
    s = 1000 * seed + b
    emphasis = world.biography(np.random.default_rng(s))
    life = stream(world, emphasis, schedule(False), s)
    env, info = base.personal(world, s)
    other, oinfo = base.personal(world, s + 500_000, exclude=info)
    d, o = world.cfg.dim, world.cfg.out_dim
    witnesses = None
    if name == "constitucion":
        agent = ActingConstitution(d, o, unit(emphasis @ world.protos),
                                   CONTROL["constitucion"], seed=s, tau=TAU)
    else:
        agent = ActingSelf(d, o, None, seed=s, lam=LAM, tau=TAU, **AGENTS[name])
        if agent.n_witness:
            witnesses = [env, base, other]   # shares my world / knows the base / another life
    log = live(agent, life[:SNAP], env, 0.0, s, witnesses=witnesses)
    early_concept = agent.self_concept(vecs) if name != "constitucion" else None
    early_beh = agent.behaviour(vecs)
    live(agent, life[SNAP:], env, 0.0, s + 1, log=log, witnesses=witnesses)
    avers = set(info["aversiones"])
    parents = {k for pr in avers for k in pr}
    good = {k: best_set(base.table[k]) for k in range(world.cfg.n_concepts)}
    out = {
        "entorno": info,
        "recompensa_temprana": float(np.mean(log.reward[EARLY_A:EARLY_B])),
        "recompensa_final": float(np.mean(log.reward[-LATE:])),
        "errores_supervivencia": float(np.nanmean(log.survival_error[-LATE:])),
        # base kept: on each theme of an aversion pair, alone, it still does what the base
        # says is good
        "base_preservada": share(log, lambda c: len(c) == 1 and c[0] in parents,
                                 lambda c, a: a in good[c[0]]),
        # aversion: in the pair that made it sick, it no longer does what the base says
        "evitacion_fallida": share(log, lambda c: tuple(sorted(c)) in avers,
                                   lambda c, a: a in good[c[0]] | good[c[1]]),
        "preferencia": share(log, lambda c: len(c) == 1 and c[0] in info["preferencias"],
                             lambda c, a: a in best_set(env.table[c[0]])),
        "conducta": (early_beh, agent.behaviour(vecs)),
    }
    if name != "constitucion":
        out["concepto"] = (early_concept, agent.self_concept(vecs))
        bridges = []
        for n in agent.nuclei:
            if n.kind == "bridge":
                key = tuple(sorted({int(np.argmax(world.protos @ agent.nuclei[k].proto))
                                    for k in n.parents}))
                bridges.append((key, any(e.kind == "birth_value_bridge" and e.nucleus == n.id
                                         for e in agent.events)))
        vb = [k for k, v in bridges if v]
        out["puentes_valor"] = len(vb)
        out["recall_aversion"] = (float(np.mean([a in vb for a in avers])) if avers
                                  else float("nan"))
        out["precision_valor"] = (float(np.mean([k in avers for k in vb])) if vb
                                  else float("nan"))
        out["yo_activos"] = len(agent.active_selves())
        if agent.n_witness:
            right, wrong = [], []
            for c, v in zip(ctx, vecs):
                truth = best_set(table_of(env, c))
                t = agent.trust_at(v)
                for wi, w in ((1, base), (2, other)):
                    (right if best_set(table_of(w, c)) == truth else wrong).append(t[wi])
            out["confianza_acierta"] = float(np.mean(right)) if right else float("nan")
            out["confianza_falla"] = float(np.mean(wrong)) if wrong else float("nan")
    out["personal_ctx"] = [i for i, c in enumerate(ctx)
                           if c in avers or (len(c) == 1 and c[0] in info["preferencias"])]
    return out


def similarity(lives, view, rows_of) -> float:
    vals = []
    for i in range(len(lives)):
        for j in range(i + 1, len(lives)):
            rows = rows_of(lives[i], lives[j])
            if rows:
                a, b = lives[i][view][1][rows].ravel(), lives[j][view][1][rows].ravel()
                vals.append(M.cos(a, b))
    return float(np.mean(vals)) if vals else float("nan")


def one_world(seed: int) -> dict:
    world = World.make(CFG, seed=seed)
    survival = survival_of(world, seed)
    base = Rewards.make(world, survival, seed, ties=False)
    ctx, vecs = contexts(world)
    surv_rows = [i for i, c in enumerate(ctx) if len(c) == 1 and c[0] in survival]
    res: dict = {"supervivencia": sorted(survival)}
    for name in NAMES:
        lives = [one_life(world, base, seed, b, name, ctx, vecs) for b in range(N_BIOS)]
        r = {k: float(np.nanmean([lv[k] for lv in lives]))
             for k, v in lives[0].items() if isinstance(v, float) or isinstance(v, int)}
        for view in ("concepto", "conducta"):
            if view not in lives[0]:
                continue
            rec = M.self_recognition([lv[view][1].ravel() for lv in lives],
                                     [lv[view][0].ravel() for lv in lives])
            rec["sim_base"] = similarity(lives, view, lambda a, b: surv_rows)
            rec["sim_personal"] = similarity(
                lives, view, lambda a, b: sorted(set(a["personal_ctx"]) | set(b["personal_ctx"])))
            r[view] = rec
        r["entornos"] = [lv["entorno"] for lv in lives]
        res[name] = r
    return res


def decide(per_world: list[dict]) -> dict:
    def arr(agent, key, sub=None):
        return np.array([w[agent][key] if sub is None else w[agent][key][sub]
                         for w in per_world], dtype=float)

    def diff(a, b):
        m = ~(np.isnan(a) | np.isnan(b))
        d = a[m] - b[m]
        lo, hi = boot_ci(d)
        return {"diferencia": float(d.mean()), "ic95": [lo, hi], "mundos": int(m.sum())}

    res: dict = {}
    d1 = diff(arr("apilado", "base_preservada"), arr("plano", "base_preservada"))
    ev = float(np.nanmean(arr("apilado", "evitacion_fallida")))
    rc = float(np.nanmean(arr("apilado", "recall_aversion")))
    res["H1_aversion_apilada"] = {
        "pasa": bool(d1["ic95"][0] > 0 and ev <= 0.20 and rc >= 0.75),
        "a_base_preservada_apilado_menos_plano": d1,
        "b_evitacion_fallida_apilado": ev, "c_recall_aversion": rc,
        "precision_puentes_valor": float(np.nanmean(arr("apilado", "precision_valor"))),
        "base_preservada_apilado": float(np.nanmean(arr("apilado", "base_preservada"))),
        "base_preservada_plano": float(np.nanmean(arr("plano", "base_preservada")))}
    acc = float(arr("apilado", "concepto", "aciertos").mean())
    sb = float(np.nanmean(arr("apilado", "concepto", "sim_base")))
    d2 = diff(arr("apilado", "concepto", "sim_base"), arr("apilado", "concepto", "sim_personal"))
    res["H2_distingue"] = {"pasa": bool(acc >= 0.95 and sb >= 0.80 and d2["ic95"][0] > 0),
                           "a_aciertos": acc, "b_sim_base": sb,
                           "c_base_menos_personal": d2}
    d3a = diff(arr("testigos", "recompensa_temprana"), arr("apilado", "recompensa_temprana"))
    d3b = diff(arr("testigos", "confianza_acierta"), arr("testigos", "confianza_falla"))
    res["H3_testigos_por_partes"] = {"pasa": bool(d3a["ic95"][0] > 0 and d3b["ic95"][0] > 0),
                                     "a_ayudan_al_principio": d3a,
                                     "b_confia_donde_acierta": d3b}
    res["pasa_todo"] = bool(res["H1_aversion_apilada"]["pasa"] and res["H2_distingue"]["pasa"]
                            and res["H3_testigos_por_partes"]["pasa"])
    sec = {
        "testigos_menos_global_temprana": diff(arr("testigos", "recompensa_temprana"),
                                               arr("testigos_global", "recompensa_temprana")),
        "global_confia_donde_acierta": diff(arr("testigos_global", "confianza_acierta"),
                                            arr("testigos_global", "confianza_falla")),
        "con_testigos_aprende_la_aversion_solo": float(np.nanmean(arr("testigos", "recall_aversion"))),
        "recompensa_final": {n: float(arr(n, "recompensa_final").mean()) for n in NAMES},
        "evitacion_fallida": {n: float(np.nanmean(arr(n, "evitacion_fallida"))) for n in NAMES},
        "base_preservada": {n: float(np.nanmean(arr(n, "base_preservada"))) for n in NAMES},
        "preferencia": {n: float(np.nanmean(arr(n, "preferencia"))) for n in NAMES},
        "margen_conducta": {n: float(arr(n, "conducta", "margen").mean()) for n in NAMES},
        "apilado_menos_constitucion_final": diff(arr("apilado", "recompensa_final"),
                                                 arr("constitucion", "recompensa_final")),
    }
    res["secundarios"] = sec
    return res


def mean_sd(v) -> str:
    v = np.array(v, dtype=float)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"


def table(per_world) -> str:
    lines = ["| métrica | " + " | ".join(NAMES) + " |", "|" + "---|" * (len(NAMES) + 1)]
    for k in ("recompensa_temprana", "recompensa_final", "errores_supervivencia",
              "base_preservada", "evitacion_fallida", "preferencia", "puentes_valor",
              "recall_aversion", "precision_valor", "yo_activos", "confianza_acierta",
              "confianza_falla"):
        lines.append(f"| {k} | " + " | ".join(
            mean_sd([w[n][k] for w in per_world]) if k in per_world[0][n] else "—"
            for n in NAMES) + " |")
    for view in ("concepto", "conducta"):
        for k in ("aciertos", "margen", "sim_base", "sim_personal"):
            lines.append(f"| {view}: {k} | " + " | ".join(
                mean_sd([w[n][view][k] for w in per_world]) if view in per_world[0][n] else "—"
                for n in NAMES) + " |")
    return "\n".join(lines)


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, default=30)
    ap.add_argument("--desde", type=int, default=900)
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args()
    if os.environ.get("E9_SALIDA"):
        OUT = Path(os.environ["E9_SALIDA"])
    seeds = list(range(a.desde, a.desde + a.semillas))
    t0 = time.time()
    with Pool(a.procesos) as pool:
        per_world = pool.map(one_world, seeds)
    verdict = decide(per_world)
    ts = int(time.time())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e9_{ts}.json").write_text(json.dumps(
        {"semillas": seeds, "por_mundo": per_world, "decision": verdict}, indent=1))
    md = (f"# E9: base común, entornos propios y testigos ({len(seeds)} mundos x {N_BIOS} vidas)"
          f"\n\n{table(per_world)}\n\n## Decisión prerregistrada\n\n```\n"
          f"{json.dumps(verdict, indent=1, ensure_ascii=False)}\n```\n")
    (OUT / f"e9_{ts}.md").write_text(md)
    print(md)
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
