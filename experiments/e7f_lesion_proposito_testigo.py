"""E7f: curva de lesión del yo combinado, y propósito y testigo para los puentes
(prerregistrado).

    python experiments/e7f_lesion_proposito_testigo.py --parte lesion
    python experiments/e7f_lesion_proposito_testigo.py --parte condiciones
    python experiments/e7f_lesion_proposito_testigo.py --parte condiciones --semillas 2

Criterios fijados antes de correr: docs/investigacion/yo_estructural.md, sección 15.
Escribe evaluaciones/e7/e7f_<parte>_<ts>.json y .md.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from ia.estructura import metricas as M
from ia.estructura.control import ConstitutionSelf
from ia.estructura.nucleos import Params, StructuralSelf

from e7_yo_estructural import BETA, CONTROL, OUT, T, World, schedule, stream, unit
from e7c_yo_distintivo import boot_ci

N_BIOS = 6
FRACS = (0.10, 0.25, 0.40, 0.50)
LESION_AT = T - 800
MODES = ("combinado_lento", "combinado")      # the first one decides
PRIMARY = MODES[0]
N_PURPOSE = 6
BUDGET = 4                                    # = contradictions planted in the world

CONDITIONS = {
    "sin_presupuesto": (Params(), False),
    "presupuesto": (Params(bridge_budget=BUDGET), False),
    "proposito": (Params(bridge_budget=BUDGET), True),
    "testigo": (Params(bridge_budget=BUDGET, witness=True), False),
    "proposito_y_testigo": (Params(bridge_budget=BUDGET, witness=True), True),
}
BASE = "presupuesto"


def self_of(agent, mode: str) -> np.ndarray:
    return agent.self_vector(mode) if isinstance(agent, StructuralSelf) else agent.self_vector()


def constitution(world: World, emphasis: np.ndarray, seed: int) -> ConstitutionSelf:
    return ConstitutionSelf(world.cfg.dim, world.cfg.out_dim, unit(emphasis @ world.protos),
                            CONTROL["constitucion"], seed=seed)


def purpose_of(world: World, seed: int) -> list[int]:
    rng = np.random.default_rng(seed + 31)
    return sorted(rng.choice(world.cfg.n_concepts, size=N_PURPOSE, replace=False).tolist())


# ---------------- part 1: lesion curve ----------------
def lesion_world(seed: int) -> dict:
    world = World.make(seed=seed)
    out: dict = {}
    for name in ("estructural", "constitucion"):
        earlier = {m: [] for m in MODES}
        final = {m: [] for m in MODES}
        rec = {f: {m: [] for m in MODES} for f in FRACS}
        rec_cos = {f: {m: [] for m in MODES} for f in FRACS}
        for b in range(N_BIOS):
            s = 1000 * seed + b
            emphasis = world.biography(np.random.default_rng(s))
            life = stream(world, emphasis, schedule(False), s)
            agent = (StructuralSelf(world.cfg.dim, world.cfg.out_dim, Params(), seed=s)
                     if name == "estructural" else constitution(world, emphasis, s))
            M.run(agent, life[: T - 1500])
            for m in MODES:
                earlier[m].append(self_of(agent, m))
            M.run(agent, life[T - 1500: LESION_AT])
            hurt = {f: agent.lesion(f, seed=s) for f in FRACS}
            M.run(agent, life[LESION_AT:])
            for m in MODES:
                final[m].append(self_of(agent, m))
            for f, h in hurt.items():
                M.run(h, life[LESION_AT:])
                for m in MODES:
                    v = self_of(h, m)
                    rec[f][m].append(v)
                    rec_cos[f][m].append(M.cos(v, final[m][-1]))
        r: dict = {}
        for m in MODES:
            r[m] = {"intacto": M.self_recognition(final[m], earlier[m])}
            for f in FRACS:
                r[m][f"{int(f * 100)}%"] = {
                    **M.self_recognition(rec[f][m], earlier[m]),
                    "recuperada": float(np.mean(rec_cos[f][m]))}
        out[name] = r
    return out


def decide_lesion(per_world: list[dict]) -> dict:
    res = {}
    for f in FRACS:
        k = f"{int(f * 100)}%"
        s = np.array([w["estructural"][PRIMARY][k]["margen"] for w in per_world])
        c = np.array([w["constitucion"][PRIMARY][k]["margen"] for w in per_world])
        lo, hi = boot_ci(s - c)
        acc = float(np.mean([w["estructural"][PRIMARY][k]["aciertos"] for w in per_world]))
        recv = float(np.mean([w["estructural"][PRIMARY][k]["recuperada"] for w in per_world]))
        c1, c2 = bool(lo > 0 and acc >= 0.95), bool(recv >= 0.90)
        res[k] = {"C1": c1, "diferencia_margen": float((s - c).mean()), "ic95": [lo, hi],
                  "aciertos": acc, "C2": c2, "recuperada": recv, "pasa": c1 and c2}
    broken = [k for k in res if not res[k]["pasa"]]
    res["punto_de_quiebre"] = broken[0] if broken else "ninguno hasta 50%"
    return res


# ---------------- part 2: purpose and witness ----------------
def bridges_by_purpose(agent: StructuralSelf, world: World, purpose: list[int]) -> dict:
    planted = {tuple(sorted(b)) for b in world.bridges}
    relevant = {b for b in planted if set(b) & set(purpose)}
    found, hits, spurious, total = set(), 0, 0, 0
    for n in agent.nuclei:
        if n.kind != "bridge":
            continue
        total += 1
        key = tuple(sorted({M.concept_of(world, agent.nuclei[k].proto) for k in n.parents}))
        if key in planted:
            hits += 1
            found.add(key)
        else:
            spurious += 1
    rr = len(found & relevant) / len(relevant) if relevant else float("nan")
    irr = planted - relevant
    ri = len(found & irr) / len(irr) if irr else float("nan")
    return {"puentes": total, "espurios": spurious,
            "precision": hits / total if total else float("nan"),
            "recall": len(found) / len(planted), "recall_relevante": rr,
            "recall_irrelevante": ri}


def conditions_world(seed: int) -> dict:
    world = World.make(seed=seed)
    purpose = purpose_of(world, seed)
    out: dict = {}
    names = list(CONDITIONS) + ["constitucion"]
    for name in names:
        bridges, earlier, final, recv = [], [], [], []
        for b in range(N_BIOS):
            s = 1000 * seed + b
            emphasis = world.biography(np.random.default_rng(s))
            life = stream(world, emphasis, schedule(False), s)
            if name == "constitucion":
                agent = constitution(world, emphasis, s)
            else:
                params, use_purpose = CONDITIONS[name]
                agent = StructuralSelf(world.cfg.dim, world.cfg.out_dim, params, seed=s,
                                       purpose=world.protos[purpose] if use_purpose else None)
            # the loop is on throughout: this is where false bridges appeared
            M.run(agent, life[: T - 1500], beta=BETA)
            earlier.append(self_of(agent, PRIMARY))
            M.run(agent, life[T - 1500: LESION_AT], beta=BETA)
            hurt = agent.lesion(0.25, seed=s)
            M.run(agent, life[LESION_AT:], beta=BETA)
            M.run(hurt, life[LESION_AT:], beta=BETA)
            final.append(self_of(agent, PRIMARY))
            recv.append(M.cos(self_of(hurt, PRIMARY), final[-1]))
            if isinstance(agent, StructuralSelf):
                bridges.append(bridges_by_purpose(agent, world, purpose))
        r = {"yo": {**M.self_recognition(final, earlier), "recuperada": float(np.mean(recv))}}
        if bridges:
            r["puentes"] = {k: float(np.nanmean([x[k] for x in bridges])) for k in bridges[0]}
        out[name] = r
    out["proposito"]["temas_del_proposito"] = purpose
    return out


def decide_conditions(per_world: list[dict]) -> dict:
    def arr(cond, key):
        return np.array([w[cond]["puentes"][key] for w in per_world])
    res = {}
    base_sp, base_rec, base_rel = arr(BASE, "espurios"), arr(BASE, "recall"), \
        arr(BASE, "recall_relevante")
    d = arr("testigo", "espurios") - base_sp
    lo, hi = boot_ci(d)
    rec_drop = float(base_rec.mean() - arr("testigo", "recall").mean())
    res["T1_testigo"] = {"pasa": bool(hi < 0 and rec_drop <= 0.10),
                         "diferencia_espurios": float(d.mean()), "ic95": [lo, hi],
                         "caida_recall": rec_drop}
    d = arr("proposito", "espurios") - base_sp
    lo, hi = boot_ci(d)
    rel_drop = float(np.nanmean(base_rel) - np.nanmean(arr("proposito", "recall_relevante")))
    res["T2_proposito"] = {"pasa": bool(hi < 0 and rel_drop <= 0.10),
                           "diferencia_espurios": float(d.mean()), "ic95": [lo, hi],
                           "caida_recall_relevante": rel_drop}
    return res


# ---------------- tables ----------------
def mean_sd(v) -> str:
    v = np.array(v, dtype=float)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"


def table_lesion(per_world: list[dict]) -> str:
    keys = ["intacto"] + [f"{int(f * 100)}%" for f in FRACS]
    lines = []
    for m in MODES:
        lines += [f"\n**lectura {m}**\n", "| | " + " | ".join(
            f"{a}, {k}" for a in ("estructural", "constitucion") for k in keys) + " |",
            "|" + "---|" * (2 * len(keys) + 1)]
        for row in ("aciertos", "margen", "recuperada"):
            cells = []
            for a in ("estructural", "constitucion"):
                for k in keys:
                    v = [w[a][m][k].get(row, np.nan) for w in per_world]
                    cells.append(mean_sd(v))
            lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_conditions(per_world: list[dict]) -> str:
    conds = list(CONDITIONS)
    keys = ("puentes", "espurios", "precision", "recall", "recall_relevante",
            "recall_irrelevante")
    lines = ["| métrica | " + " | ".join(conds) + " | constitucion |",
             "|" + "---|" * (len(conds) + 2)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(
            mean_sd([w[c]["puentes"][k] for w in per_world]) for c in conds) + " | — |")
    for k in ("aciertos", "margen", "recuperada"):
        lines.append(f"| yo: {k} | " + " | ".join(
            mean_sd([w[c]["yo"][k] for w in per_world]) for c in conds + ["constitucion"])
            + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", choices=("lesion", "condiciones"), required=True)
    ap.add_argument("--semillas", type=int, default=30)
    ap.add_argument("--desde", type=int, default=None)
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args()
    start = a.desde if a.desde is not None else (400 if a.parte == "lesion" else 500)
    seeds = list(range(start, start + a.semillas))
    t0 = time.time()
    fn = lesion_world if a.parte == "lesion" else conditions_world
    with Pool(a.procesos) as pool:
        per_world = pool.map(fn, seeds)
    if a.parte == "lesion":
        verdict, tab = decide_lesion(per_world), table_lesion(per_world)
    else:
        verdict, tab = decide_conditions(per_world), table_conditions(per_world)
    ts = int(time.time())
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"e7f_{a.parte}_{ts}"
    (OUT / f"{stem}.json").write_text(json.dumps(
        {"semillas": seeds, "por_mundo": per_world, "decision": verdict}, indent=1))
    md = (f"# E7f, {a.parte} ({len(seeds)} mundos x {N_BIOS} vidas)\n\n{tab}\n\n"
          f"## Decisión prerregistrada\n\n```\n"
          f"{json.dumps(verdict, indent=1, ensure_ascii=False)}\n```\n")
    (OUT / f"{stem}.md").write_text(md)
    print(md)
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
