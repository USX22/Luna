"""E7g: propósito como necesidad de seguir existiendo (prerregistrado).

    python experiments/e7g_proposito_necesidad.py               # 30 mundos nuevos x 6 vidas
    python experiments/e7g_proposito_necesidad.py --semillas 2  # prueba rápida

El mundo marca algunos temas como de supervivencia: equivocarse ahí le cuesta al agente.
El agente no recibe esa lista; aprende la "necesidad" de cada núcleo de sus propios errores
cuando algo estaba en juego. Criterios: docs/investigacion/yo_estructural.md, sección 17.
Escribe evaluaciones/e7/e7g_<ts>.json y .md.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from ia.estructura import metricas as M
from ia.estructura.nucleos import Params, StructuralSelf

from e7_yo_estructural import BETA, OUT, T, World, schedule, stream
from e7c_yo_distintivo import boot_ci
from e7f_lesion_proposito_testigo import BUDGET, N_BIOS, constitution

MODE = "combinado_lento"
LESION_AT = T - 800
N_SURVIVAL = 4

# name -> (params, read the self by need?)  None params = same agent as the one before
AGENTS = {
    "referencia": (Params(bridge_budget=BUDGET), False),
    "retencion": (Params(bridge_budget=BUDGET, retention=True), False),
}
READ_BY_NEED = "peso_al_leer"   # the reference agent, its self read by need
CONDITIONS = ("retencion", READ_BY_NEED)
REF = "referencia"


def survival_of(world: World, seed: int) -> set[int]:
    rng = np.random.default_rng(seed + 97)
    return set(rng.choice(world.cfg.n_concepts, size=N_SURVIVAL, replace=False).tolist())


def end_bridges(agent: StructuralSelf, world: World) -> dict:
    """Bridges the structure keeps at the end (active), and all that were ever born."""
    planted = {tuple(sorted(b)) for b in world.bridges}
    out = {}
    for label, pool in (("final", agent.active()), ("nacidos", agent.nuclei)):
        found, spurious, total = set(), 0, 0
        for n in pool:
            if n.kind != "bridge":
                continue
            total += 1
            key = tuple(sorted({M.concept_of(world, agent.nuclei[k].proto)
                                for k in n.parents}))
            if key in planted:
                found.add(key)
            else:
                spurious += 1
        out[f"puentes_{label}"] = total
        out[f"espurios_{label}"] = spurious
        out[f"recall_{label}"] = len(found) / len(planted)
    return out


def life_of(world, seed, b, survival, make, readers):
    """One life with the loop on. `readers`: name -> function(agent) -> self vector."""
    s = 1000 * seed + b
    emphasis = world.biography(np.random.default_rng(s))
    life = stream(world, emphasis, schedule(False), s)
    stake = (lambda ep: 1.0 if set(ep.concepts) & survival else 0.0)
    agent = make(emphasis, s)
    snaps = {}
    t = 0
    for mark in (T - 1500, T - 1000, LESION_AT):
        M.run(agent, life[t:mark], beta=BETA, stake=stake)
        t = mark
        snaps[mark] = {k: f(agent) for k, f in readers.items()}
    hurt = agent.lesion(0.25, seed=s)
    M.run(agent, life[t:], beta=BETA, stake=stake)
    M.run(hurt, life[t:], beta=BETA, stake=stake)
    final = {k: f(agent) for k, f in readers.items()}
    rec = {k: M.cos(f(hurt), final[k]) for k, f in readers.items()}
    return agent, snaps, final, rec


def summarise(earlier, cont, final, rec) -> dict:
    return {**M.self_recognition(final, earlier),
            "continuidad_1000": float(np.mean([M.cos(a, b) for a, b in zip(cont, final)])),
            "recuperada": float(np.mean(rec))}


def one_world(seed: int) -> dict:
    world = World.make(seed=seed)
    survival = survival_of(world, seed)
    out: dict = {"temas_de_supervivencia": sorted(survival)}
    plain = (lambda a: a.self_vector(MODE))
    by_need = (lambda a: a.self_vector(MODE, by_need=True))
    for name, (params, _) in AGENTS.items():
        readers = {name: plain}
        if name == REF:
            readers[READ_BY_NEED] = by_need
        acc = {k: {"e": [], "c": [], "f": [], "r": []} for k in readers}
        bridges = []
        for b in range(N_BIOS):
            agent, snaps, final, rec = life_of(
                world, seed, b, survival,
                lambda emph, s: StructuralSelf(world.cfg.dim, world.cfg.out_dim, params,
                                               seed=s), readers)
            for k in readers:
                acc[k]["e"].append(snaps[T - 1500][k])
                acc[k]["c"].append(snaps[T - 1000][k])
                acc[k]["f"].append(final[k])
                acc[k]["r"].append(rec[k])
            bridges.append(end_bridges(agent, world))
        br = {k: float(np.mean([x[k] for x in bridges])) for k in bridges[0]}
        for k in readers:
            out[k] = {"yo": summarise(acc[k]["e"], acc[k]["c"], acc[k]["f"], acc[k]["r"]),
                      "puentes": br}
    acc = {"e": [], "c": [], "f": [], "r": []}
    for b in range(N_BIOS):
        _, snaps, final, rec = life_of(world, seed, b, survival,
                                       lambda emph, s: constitution(world, emph, s),
                                       {"c": lambda a: a.self_vector()})
        acc["e"].append(snaps[T - 1500]["c"])
        acc["c"].append(snaps[T - 1000]["c"])
        acc["f"].append(final["c"])
        acc["r"].append(rec["c"])
    out["constitucion"] = {"yo": summarise(acc["e"], acc["c"], acc["f"], acc["r"])}
    return out


def decide(per_world: list[dict], conditions=CONDITIONS, ref=REF) -> dict:
    def arr(c, group, key):
        return np.array([w[c][group][key] for w in per_world])
    res = {}
    for c in conditions:
        d = arr(c, "puentes", "espurios_final") - arr(ref, "puentes", "espurios_final")
        lo, hi = boot_ci(d)
        drop = float(arr(ref, "puentes", "recall_final").mean()
                     - arr(c, "puentes", "recall_final").mean())
        b_ok = bool(hi < 0 and drop <= 0.10)
        m = arr(c, "yo", "margen") - arr("constitucion", "yo", "margen")
        mlo, mhi = boot_ci(m)
        acc = float(arr(c, "yo", "aciertos").mean())
        c1 = bool(mlo > 0 and acc >= 0.95)
        cont = float(arr(c, "yo", "continuidad_1000").mean())
        recv = float(arr(c, "yo", "recuperada").mean())
        c2 = bool(cont >= 0.80 and recv >= 0.90)
        res[c] = {"pasa": b_ok and c1 and c2,
                  "B_puentes": {"pasa": b_ok, "diferencia_espurios": float(d.mean()),
                                "ic95": [lo, hi], "caida_recall": drop},
                  "C1": {"pasa": c1, "diferencia_margen": float(m.mean()),
                         "ic95": [mlo, mhi], "aciertos": acc},
                  "C2": {"pasa": c2, "continuidad_1000": cont, "recuperada": recv}}
    return res


def mean_sd(v) -> str:
    v = np.array(v, dtype=float)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"


def table(per_world: list[dict], names) -> str:
    lines = ["| métrica | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    pkeys = ("puentes_final", "espurios_final", "recall_final",
             "puentes_nacidos", "espurios_nacidos", "recall_nacidos")
    for k in pkeys:
        lines.append(f"| {k} | " + " | ".join(
            mean_sd([w[c]["puentes"][k] for w in per_world]) if "puentes" in per_world[0][c]
            else "—" for c in names) + " |")
    for k in ("aciertos", "margen", "similitud_entre_agentes", "continuidad_1000",
              "recuperada"):
        lines.append(f"| yo: {k} | " + " | ".join(
            mean_sd([w[c]["yo"][k] for w in per_world]) for c in names) + " |")
    return "\n".join(lines)


def main(fn=one_world, decide_fn=decide, names=(REF, "retencion", READ_BY_NEED, "constitucion"),
         prefix="e7g", default_start=600, title="E7g: propósito como necesidad") -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, default=30)
    ap.add_argument("--desde", type=int, default=default_start)
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args()
    seeds = list(range(a.desde, a.desde + a.semillas))
    t0 = time.time()
    with Pool(a.procesos) as pool:
        per_world = pool.map(fn, seeds)
    verdict = decide_fn(per_world)
    ts = int(time.time())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{prefix}_{ts}.json").write_text(json.dumps(
        {"semillas": seeds, "por_mundo": per_world, "decision": verdict}, indent=1))
    md = (f"# {title} ({len(seeds)} mundos x {N_BIOS} vidas)\n\n{table(per_world, names)}\n\n"
          f"## Decisión prerregistrada\n\n```\n"
          f"{json.dumps(verdict, indent=1, ensure_ascii=False)}\n```\n")
    (OUT / f"{prefix}_{ts}.md").write_text(md)
    print(md)
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
