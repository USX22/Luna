"""E7c: ¿el yo estructural es a la vez distintivo y continuo? (prerregistrado)

    python experiments/e7c_yo_distintivo.py               # 30 mundos x 6 vidas
    python experiments/e7c_yo_distintivo.py --semillas 2  # prueba rápida

Criterios fijados antes de correr: docs/investigacion/yo_estructural.md, sección 9.
Escribe evaluaciones/e7/e7c_<ts>.json y .md.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from ia.estructura import metricas as M
from ia.estructura.nucleos import StructuralSelf

from e7_yo_estructural import OUT, T, World, make, schedule, stream

AGENTS = ("estructural", "sin_tope_de_peso", "constitucion")
N_BIOS = 6
MARKS = (T - 3000, T - 1500, T - 1000)
LESION_AT, LESION_FRAC = T - 800, 0.25


def readouts(agent) -> dict[str, np.ndarray]:
    if isinstance(agent, StructuralSelf):
        return {"peso": agent.self_vector("peso"),
                "distintivo": agent.self_vector("distintivo")}
    s = agent.self_vector()
    return {"peso": s, "distintivo": s}   # the constitution has a single self


def one_world(seed: int) -> dict:
    world = World.make(seed=seed)
    out: dict = {}
    for name in AGENTS:
        snaps = {m: [] for m in (*MARKS, T)}
        lesion_imm, lesion_rec = [], []
        for b in range(N_BIOS):
            s = 1000 * seed + b
            emphasis = world.biography(np.random.default_rng(s))
            life = stream(world, emphasis, schedule(False), s)
            agent = make(name, world, emphasis, s)
            t = 0
            for mark in (*MARKS, LESION_AT):
                M.run(agent, life[t:mark])
                t = mark
                if mark in MARKS:
                    snaps[mark].append(readouts(agent))
            hurt = agent.lesion(LESION_FRAC, seed=s)   # a damaged copy
            imm = readouts(hurt)
            M.run(agent, life[t:])
            M.run(hurt, life[t:])
            final, rec = readouts(agent), readouts(hurt)
            snaps[T].append(final)
            lesion_imm.append({k: M.cos(imm[k], final[k]) for k in final})
            lesion_rec.append({k: M.cos(rec[k], final[k]) for k in final})
        r = {}
        for mode in ("peso", "distintivo"):
            fin = [x[mode] for x in snaps[T]]
            r[mode] = {
                **M.self_recognition(fin, [x[mode] for x in snaps[T - 1500]]),
                "continuidad_1000": float(np.mean([M.cos(a[mode], b) for a, b in
                                                   zip(snaps[T - 1000], fin)])),
                "continuidad_3000": float(np.mean([M.cos(a[mode], b) for a, b in
                                                   zip(snaps[T - 3000], fin)])),
                "lesion_inmediata": float(np.mean([x[mode] for x in lesion_imm])),
                "lesion_recuperada": float(np.mean([x[mode] for x in lesion_rec])),
            }
        out[name] = r
    return out


def boot_ci(x: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def decide(per_world: list[dict]) -> dict:
    s = np.array([w["estructural"]["distintivo"]["margen"] for w in per_world])
    c = np.array([w["constitucion"]["distintivo"]["margen"] for w in per_world])
    diff = s - c
    lo, hi = boot_ci(diff)
    acc = float(np.mean([w["estructural"]["distintivo"]["aciertos"] for w in per_world]))
    cont = float(np.mean([w["estructural"]["distintivo"]["continuidad_1000"] for w in per_world]))
    rec = float(np.mean([w["estructural"]["distintivo"]["lesion_recuperada"] for w in per_world]))
    c1 = bool(lo > 0 and acc >= 0.95)
    c2 = bool(cont >= 0.80 and rec >= 0.90)
    return {"C1_distintivo": {"pasa": c1, "diferencia_margen": float(diff.mean()),
                              "ic95": [lo, hi], "aciertos": acc},
            "C2_se_mantiene": {"pasa": c2, "continuidad_1000": cont,
                               "lesion_recuperada": rec},
            "hipotesis_las_dos_cosas": c1 and c2}


ROWS = ["aciertos", "margen", "similitud_entre_agentes", "continuidad_1000",
        "continuidad_3000", "lesion_inmediata", "lesion_recuperada"]


def table(per_world: list[dict]) -> str:
    cols = [(a, m) for a in AGENTS for m in ("peso", "distintivo")
            if not (a == "constitucion" and m == "distintivo")]
    head = "| métrica | " + " | ".join(f"{a} ({m})" for a, m in cols) + " |"
    lines = [head, "|" + "---|" * (len(cols) + 1)]
    for row in ROWS:
        cells = []
        for a, m in cols:
            v = np.array([w[a][m][row] for w in per_world])
            cells.append(f"{v.mean():.2f} ± {v.std():.2f}")
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, default=30)
    ap.add_argument("--desde", type=int, default=100)
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args()
    seeds = list(range(a.desde, a.desde + a.semillas))
    t0 = time.time()
    with Pool(a.procesos) as pool:
        per_world = pool.map(one_world, seeds)
    verdict = decide(per_world)
    ts = int(time.time())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e7c_{ts}.json").write_text(json.dumps(
        {"semillas": seeds, "por_mundo": per_world, "decision": verdict}, indent=1))
    md = (f"# E7c: yo distintivo y continuo ({len(seeds)} mundos x {N_BIOS} vidas)\n\n"
          f"{table(per_world)}\n\n## Decisión prerregistrada\n\n```\n"
          f"{json.dumps(verdict, indent=1, ensure_ascii=False)}\n```\n")
    (OUT / f"e7c_{ts}.md").write_text(md)
    print(md)
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
