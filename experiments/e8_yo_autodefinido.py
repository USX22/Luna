"""E8: ¿el yo se forma solo cuando el agente actúa y el concepto de sí vuelve a la acción?

    python experiments/e8_yo_autodefinido.py               # 30 mundos nuevos x 6 vidas
    python experiments/e8_yo_autodefinido.py --semillas 2  # prueba rápida

Diseño y criterios: docs/investigacion/yo_estructural.md, sección 21 (prerregistro).
Agentes (mismo mundo, mismas vidas):
  yo        núcleos del yo nacen por la regla y su predicción entra en la decisión (lam)
  yo_mudo   los núcleos del yo nacen pero no entran en la decisión (una descripción)
  frio      sin núcleos del yo, con la mitad de temperatura (control: ¿el yo es solo
            una política más afilada?)
  yo_bucle  como yo, con el bucle de lo dicho (beta 0.3) y el tope de 4 puentes de E7f-h
  constitucion  memoria plana que actúa por vecinos; su yo es texto
En T-800 cada agente sigue 800 pasos en el mundo igual y en un mundo cambiado (un tema
abierto invierte sus acciones buenas); al yo además se le quitan sus núcleos del yo.
Escribe evaluaciones/e8/e8_<ts>.json y .md.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ia.estructura import metricas as M
from ia.estructura.accion import (ActingConstitution, ActingSelf, Rewards, consistency, live,
                                  reward_on)
from ia.estructura.nucleos import Params

from e7_yo_estructural import ALPHA, BETA, CONTROL, T, World, schedule, stream
from e7_yo_estructural import unit
from e7c_yo_distintivo import boot_ci
from e7f_lesion_proposito_testigo import BUDGET, N_BIOS
from e7g_proposito_necesidad import survival_of

OUT = Path(__file__).resolve().parents[1] / "evaluaciones" / "e8"
LAM, TAU = 0.5, 0.25
EARLY, CUT = T - 1500, T - 800

AGENTS = {
    "yo": dict(lam=LAM, tau=TAU, self_rule=True, beta=0.0, params=Params()),
    "yo_mudo": dict(lam=0.0, tau=TAU, self_rule=True, beta=0.0, params=Params()),
    "frio": dict(lam=0.0, tau=TAU / 2, self_rule=False, beta=0.0, params=Params()),
    "yo_bucle": dict(lam=LAM, tau=TAU, self_rule=True, beta=BETA,
                     params=Params(bridge_budget=BUDGET)),
}
WITH_SELF = ("yo", "yo_mudo", "yo_bucle")
CUTS = ("yo", "yo_bucle")          # agents whose self is removed at T-800


def changed_theme(rewards: Rewards, seed: int) -> int:
    return int(np.random.default_rng(seed + 5).choice(rewards.open))


def summary(log, rewards: Rewards, theme: int) -> dict:
    return {"recompensa": float(np.mean(log.reward)),
            "errores_supervivencia": float(np.nanmean(log.survival_error)),
            "consistencia_abiertos": consistency(log, rewards.open),
            "consistencia_supervivencia": consistency(log, sorted(rewards.survival)),
            "recompensa_tema_cambiado": reward_on(log, theme)}


def make(name, world, emphasis, s):
    d, o = world.cfg.dim, world.cfg.out_dim
    if name == "constitucion":
        return ActingConstitution(d, o, unit(emphasis @ world.protos), CONTROL["constitucion"],
                                  seed=s, tau=TAU), 0.0
    cfg = AGENTS[name]
    return ActingSelf(d, o, cfg["params"], seed=s, lam=cfg["lam"], tau=cfg["tau"],
                      self_rule=cfg["self_rule"]), cfg["beta"]


def one_life(world, rewards, changed, theme, seed, b, name) -> dict:
    s = 1000 * seed + b
    emphasis = world.biography(np.random.default_rng(s))
    life = stream(world, emphasis, schedule(False), s)
    agent, beta = make(name, world, emphasis, s)
    live(agent, life[:EARLY], rewards, beta, s)
    has_self = isinstance(agent, ActingSelf)
    early = {"conducta": agent.behaviour(world.protos)}
    if has_self:
        early["concepto"] = agent.self_concept(world.protos)
    live(agent, life[EARLY:CUT], rewards, beta, s + 1)
    out: dict = {}
    if has_self:
        out["al_corte"] = agent.self_counts(world, rewards.survival)
    rest = life[CUT:]
    conts = {"estable": (agent, rewards), "cambio": (agent, changed)}
    if name in CUTS:
        conts["sin_yo"] = (agent.without_self(True), rewards)
        conts["sin_yo_cambio"] = (agent.without_self(True), changed)
        conts["rebrote"] = (agent.without_self(False), rewards)
    finals = {}
    for k, (a, rw) in conts.items():
        a = copy.deepcopy(a) if a is agent else a
        log = live(a, rest, rw, beta, s + 55)
        out[k] = summary(log, rewards, theme)
        finals[k] = a
    fin = finals["estable"]
    out["conducta"] = (early["conducta"], fin.behaviour(world.protos))
    if has_self:
        out["concepto"] = (early["concepto"], fin.self_concept(world.protos))
        out["final"] = fin.self_counts(world, rewards.survival)
    if "rebrote" in finals:
        out["rebrote_cuenta"] = finals["rebrote"].self_counts(world, rewards.survival)
    return out


def similarity(vs: list[np.ndarray], rows: list[int]) -> float:
    vals = [M.cos(vs[i][rows].ravel(), vs[j][rows].ravel())
            for i in range(len(vs)) for j in range(i + 1, len(vs))]
    return float(np.mean(vals))


def one_world(seed: int) -> dict:
    world = World.make(seed=seed)
    survival = survival_of(world, seed)
    rewards = Rewards.make(world, survival, seed)
    theme = changed_theme(rewards, seed)
    changed = rewards.changed(theme)
    res: dict = {"supervivencia": sorted(survival), "tema_cambiado": theme}
    base_rows, open_rows = sorted(survival), rewards.open
    for name in list(AGENTS) + ["constitucion"]:
        lives = [one_life(world, rewards, changed, theme, seed, b, name)
                 for b in range(N_BIOS)]
        r: dict = {}
        conts = [k for k in lives[0] if isinstance(lives[0][k], dict)
                 and "recompensa" in lives[0][k]]
        for k in conts:
            r[k] = {m: float(np.nanmean([lv[k][m] for lv in lives])) for m in lives[0][k]}
        for view in ("conducta", "concepto"):
            if view not in lives[0]:
                continue
            early = [lv[view][0].ravel() for lv in lives]
            final = [lv[view][1] for lv in lives]
            r[view] = {**M.self_recognition([f.ravel() for f in final], early),
                       "sim_base": similarity(final, base_rows),
                       "sim_aprendido": similarity(final, open_rows)}
        for k in ("al_corte", "final", "rebrote_cuenta"):
            if k in lives[0]:
                r[k] = {m: float(np.nanmean([lv[k].get(m, np.nan) for lv in lives]))
                        for m in lives[0][k]}
                if k == "al_corte":
                    r[k]["vidas_con_yo"] = float(np.mean(
                        [lv[k]["yo_activos"] >= 1 for lv in lives]))
        res[name] = r
    return res


def decide(per_world: list[dict]) -> dict:
    def arr(agent, *path):
        out = []
        for w in per_world:
            v = w[agent]
            for p in path:
                v = v[p]
            out.append(v)
        return np.array(out, dtype=float)

    def diff(a, b, label):
        d = a - b
        lo, hi = boot_ci(d)
        return {label: float(d.mean()), "ic95": [lo, hi]}

    res: dict = {}
    vidas = float(arr("yo", "al_corte", "vidas_con_yo").mean())
    res["H1_aparece_solo"] = {"pasa": bool(vidas >= 0.90), "vidas_con_yo": vidas,
                              "yo_activos": float(arr("yo", "al_corte", "yo_activos").mean())}
    sb = float(arr("yo", "concepto", "sim_base").mean())
    d2 = diff(arr("yo", "concepto", "sim_aprendido"), arr("yo_mudo", "concepto", "sim_aprendido"),
              "diferencia_sim_aprendido_yo_menos_mudo")
    acc = float(arr("yo", "concepto", "aciertos").mean())
    h2 = sb >= 0.80 and d2["ic95"][1] < 0 and acc >= 0.95
    res["H2_base_comun_diferencias_aprendidas"] = {
        "pasa": bool(h2), "a_sim_base_yo": sb, "b": d2, "c_aciertos_concepto": acc,
        "sim_aprendido_yo": float(arr("yo", "concepto", "sim_aprendido").mean()),
        "sim_aprendido_mudo": float(arr("yo_mudo", "concepto", "sim_aprendido").mean())}
    d3 = diff(arr("yo", "estable", "recompensa"), arr("yo", "sin_yo", "recompensa"),
              "recompensa_intacto_menos_sin_yo")
    res["H3_quitarlo_empeora"] = {"pasa": bool(d3["ic95"][0] > 0), **d3}
    res["pasa"] = bool(res["H1_aparece_solo"]["pasa"] and h2 and res["H3_quitarlo_empeora"]["pasa"])

    sec: dict = {}
    for other in ("yo_mudo", "frio", "constitucion"):
        sec[f"yo_menos_{other}"] = {
            m: diff(arr("yo", "estable", m), arr(other, "estable", m), "diferencia")
            for m in ("recompensa", "errores_supervivencia", "consistencia_abiertos")}
    sec["adaptacion_tema_cambiado"] = {
        k: float(arr(*k.split("/"), "recompensa_tema_cambiado").mean())
        for k in ("yo/cambio", "yo/sin_yo_cambio", "yo_mudo/cambio", "frio/cambio",
                  "constitucion/cambio")}
    sec["adaptacion_yo_menos_sin_yo"] = diff(arr("yo", "cambio", "recompensa_tema_cambiado"),
                                             arr("yo", "sin_yo_cambio", "recompensa_tema_cambiado"),
                                             "diferencia")
    sec["rebrote"] = {"recompensa_menos_intacto": diff(arr("yo", "rebrote", "recompensa"),
                                                       arr("yo", "estable", "recompensa"),
                                                       "diferencia"),
                      "yo_activos_al_final": float(arr("yo", "rebrote_cuenta", "yo_activos").mean())}
    sec["bucle"] = {"vidas_con_yo": float(arr("yo_bucle", "al_corte", "vidas_con_yo").mean()),
                    "sim_base": float(arr("yo_bucle", "concepto", "sim_base").mean()),
                    "quitarlo": diff(arr("yo_bucle", "estable", "recompensa"),
                                     arr("yo_bucle", "sin_yo", "recompensa"), "diferencia")}
    sec["margen_conducta"] = {a: float(arr(a, "conducta", "margen").mean())
                              for a in list(AGENTS) + ["constitucion"]}
    res["secundarios"] = sec
    return res


def mean_sd(v) -> str:
    v = np.array(v, dtype=float)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"


def table(per_world: list[dict]) -> str:
    names = list(AGENTS) + ["constitucion"]
    lines = ["| métrica (estable, últimos 800 pasos) | " + " | ".join(names) + " |",
             "|" + "---|" * (len(names) + 1)]
    for m in ("recompensa", "errores_supervivencia", "consistencia_abiertos",
              "consistencia_supervivencia"):
        lines.append(f"| {m} | " + " | ".join(mean_sd([w[n]["estable"][m] for w in per_world])
                                              for n in names) + " |")
    lines.append("| recompensa en el tema cambiado (cambio) | " + " | ".join(
        mean_sd([w[n]["cambio"]["recompensa_tema_cambiado"] for w in per_world])
        for n in names) + " |")
    for view in ("concepto", "conducta"):
        for m in ("aciertos", "margen", "sim_base", "sim_aprendido"):
            lines.append(f"| {view}: {m} | " + " | ".join(
                mean_sd([w[n][view][m] for w in per_world]) if view in per_world[0][n]
                else "—" for n in names) + " |")
    for m in ("yo_activos", "yo_nacidos", "yo_en_supervivencia", "yo_sobre_puentes",
              "yo_testigo_externo", "vidas_con_yo"):
        lines.append(f"| al corte: {m} | " + " | ".join(
            mean_sd([w[n]["al_corte"].get(m, np.nan) for w in per_world])
            if "al_corte" in per_world[0][n] else "—" for n in names) + " |")
    cut = ["| yo quitado (permanente), estable | " + " | ".join(
        mean_sd([w[n]["sin_yo"]["recompensa"] for w in per_world]) if n in CUTS else "—"
        for n in names) + " |"]
    return "\n".join(lines + cut)


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, default=30)
    ap.add_argument("--desde", type=int, default=800)
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args()
    if os.environ.get("E8_SALIDA"):   # the smoke run, outside the repo
        OUT = Path(os.environ["E8_SALIDA"])
    seeds = list(range(a.desde, a.desde + a.semillas))
    t0 = time.time()
    with Pool(a.procesos) as pool:
        per_world = pool.map(one_world, seeds)
    verdict = decide(per_world)
    ts = int(time.time())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e8_{ts}.json").write_text(json.dumps(
        {"semillas": seeds, "por_mundo": per_world, "decision": verdict}, indent=1))
    md = (f"# E8: el yo que se autodefine ({len(seeds)} mundos x {N_BIOS} vidas)\n\n"
          f"{table(per_world)}\n\n## Decisión prerregistrada\n\n```\n"
          f"{json.dumps(verdict, indent=1, ensure_ascii=False)}\n```\n")
    (OUT / f"e8_{ts}.md").write_text(md)
    print(md)
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
