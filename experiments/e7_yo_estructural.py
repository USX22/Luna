"""E7: ¿el yo sale de la estructura? Luna estructural frente a Luna de constitución.

    python experiments/e7_yo_estructural.py               # 10 semillas, ~10 min en CPU
    python experiments/e7_yo_estructural.py --semillas 2  # prueba rápida

Sin modelo de lenguaje: los dos agentes viven la misma vida sintética (`ia.estructura.mundo`)
y se comparan con las métricas de `ia.estructura.metricas`. Escribe
evaluaciones/e7/e7_<ts>.json (datos por semilla) y e7_<ts>.md (tabla resumen).
Diseño e hipótesis: docs/investigacion/yo_estructural.md.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from dataclasses import replace
from pathlib import Path

import numpy as np

from ia.estructura import metricas as M
from ia.estructura.control import ConstitutionSelf, ControlParams
from ia.estructura.mundo import Schedule, World, WorldConfig, probes, stream, unit
from ia.estructura.nucleos import Params, StructuralSelf

OUT = Path(__file__).resolve().parents[1] / "evaluaciones" / "e7"
T = 7000
BURST_AT, BURST_LEN = 4800, 400
BETA = 0.3
ALPHA = 0.93   # share of Luna's real system prompt taken by the constitution (measured)

STRUCTURAL = {
    "estructural": Params(),
    "sin_puentes": Params(bridges=False),
    "solo_coactivacion": Params(contradiction=False),
    "sin_inhibicion": Params(inhibition=False),
    "sin_poda": Params(pruning=False),
    "sin_herencia": Params(inheritance=False),
    "sin_tope_de_peso": Params(w_max=1e9),
}
CONTROL = {
    "constitucion": ControlParams(alpha=ALPHA),
    "constitucion_memoria_acotada": ControlParams(alpha=ALPHA, memory_cap=40),
}


def schedule(burst: bool) -> Schedule:
    return Schedule(T=T, dormant_span=(0.3, 0.6), burst_at=BURST_AT if burst else None,
                    burst_len=BURST_LEN)


def make(name: str, world: World, emphasis: np.ndarray, seed: int):
    d, o = world.cfg.dim, world.cfg.out_dim
    if name in STRUCTURAL:
        return StructuralSelf(d, o, STRUCTURAL[name], seed=seed)
    # the constitution is written beforehand and is ACCURATE about her biography
    return ConstitutionSelf(d, o, unit(emphasis @ world.protos), CONTROL[name], seed=seed)


def return_error(tr: M.Trace, eps, dormant=(0, 1), start=int(0.6 * T), n=60) -> float:
    """Error on the first n episodes of the dormant themes after they come back."""
    errs = [e for t, (e, ep) in enumerate(zip(tr.errors, eps))
            if t >= start and set(ep.concepts) & set(dormant)]
    return float(np.mean(errs[:n])) if errs else float("nan")


def one_seed(seed: int) -> dict:
    world = World.make(seed=seed)
    rng = np.random.default_rng(seed)
    emphasis = world.biography(rng)
    life = stream(world, emphasis, schedule(False), seed)
    life_burst = stream(world, emphasis, schedule(True), seed)
    later = stream(world, emphasis, replace(schedule(False), T=800, childhood=0), seed + 777)
    pr = probes(world, seed=seed + 1)
    res: dict = {}
    for name in list(STRUCTURAL) + list(CONTROL):
        r: dict = {}
        agent = make(name, world, emphasis, seed)
        tr = M.run(agent, life)
        r["errores_sonda"] = M.probe_errors(agent, pr)
        r["error_final_vida"] = float(np.mean(tr.errors[-1000:]))
        r["error_al_regresar"] = return_error(tr, life)
        r["unidades"] = agent.counts()
        r["continuidad"] = M.continuity(tr)
        r["actualizacion"] = M.actualisation(tr)
        if name in STRUCTURAL:
            r["puentes"] = M.bridge_recovery(agent, world)
            r["organizacion_ari"] = M.organisation(agent, world, pr["single"])
            r["entropia_pesos"] = M.weight_entropy(agent)
        # perturbation: same life with an intruder burst ("trabajo denso" / empujón)
        b_agent = make(name, world, emphasis, seed)
        tr_b = M.run(b_agent, life_burst)
        r["perturbacion"] = M.perturbation(tr_b, tr, BURST_AT, BURST_LEN)
        r["perturbacion"]["error_sonda_despues"] = M.probe_errors(b_agent, pr)["single"]
        # lesion: destroy 25% of the memory units, then live 800 more steps
        les = agent.lesion(0.25, seed=seed)
        r["lesion"] = {
            "self_inmediato": M.cos(les.self_vector(), agent.self_vector()),
            "error_sonda_inmediato": M.probe_errors(les, pr)["single"],
        }
        M.run(les, later)
        M.run(agent, later)   # the intact twin lives the same 800 steps
        r["lesion"]["self_despues"] = M.cos(les.self_vector(), agent.self_vector())
        r["lesion"]["error_sonda_despues"] = M.probe_errors(les, pr)["single"]
        r["lesion"]["error_sonda_gemelo"] = M.probe_errors(agent, pr)["single"]
        # the loop: part of each input is what the agent said before (own context)
        l_agent = make(name, world, emphasis, seed)
        tr_l = M.run(l_agent, life, beta=BETA)
        l_b = make(name, world, emphasis, seed)
        tr_lb = M.run(l_b, life_burst, beta=BETA)
        loop = {
            "cambio_por_contexto_propio": 1 - M.cos(l_agent.self_vector(),
                                                    make_final_self(name, world, emphasis,
                                                                    seed, life)),
            "actualizacion": M.actualisation(tr_l),
            "continuidad": M.continuity(tr_l),
            "perturbacion": M.perturbation(tr_lb, tr_l, BURST_AT, BURST_LEN),
            "errores_sonda": M.probe_errors(l_agent, pr),
            "unidades": l_agent.counts(),
        }
        if name in STRUCTURAL:
            loop["puentes"] = M.bridge_recovery(l_agent, world)
            loop["entropia_pesos"] = M.weight_entropy(l_agent)
        r["bucle"] = loop
        res[name] = r
    return res


_FINAL: dict = {}


def make_final_self(name, world, emphasis, seed, life):
    """Self at the end of the same life without the loop (cached)."""
    key = (name, seed)
    if key not in _FINAL:
        a = make(name, world, emphasis, seed)
        M.run(a, life)
        _FINAL[key] = a.self_vector()
    return _FINAL[key]


def specificity(seed: int, n_bios: int = 6) -> dict:
    """Same world, different lives: can each agent recognise its own past self?"""
    world = World.make(seed=seed)
    out = {}
    for name in ("estructural", "sin_tope_de_peso", "constitucion"):
        finals, earlier = [], []
        for b in range(n_bios):
            rng = np.random.default_rng(1000 * seed + b)
            emphasis = world.biography(rng)
            life = stream(world, emphasis, schedule(False), 1000 * seed + b)
            agent = make(name, world, emphasis, 1000 * seed + b)
            M.run(agent, life[: T - 1500])
            earlier.append(agent.self_vector())
            M.run(agent, life[T - 1500:])
            finals.append(agent.self_vector())
        out[name] = M.self_recognition(finals, earlier)
    return out


def stress(seed: int) -> dict:
    """Dense world (many contradictions sharing themes) with the loop on: the regime where
    lateral inhibition and inherited lineage are supposed to matter."""
    cfg = WorldConfig(n_concepts=16, n_bridges=10, n_decoys=8)
    world = World.make(cfg, seed=seed)
    rng = np.random.default_rng(seed)
    emphasis = world.biography(rng, concentration=3.0)
    life = stream(world, emphasis, schedule(False), seed)
    pr = probes(world, seed=seed + 1)
    out = {}
    for name in ("estructural", "sin_inhibicion", "sin_herencia", "solo_coactivacion"):
        agent = StructuralSelf(cfg.dim, cfg.out_dim, STRUCTURAL[name], seed=seed)
        M.run(agent, life, beta=BETA)
        out[name] = {**M.bridge_recovery(agent, world), "nucleos": agent.counts()["total"],
                     "entropia_pesos": M.weight_entropy(agent),
                     "error_par_contradictorio": M.probe_errors(agent, pr)["bridge"]}
    return out


def _get(d: dict, path: str):
    for k in path.split("."):
        d = d[k]
    return d


ROWS = [
    ("Puentes: recall (contradicciones plantadas encontradas)", "puentes.recall"),
    ("Puentes: precisión", "puentes.precision"),
    ("Puentes falsos en pares que solo coinciden", "puentes.falsos_en_senuelos"),
    ("Organización (ARI temas vs núcleos)", "organizacion_ari"),
    ("Error sonda: tema solo", "errores_sonda.single"),
    ("Error sonda: par contradictorio", "errores_sonda.bridge"),
    ("Error sonda: par que solo coincide", "errores_sonda.decoy"),
    ("Error al regresar un tema dormido", "error_al_regresar"),
    ("Unidades de memoria (núcleos o recuerdos)", "unidades.total|unidades.recuerdos"),
    ("Continuidad del yo, 1000 pasos", "continuidad.lag_1000"),
    ("Continuidad del yo, 3000 pasos", "continuidad.lag_3000"),
    ("Actualización (yo vs vida reciente)", "actualizacion"),
    ("Perturbación: desvío máximo", "perturbacion.desvio_max"),
    ("Perturbación: residuo 1000 pasos después", "perturbacion.residuo"),
    ("Lesión 25%: yo inmediato (cos)", "lesion.self_inmediato"),
    ("Lesión 25%: error sonda inmediato", "lesion.error_sonda_inmediato"),
    ("Lesión 25%: error sonda tras 800 pasos", "lesion.error_sonda_despues"),
    ("Bucle: cambio del yo atribuible a contexto propio", "bucle.cambio_por_contexto_propio"),
    ("Bucle: actualización", "bucle.actualizacion"),
    ("Bucle: residuo de perturbación", "bucle.perturbacion.residuo"),
    ("Bucle: puentes (recall)", "bucle.puentes.recall"),
    ("Bucle: puentes (precisión)", "bucle.puentes.precision"),
    ("Bucle: entropía de pesos (baja = obsesión)", "bucle.entropia_pesos"),
    ("Entropía de pesos sin bucle", "entropia_pesos"),
]


def summarise(per_seed: list[dict], spec: list[dict], dense: list[dict] | None = None) -> str:
    names = list(per_seed[0])
    lines = ["| métrica | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for label, path in ROWS:
        cells = []
        for n in names:
            vals = []
            for s in per_seed:
                for p in path.split("|"):
                    try:
                        v = _get(s[n], p)
                    except (KeyError, TypeError):
                        continue
                    if v == v:   # not NaN
                        vals.append(float(v))
                    break
            cells.append(f"{np.mean(vals):.2f} ± {np.std(vals):.2f}" if vals else "—")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    who = ("estructural", "sin_tope_de_peso", "constitucion")
    lines.append("| especificidad (6 vidas distintas, mismo mundo) | " + " | ".join(who) + " |")
    lines.append("|---" * (len(who) + 1) + "|")
    for key, label in (("aciertos", "se reconoce a sí misma (aciertos)"),
                       ("margen", "margen propio vs el más parecido"),
                       ("similitud_entre_agentes", "parecido entre agentes distintos")):
        lines.append(f"| {label} | " + " | ".join(
            f"{np.mean([s[n][key] for s in spec]):.2f} ± {np.std([s[n][key] for s in spec]):.2f}"
            for n in who) + " |")
    if dense:
        lines.append("")
        who = list(dense[0])
        lines.append("| mundo denso, con bucle | " + " | ".join(who) + " |")
        lines.append("|---" * (len(who) + 1) + "|")
        for key in ("puentes", "recall", "precision", "falsos_en_senuelos", "otros", "nucleos",
                    "entropia_pesos", "error_par_contradictorio"):
            cells = []
            for n in who:
                v = [d[n][key] for d in dense if d[n][key] == d[n][key]]
                cells.append(f"{np.mean(v):.2f} ± {np.std(v):.2f}" if v else "—")
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semillas", type=int, default=10)
    ap.add_argument("--procesos", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    seeds = list(range(args.semillas))
    with Pool(args.procesos) as pool:
        per_seed = pool.map(one_seed, seeds)
        spec = pool.map(specificity, seeds)
        dense = pool.map(stress, seeds)
    print(f"listo en {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    (OUT / f"e7_{ts}.json").write_text(json.dumps(
        {"T": T, "beta": BETA, "alpha": ALPHA, "por_semilla": per_seed, "especificidad": spec,
         "mundo_denso": dense},
        ensure_ascii=False, indent=1), "utf-8")
    table = summarise(per_seed, spec, dense)
    (OUT / f"e7_{ts}.md").write_text(
        f"# E7: resultados ({args.semillas} semillas, media ± desviación)\n\n{table}\n", "utf-8")
    print(table)


if __name__ == "__main__":
    main()
