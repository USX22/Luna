"""Measures for E7. Each one says whether it is EMPIRICAL (the outcome is not decided by
how the agents were built) or BY CONSTRUCTION (it follows from the design and only
documents it). Only the empirical ones can confirm or refute the hypothesis."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ia.estructura.mundo import Episode, World, unit


@dataclass
class Trace:
    every: int
    selves: list[np.ndarray] = field(default_factory=list)      # S(t)
    lived: list[np.ndarray] = field(default_factory=list)       # E(t): recent external life
    errors: list[float] = field(default_factory=list)
    times: list[int] = field(default_factory=list)


def run(agent, episodes: list[Episode], beta: float = 0.0, every: int = 50,
        window: int = 500, trace: Trace | None = None, stake=None,
        sleep_every: int | None = None) -> Trace:
    """Feed a life to an agent. With beta > 0 a share of each input is what the agent said
    on the previous step (its own context): structure -> context -> structure.
    `stake(episode)`, if given, is what getting that episode wrong costs the agent.
    `sleep_every`: every so many experiences the agent sleeps (no input, see sleep())."""
    tr = trace or Trace(every)
    said = None
    recent: list[np.ndarray] = []
    t0 = len(tr.errors)
    for i, ep in enumerate(episodes):
        if beta > 0 and said is not None:
            x, own = unit((1 - beta) * ep.x + beta * said), beta
        else:
            x, own = ep.x, 0.0
        tr.errors.append(agent.step(x, ep.y, own, x_ext=ep.x,
                                    stake=stake(ep) if stake else 0.0))
        said = agent.say(x)
        if sleep_every and hasattr(agent, "sleep") and (t0 + i + 1) % sleep_every == 0:
            agent.sleep()
        recent.append(ep.x)
        if len(recent) > window:
            recent.pop(0)
        if (t0 + i) % every == 0:
            tr.selves.append(agent.self_vector())
            tr.lived.append(unit(np.mean(recent, axis=0)))
            tr.times.append(t0 + i)
    return tr


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(unit(a) @ unit(b))


# ---------- EMPIRICAL: organisation and usefulness ----------
def concept_of(world: World, v: np.ndarray) -> int:
    return int(np.argmax(world.protos @ v))


def bridge_recovery(agent, world: World) -> dict[str, float]:
    """Do bridges appear exactly where the world has a contradiction (and not on pairs that
    merely co-occur)? Counts archived bridges too: they were born."""
    planted = {tuple(sorted(b)) for b in world.bridges}
    decoys = {tuple(sorted(d)) for d in world.decoys}
    found, n_bridges, hit, fp_decoy, other = set(), 0, 0, 0, 0
    for n in getattr(agent, "nuclei", []):
        if n.kind != "bridge":
            continue
        n_bridges += 1
        pa = [agent.nuclei[k] for k in n.parents]
        if any(q.kind != "root" for q in pa):
            other += 1
            continue
        key = tuple(sorted({concept_of(world, q.proto) for q in pa}))
        if key in planted:
            hit += 1
            found.add(key)
        elif key in decoys:
            fp_decoy += 1
        else:
            other += 1
    return {
        "puentes": n_bridges,
        "recall": len(found) / len(planted) if planted else 0.0,
        "precision": hit / n_bridges if n_bridges else float("nan"),
        "falsos_en_senuelos": fp_decoy,
        "otros": other,
    }


def probe_errors(agent, probe_sets: dict[str, list[Episode]]) -> dict[str, float]:
    return {k: float(np.mean([np.linalg.norm(ep.y - agent.predict(ep.x)) for ep in eps]))
            for k, eps in probe_sets.items()}


def adjusted_rand(a: list[int], b: list[int]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    m = np.zeros((len(ua), len(ub)))
    np.add.at(m, (ia, ib), 1)
    c2 = lambda v: v * (v - 1) / 2
    s = c2(m).sum()
    sa, sb = c2(m.sum(1)).sum(), c2(m.sum(0)).sum()
    exp = sa * sb / c2(len(a))
    mx = (sa + sb) / 2
    return float((s - exp) / (mx - exp)) if mx != exp else 1.0


def organisation(agent, world: World, singles: list[Episode]) -> float:
    """ARI between the root that wins each single-concept probe and the true concept."""
    roots = [n for n in agent.active() if n.kind == "root"]
    if not roots:
        return 0.0
    P = np.array([n.proto for n in roots])
    pred = [int(np.argmax(P @ ep.x)) for ep in singles]
    return adjusted_rand(pred, [ep.concepts[0] for ep in singles])


# ---------- the self over time ----------
def continuity(tr: Trace, lags_steps: tuple[int, ...] = (250, 1000, 3000)) -> dict[str, float]:
    """cos(S(t), S(t - lag)): 1 = the self did not move (petrified)."""
    out = {}
    S = tr.selves
    for lag in lags_steps:
        k = lag // tr.every
        vals = [cos(S[i], S[i - k]) for i in range(k, len(S))]
        out[f"lag_{lag}"] = float(np.mean(vals)) if vals else float("nan")
    return out


def actualisation(tr: Trace, start: int = 10) -> float:
    """cos(S(t), E(t)): how much the self is about the life it is actually living."""
    return float(np.mean([cos(s, e) for s, e in zip(tr.selves[start:], tr.lived[start:])]))


def perturbation(tr_burst: Trace, tr_clean: Trace, burst_at: int, burst_len: int,
                 after: int = 1000) -> dict[str, float]:
    """Compare the same life with and without the intruder burst."""
    d = [1 - cos(a, b) for a, b in zip(tr_burst.selves, tr_clean.selves)]
    t = np.array(tr_burst.times)
    during = [x for x, tt in zip(d, t) if burst_at <= tt < burst_at + burst_len]
    resid = [x for x, tt in zip(d, t) if burst_at + burst_len + after <= tt]
    return {
        "desvio_max": float(max(during)) if during else float("nan"),
        "residuo": float(np.mean(resid)) if resid else float("nan"),
    }


def weight_entropy(agent) -> float:
    """Normalised entropy of structural weight (low = one obsession dominates)."""
    w = np.array([n.w for n in agent.active()])
    if len(w) < 2:
        return 0.0
    p = w / w.sum()
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))


def self_recognition(final: list[np.ndarray], earlier: list[np.ndarray]) -> dict[str, float]:
    """Each agent, shown the past selves of all agents, picks the most similar. Accuracy
    = it picks its own. Also the mean similarity between different agents."""
    n = len(final)
    M = np.array([[cos(final[i], earlier[j]) for j in range(n)] for i in range(n)])
    acc = float(np.mean([np.argmax(M[i]) == i for i in range(n)]))
    off = [cos(final[i], final[j]) for i in range(n) for j in range(n) if i != j]
    return {"aciertos": acc, "similitud_entre_agentes": float(np.mean(off)),
            "margen": float(np.mean([M[i, i] - np.max(np.delete(M[i], i)) for i in range(n)]))}
