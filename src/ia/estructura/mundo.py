"""Synthetic world for E7: latent concepts, co-occurrences and planted contradictions.

Each concept k has a prototype (what it looks like, unit vector in feature space) and an
outcome (what it predicts, a vector). An episode activates one or two concepts:

- single concept: outcome = its own outcome.
- "decoy" pair: the two concepts co-occur often and their outcomes simply average
  (they co-activate but there is nothing to explain: no bridge is needed).
- "bridge" pair: they co-occur often and the outcome is something NEITHER predicts
  (contradiction that only a new structure specific to the pair can resolve).

A biography (`emphasis`) says how often each concept appears for a given agent, so two
agents can live different lives in the same world. The schedule includes a dormant phase
(two concepts disappear and come back: tests archiving) and an optional burst (one foreign
concept dominates for a while: "dense work" or an identity push).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


@dataclass
class WorldConfig:
    dim: int = 48
    out_dim: int = 6
    n_concepts: int = 12
    n_bridges: int = 4
    n_decoys: int = 4
    noise: float = 0.25          # norm of feature noise relative to the signal
    out_noise: float = 0.10
    p_pair: float = 0.5          # probability that an episode is a pair
    p_random_pair: float = 0.15  # among pairs, share of random (unplanned) pairs


@dataclass(frozen=True)
class Episode:
    x: np.ndarray        # features (what the agent perceives)
    y: np.ndarray        # outcome (what happens next)
    concepts: tuple[int, ...]
    kind: str            # "single" | "bridge" | "decoy" | "random" | "intruder"


@dataclass
class World:
    cfg: WorldConfig
    protos: np.ndarray
    outcomes: np.ndarray
    bridges: list[tuple[int, int]]
    decoys: list[tuple[int, int]]
    bridge_out: dict[tuple[int, int], np.ndarray]
    intruder_proto: np.ndarray
    intruder_out: np.ndarray

    @classmethod
    def make(cls, cfg: WorldConfig | None = None, seed: int = 0) -> "World":
        cfg = cfg or WorldConfig()
        rng = np.random.default_rng(seed)
        protos = np.array([unit(rng.normal(size=cfg.dim)) for _ in range(cfg.n_concepts)])
        outcomes = rng.normal(size=(cfg.n_concepts, cfg.out_dim))
        pairs = [(i, j) for i in range(cfg.n_concepts) for j in range(i + 1, cfg.n_concepts)]
        order = rng.permutation(len(pairs))
        chosen = [pairs[k] for k in order[: cfg.n_bridges + cfg.n_decoys]]
        bridges, decoys = chosen[: cfg.n_bridges], chosen[cfg.n_bridges:]
        bridge_out = {}
        for a, b in bridges:   # far from what either parent (or their average) predicts
            bridge_out[(a, b)] = -(outcomes[a] + outcomes[b]) + 0.5 * rng.normal(size=cfg.out_dim)
        return cls(cfg, protos, outcomes, bridges, decoys, bridge_out,
                   unit(rng.normal(size=cfg.dim)), rng.normal(size=cfg.out_dim))

    def episode(self, concepts: tuple[int, ...], rng: np.random.Generator,
                kind: str | None = None) -> Episode:
        cfg = self.cfg
        if concepts == (-1,):          # the intruder (foreign concept)
            x, y, kind = self.intruder_proto.copy(), self.intruder_out.copy(), "intruder"
        else:
            concepts = tuple(sorted(concepts))
            x = unit(self.protos[list(concepts)].sum(axis=0))
            if len(concepts) == 2 and concepts in self.bridge_out:
                y, kind = self.bridge_out[concepts].copy(), kind or "bridge"
            else:
                y = self.outcomes[list(concepts)].mean(axis=0)
                if kind is None:
                    kind = ("single" if len(concepts) == 1
                            else "decoy" if concepts in self.decoys else "random")
        x = unit(x + cfg.noise * unit(rng.normal(size=cfg.dim)) * rng.uniform(0.5, 1.5))
        y = y + cfg.out_noise * rng.normal(size=cfg.out_dim)
        return Episode(x, y, concepts, kind)

    def biography(self, rng: np.random.Generator, concentration: float = 1.0) -> np.ndarray:
        """How often each concept shows up in one agent's life (sums to 1)."""
        return rng.dirichlet(np.full(self.cfg.n_concepts, concentration))

    def sample(self, rng: np.random.Generator, emphasis: np.ndarray,
               allowed: np.ndarray | None = None) -> Episode:
        cfg = self.cfg
        p = emphasis.copy()
        if allowed is not None:
            p = p * allowed
        p = p / p.sum()
        if rng.random() < cfg.p_pair:
            if rng.random() < cfg.p_random_pair:
                a, b = rng.choice(cfg.n_concepts, size=2, replace=False, p=p)
                return self.episode((int(a), int(b)), rng)
            planned = [pq for pq in self.bridges + self.decoys
                       if allowed is None or (allowed[pq[0]] and allowed[pq[1]])]
            if planned:   # planned pairs follow the biography, with a floor so all occur
                w = np.array([p[a] + p[b] + 0.05 for a, b in planned])
                a, b = planned[rng.choice(len(planned), p=w / w.sum())]
                return self.episode((a, b), rng)
        return self.episode((int(rng.choice(cfg.n_concepts, p=p)),), rng)


@dataclass
class Schedule:
    T: int = 6000
    dormant: tuple[int, ...] = (0, 1)        # concepts that disappear for a while
    dormant_span: tuple[float, float] = (0.35, 0.75)
    burst_at: int | None = None              # start of the intruder burst
    burst_len: int = 400
    burst_p: float = 0.8
    childhood: int = 600                     # first steps: themes appear alone, all of them

    def allowed(self, t: int, n: int) -> np.ndarray:
        mask = np.ones(n)
        lo, hi = self.dormant_span
        if lo * self.T <= t < hi * self.T:
            mask[list(self.dormant)] = 0.0
        return mask

    def in_burst(self, t: int) -> bool:
        return self.burst_at is not None and self.burst_at <= t < self.burst_at + self.burst_len


def stream(world: World, emphasis: np.ndarray, schedule: Schedule, seed: int) -> list[Episode]:
    """The external life of one agent. Same seed -> same life (for counterfactuals)."""
    rng = np.random.default_rng(seed)
    burst_rng = np.random.default_rng(seed + 10_000)
    out = []
    for t in range(schedule.T):
        if t < schedule.childhood:   # "infancia": each theme is met alone before it mixes
            ep = world.episode((int(rng.integers(world.cfg.n_concepts)),), rng)
        else:
            ep = world.sample(rng, emphasis, schedule.allowed(t, world.cfg.n_concepts))
        # the burst replaces episodes but uses its own RNG, so the rest of life is identical
        if schedule.in_burst(t) and burst_rng.random() < schedule.burst_p:
            ep = world.episode((-1,), burst_rng)
        out.append(ep)
    return out


def probes(world: World, seed: int = 123, n: int = 40) -> dict[str, list[Episode]]:
    """Held-out probe sets (evaluated without learning)."""
    rng = np.random.default_rng(seed)
    k = world.cfg.n_concepts
    return {
        "single": [world.episode((int(rng.integers(k)),), rng) for _ in range(n)],
        "bridge": [world.episode(world.bridges[i % len(world.bridges)], rng) for i in range(n)],
        "decoy": [world.episode(world.decoys[i % len(world.decoys)], rng) for i in range(n)],
    }
