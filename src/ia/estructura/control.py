"""The control group: Luna as she is today, reduced to the same world.

- Constitution: a fixed self written beforehand. To be fair it is an ACCURATE description
  of the agent's biography at design time (the prototype mix of the concepts it was going
  to live with), like a constitution written by someone who knows her.
- Self-model: a list of interests that reflection updates every `reflect_every` steps with
  at most 3 changes (as `ia.reflection.MAX_CHANGES`), capped in size.
- Memory: a flat episodic store (as `ia.memory.Memory`): every episode is kept; recall is
  nearest-neighbour search. Nothing changes the structure; only the stored text grows.

Her self is what the system prompt says: alpha * constitution + (1 - alpha) * self-model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ia.estructura.mundo import unit

MAX_CHANGES = 3


@dataclass
class ControlParams:
    alpha: float = 0.8           # share of the system prompt taken by the constitution
    k: int = 5
    reflect_every: int = 250
    max_interests: int = 8
    memory_cap: int | None = None   # None = keep everything (Luna today)
    kappa: float = 0.5


class ConstitutionSelf:
    def __init__(self, dim: int, out_dim: int, constitution: np.ndarray,
                 params: ControlParams | None = None, seed: int = 0):
        self.p = params or ControlParams()
        self.dim, self.out_dim = dim, out_dim
        self.constitution = unit(constitution)
        self.interests: list[np.ndarray] = []
        self.X = np.zeros((0, dim))
        self.Y = np.zeros((0, out_dim))
        self.t = 0
        self.rng = np.random.default_rng(seed)
        self.reflections: list[int] = []   # number of self-model changes per reflection

    def _recall(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(self.X) == 0:
            return np.zeros((0, self.dim)), np.zeros((0, self.out_dim)), np.zeros(0)
        sims = self.X @ x
        idx = np.argsort(-sims)[: self.p.k]
        return self.X[idx], self.Y[idx], sims[idx]

    def predict(self, x: np.ndarray) -> np.ndarray:
        if len(self.X) == 0:
            return np.zeros(self.out_dim)
        _, Y, s = self._recall(x)
        w = np.maximum(s, 0) + 1e-6
        return (w[:, None] * Y).sum(axis=0) / w.sum()

    def say(self, x: np.ndarray) -> np.ndarray:
        if len(self.X) == 0:
            return unit(self.p.kappa * self.self_vector() + x)
        X, _, _ = self._recall(x)
        return unit(unit(X.mean(axis=0)) + self.p.kappa * self.self_vector())

    def step(self, x: np.ndarray, y: np.ndarray, own: float = 0.0,
             x_ext: np.ndarray | None = None, stake: float = 0.0) -> float:
        err = float(np.linalg.norm(y - self.predict(x)))
        self.X = np.vstack([self.X, x])
        self.Y = np.vstack([self.Y, y])
        if self.p.memory_cap is not None and len(self.X) > self.p.memory_cap:
            self.X, self.Y = self.X[-self.p.memory_cap:], self.Y[-self.p.memory_cap:]
        self.t += 1
        if self.t % self.p.reflect_every == 0:
            self._reflect()
        return err

    def _reflect(self) -> None:
        """Summarise recent memory into <=3 interests (k-means on the last window)."""
        recent = self.X[-self.p.reflect_every:]
        k = min(3, len(recent))
        cents = recent[self.rng.choice(len(recent), size=k, replace=False)]
        for _ in range(10):
            lab = np.argmax(recent @ cents.T, axis=1)
            cents = np.array([unit(recent[lab == c].mean(axis=0)) if (lab == c).any()
                              else cents[c] for c in range(k)])
        changes = 0
        for c in cents:
            if changes >= MAX_CHANGES:
                break
            if all(float(c @ i) < 0.8 for i in self.interests):
                self.interests.append(c)
                changes += 1
        self.interests = self.interests[-self.p.max_interests:]
        self.reflections.append(changes)

    def self_vector(self) -> np.ndarray:
        if not self.interests:
            return self.constitution.copy()
        interests = unit(np.mean(self.interests, axis=0))
        return unit(self.p.alpha * self.constitution + (1 - self.p.alpha) * interests)

    def lesion(self, frac: float, seed: int = 0) -> "ConstitutionSelf":
        import copy
        other = copy.deepcopy(self)
        rng = np.random.default_rng(seed)
        keep = rng.random(len(other.X)) >= frac
        other.X, other.Y = other.X[keep], other.Y[keep]
        return other

    def counts(self) -> dict[str, int]:
        return {"recuerdos": len(self.X), "intereses": len(self.interests)}
