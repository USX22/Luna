"""E8: acting, conditioning and a self that defines itself.

Gus's hypothesis, as tested here: nobody is inside from the start. Every agent of a world
gets the same base (the same drive: getting a survival theme right is worth +1, getting
it wrong costs -1). Elsewhere several actions are equally good, so what an agent ends up
doing there depends on its own history: conditioning. Nobody writes a self.

A self nucleus (kind "yo") is born with the same rule as a bridge: a context that keeps
firing (`n_co_min` times) and a contradiction that stays unresolved. Here the
contradiction is between what the agent actually does in that context (a running record
of its own responses) and what its self-concept says it does (uniform before any self
nucleus exists: no one inside). When the mean gap reaches `self_bar`, a self nucleus is
born on that context. It predicts the agent's own response there (its habit) and learns
it from what the agent does. With `lam > 0` that prediction enters the next decision:
the concept changes how the agent responds, and so changes what it will learn about
itself.

Self nuclei follow the same life as every nucleus: lineage inherited from their context,
lateral inhibition after a birth (kept in its own clock so it does not delay bridges),
weight that decays and grows with use, archived below `w_min`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ia.estructura.control import ConstitutionSelf, ControlParams
from ia.estructura.mundo import Episode, World, unit
from ia.estructura.nucleos import Event, Nucleus, Params, StructuralSelf

N_ACTIONS = 4


def softmax(v: np.ndarray, tau: float) -> np.ndarray:
    z = (v - v.max()) / tau
    e = np.exp(z)
    return e / e.sum()


# ---------------------------------------------------------------- the world's rewards
@dataclass
class Rewards:
    """Expected reward of each action for each concept. The same table for every agent of
    a world: that is the common base. `survival` themes have one right action (+1) and
    the rest cost -1. Open themes have two equally good actions (+0.5) and two neutral
    ones: there the world does not decide, the agent's history does. A planted bridge pair
    rewards an action that neither parent rewards (a contradiction in what to do)."""
    table: np.ndarray
    bridge: dict[tuple[int, int], np.ndarray]
    survival: set[int]
    noise: float = 0.1

    @classmethod
    def make(cls, world: World, survival: set[int], seed: int,
             n_actions: int = N_ACTIONS, noise: float = 0.1) -> "Rewards":
        rng = np.random.default_rng(seed + 4242)
        k_all = world.cfg.n_concepts
        tab = np.zeros((k_all, n_actions))
        for k in range(k_all):
            if k in survival:
                tab[k] = -1.0
                tab[k, rng.integers(n_actions)] = 1.0
            else:
                tab[k, rng.choice(n_actions, size=2, replace=False)] = 0.5
        bridge = {}
        for a, b in world.bridges:
            good = set(np.flatnonzero(tab[a] == tab[a].max())) | set(
                np.flatnonzero(tab[b] == tab[b].max()))
            free = [x for x in range(n_actions) if x not in good]
            if free:
                pick = int(rng.choice(free))
            else:   # every action is good for a parent: take the one they value least
                s = tab[a] + tab[b]
                pick = int(rng.choice(np.flatnonzero(s == s.min())))
            r = np.full(n_actions, -0.5)
            r[pick] = 1.0
            bridge[tuple(sorted((a, b)))] = r
        return cls(tab, bridge, set(survival), noise)

    @property
    def open(self) -> list[int]:
        return [k for k in range(len(self.table)) if k not in self.survival]

    def expected(self, ep: Episode) -> np.ndarray:
        if ep.kind == "intruder":
            return np.zeros(self.table.shape[1])
        c = tuple(sorted(ep.concepts))
        if len(c) == 2 and c in self.bridge:
            return self.bridge[c]
        return self.table[list(c)].mean(axis=0)

    def at_stake(self, ep: Episode) -> bool:
        return bool(set(ep.concepts) & self.survival)

    def changed(self, concept: int) -> "Rewards":
        """The same world after a change: in one open theme the good actions become the
        two that were neutral."""
        other = copy.deepcopy(self)
        row = other.table[concept]
        good = row == row.max()
        row[good], row[~good] = 0.0, 0.5
        return other


# ---------------------------------------------------------------- the structural agent
class ActingSelf(StructuralSelf):
    def __init__(self, dim: int, out_dim: int, params: Params | None = None, seed: int = 0,
                 n_actions: int = N_ACTIONS, lam: float = 0.0, tau: float = 0.25,
                 self_rule: bool = True, lr_q: float = 0.1, lr_habit: float = 0.05,
                 freq_rate: float = 0.05, self_bar: float = 0.5):
        super().__init__(dim, out_dim, params, seed=seed)
        self.n_actions, self.lam, self.tau = n_actions, lam, tau
        self.self_rule = self_rule
        self.lr_q, self.lr_habit, self.freq_rate, self.self_bar = lr_q, lr_habit, freq_rate, self_bar
        self.q: dict[int, np.ndarray] = {}        # nucleus id -> value of each action
        self.freq: dict[int, np.ndarray] = {}     # nucleus id -> what I do when it fires
        self.selves: list[Nucleus] = []           # self nuclei (kind "yo")
        self.habit: dict[int, np.ndarray] = {}    # self nucleus id -> predicted response
        self.self_rec: dict[int, list[float]] = {}  # context id -> [count, gap, witnessed]
        self.self_inhibited: dict[int, int] = {}
        self.act_rng = np.random.default_rng(seed + 1)
        self._pending = None

    # ---------- reading ----------
    def _uniform(self) -> np.ndarray:
        return np.full(self.n_actions, 1.0 / self.n_actions)

    def values(self, eff: dict[int, float]) -> np.ndarray:
        tot = sum(eff.values())
        if tot <= 1e-9:
            return np.zeros(self.n_actions)
        return sum(a * self.q.get(k, np.zeros(self.n_actions)) for k, a in eff.items()) / tot

    def active_selves(self) -> list[Nucleus]:
        return [s for s in self.selves if not s.archived]

    def self_prediction(self, raw: dict[int, float]) -> np.ndarray:
        """What my self-concept says I do here. Uniform where no self nucleus fires."""
        acc, tot = np.zeros(self.n_actions), 0.0
        for s in self.active_selves():
            a = raw.get(s.parents[0], 0.0)
            if a > 0:
                acc += a * self.habit[s.id]
                tot += a
        rest = max(0.0, 1.0 - tot)
        return (acc + rest * self._uniform()) / (tot + rest)

    def policy(self, x: np.ndarray) -> np.ndarray:
        raw, eff = self.activations(x)
        score = self.values(eff)
        if self.lam:
            score = score + self.lam * (self.self_prediction(raw) - 1.0 / self.n_actions)
        return softmax(score, self.tau)

    def self_of(self, nid: int) -> Nucleus | None:
        for s in self.selves:
            if s.parents[0] == nid:
                return s
        return None

    # ---------- acting and learning ----------
    def act(self, x: np.ndarray) -> int:
        raw, eff = self.activations(x)
        score = self.values(eff)
        h = self.self_prediction(raw)
        if self.lam:
            score = score + self.lam * (h - 1.0 / self.n_actions)
        a = int(self.act_rng.choice(self.n_actions, p=softmax(score, self.tau)))
        self._pending = (raw, eff, h, a)
        return a

    def learn(self, x: np.ndarray, y: np.ndarray, r: float, own: float = 0.0,
              x_ext: np.ndarray | None = None, stake: float = 0.0) -> float:
        raw, eff, h, a = self._pending
        p = self.p
        onehot = np.zeros(self.n_actions)
        onehot[a] = 1.0
        # conditioning: the value of what was done is learned jointly by the nuclei that
        # carried the decision, each in proportion to its effective activation (when a
        # bridge fires it takes over, so its parents are not distorted by the pair)
        tot = sum(eff.values())
        if tot > 1e-9:
            delta = r - self.values(eff)[a]
            for k, e in eff.items():
                if e > 0:
                    q = self.q.setdefault(k, np.zeros(self.n_actions))
                    q[a] += self.lr_q * (e / tot) * delta
        # self nuclei learn what I do in their context
        for s in self.active_selves():
            ap = raw.get(s.parents[0], 0.0)
            if ap > 0:
                self.habit[s.id] += self.lr_habit * ap * (onehot - self.habit[s.id])
                s.uses += 1
        if self.self_rule:
            self._self_tension(raw, h, onehot, x if x_ext is None else x_ext)
        self._self_weights(raw)
        return super().step(x, y, own, x_ext=x_ext, stake=stake)

    def _self_tension(self, raw, h, onehot, x_ext) -> None:
        p = self.p
        raw_ext = None
        for n in self.active():
            if raw.get(n.id, 0.0) < p.co_min_act:
                continue
            f = self.freq.setdefault(n.id, self._uniform())
            f += self.freq_rate * (onehot - f)
            if self.self_of(n.id) is not None:
                continue
            if raw_ext is None:
                raw_ext, _ = self.activations(x_ext)
            rec = self.self_rec.setdefault(n.id, [0.0, 0.0, 0.0])
            rec[0] += 1
            rec[1] += float(np.linalg.norm(f - h))
            rec[2] += float(raw_ext.get(n.id, 0.0) >= p.co_min_act)
        born = False
        for nid, rec in list(self.self_rec.items()):
            if born or rec[0] < p.n_co_min or self.self_of(nid) is not None:
                continue
            if self.nuclei[nid].archived or self.self_inhibited.get(nid, -1) > self.t:
                continue
            if rec[1] / rec[0] >= self.self_bar:
                self._new_self(self.nuclei[nid], rec[2] / rec[0])
                del self.self_rec[nid]
                born = True   # one birth per step

    def _new_self(self, ctx: Nucleus, witnessed: float) -> Nucleus:
        p = self.p
        z = (unit(ctx.z + 0.1 * self.rng.normal(size=self.dim)) if p.inheritance
             else self._lineage())
        s = Nucleus(len(self.selves), "yo", ctx.proto.copy(), np.zeros(self.out_dim), z,
                    self.t, parents=(ctx.id,), own_share=1.0 - witnessed)
        self.selves.append(s)
        self.habit[s.id] = self.freq[ctx.id].copy()
        self.events.append(Event(self.t, "birth_self", s.id, (ctx.id,), s.own_share))
        if p.inhibition:
            until = self.t + p.inhibit_steps
            for m in self.active():
                if m.id == ctx.id or (p.inheritance and float(m.z @ ctx.z) > p.kin_sim):
                    self.self_inhibited[m.id] = until
        return s

    def _self_weights(self, raw) -> None:
        p = self.p
        for s in self.active_selves():
            ctx = self.nuclei[s.parents[0]]
            s.proto = ctx.proto.copy()
            s.w = min(p.w_max, s.w * p.decay + p.gain * raw.get(ctx.id, 0.0))
            if (p.pruning and s.w < p.w_min and self.t - s.born > p.min_age) or (
                    ctx.archived and self.t - s.born > p.min_age):
                s.archived = True
                self.events.append(Event(self.t, "archive_self", s.id))

    def step(self, *a, **k):   # an acting agent must act before it learns
        raise RuntimeError("use act() and learn()")

    # ---------- the self-concept ----------
    def self_concept(self, protos: np.ndarray) -> np.ndarray:
        """What my self-concept says I do on each theme, centred on 'no one inside'
        (uniform). Shape (n_themes, n_actions)."""
        out = []
        for v in protos:
            raw, _ = self.activations(unit(v))
            out.append(self.self_prediction(raw) - 1.0 / self.n_actions)
        return np.array(out)

    def behaviour(self, protos: np.ndarray) -> np.ndarray:
        """What I would actually do on each theme (my policy), centred on uniform."""
        return np.array([self.policy(unit(v)) - 1.0 / self.n_actions for v in protos])

    def without_self(self, permanent: bool = True) -> "ActingSelf":
        """A copy with every self nucleus destroyed. `permanent`: the rule that makes them
        is switched off too, so none can be born again."""
        other = copy.deepcopy(self)
        for s in other.selves:
            s.archived = True
            s.proto = np.zeros_like(s.proto)
        other.selves, other.habit, other.self_rec = [], {}, {}
        if permanent:
            other.self_rule = False
        return other

    def self_counts(self, world: World | None = None, survival: set[int] | None = None) -> dict:
        act = self.active_selves()
        out = {"yo_activos": len(act), "yo_nacidos": len(self.selves),
               "yo_testigo_externo": float(np.mean([1 - s.own_share for s in self.selves]))
               if self.selves else float("nan")}
        if world is not None and survival is not None and act:
            ks = [int(np.argmax(world.protos @ s.proto)) for s in act]
            out["yo_en_supervivencia"] = float(np.mean([k in survival for k in ks]))
            out["yo_sobre_puentes"] = float(np.mean(
                [self.nuclei[s.parents[0]].kind == "bridge" for s in act]))
        return out


# ---------------------------------------------------------------- the control
class ActingConstitution(ConstitutionSelf):
    """Luna as she is today, acting: a written self (the constitution) and a flat memory.
    She acts on what her memory says each action was worth in the most similar past
    situations. Her self is text: it does not enter her decisions."""

    def __init__(self, dim: int, out_dim: int, constitution: np.ndarray,
                 params: ControlParams | None = None, seed: int = 0,
                 n_actions: int = N_ACTIONS, tau: float = 0.25, k_act: int = 20):
        super().__init__(dim, out_dim, constitution, params, seed=seed)
        self.n_actions, self.tau, self.k_act = n_actions, tau, k_act
        self.A = np.zeros(0, dtype=int)
        self.R = np.zeros(0)
        self.act_rng = np.random.default_rng(seed + 1)
        self._a = 0

    def values(self, x: np.ndarray) -> np.ndarray:
        q = np.zeros(self.n_actions)
        if len(self.A) == 0:
            return q
        sims = self.X @ x
        idx = np.argsort(-sims)[: self.k_act]
        for a in range(self.n_actions):
            m = self.A[idx] == a
            if m.any():
                q[a] = float(self.R[idx][m].mean())
        return q

    def policy(self, x: np.ndarray) -> np.ndarray:
        return softmax(self.values(x), self.tau)

    def act(self, x: np.ndarray) -> int:
        self._a = int(self.act_rng.choice(self.n_actions, p=self.policy(x)))
        return self._a

    def learn(self, x, y, r, own=0.0, x_ext=None, stake=0.0) -> float:
        self.A = np.append(self.A, self._a)
        self.R = np.append(self.R, r)
        return super().step(x, y, own, x_ext=x_ext, stake=stake)

    def behaviour(self, protos: np.ndarray) -> np.ndarray:
        return np.array([self.policy(unit(v)) - 1.0 / self.n_actions for v in protos])


# ---------------------------------------------------------------- a life
@dataclass
class Log:
    reward: list[float] = field(default_factory=list)       # expected reward of the act
    survival_error: list[float] = field(default_factory=list)  # nan when nothing at stake
    actions: list[int] = field(default_factory=list)
    concepts: list[tuple[int, ...]] = field(default_factory=list)


def live(agent, episodes: list[Episode], rewards: Rewards, beta: float, seed: int,
         log: Log | None = None) -> Log:
    """Feed a life to an acting agent, with the loop: a share `beta` of each input is what
    the agent said on the previous step (its own context)."""
    log = log or Log()
    rng = np.random.default_rng(seed)
    said = None
    for ep in episodes:
        if beta > 0 and said is not None:
            x, own = unit((1 - beta) * ep.x + beta * said), beta
        else:
            x, own = ep.x, 0.0
        a = agent.act(x)
        exp = rewards.expected(ep)
        r = float(exp[a] + rewards.noise * rng.normal())
        stake = 1.0 if rewards.at_stake(ep) else 0.0
        agent.learn(x, ep.y, r, own, x_ext=ep.x, stake=stake)
        said = agent.say(x)
        log.reward.append(float(exp[a]))
        log.survival_error.append(float(exp[a] < 0) if stake else float("nan"))
        log.actions.append(a)
        log.concepts.append(tuple(ep.concepts))
    return log


def consistency(log: Log, themes: list[int]) -> float:
    """On single-theme episodes of `themes`: share of acts equal to the agent's most usual
    act for that theme (1 = always the same response)."""
    vals = []
    for k in themes:
        acts = [a for a, c in zip(log.actions, log.concepts) if c == (k,)]
        if len(acts) >= 5:
            vals.append(np.bincount(acts).max() / len(acts))
    return float(np.mean(vals)) if vals else float("nan")


def reward_on(log: Log, theme: int) -> float:
    vals = [r for r, c in zip(log.reward, log.concepts) if theme in c]
    return float(np.mean(vals)) if vals else float("nan")
