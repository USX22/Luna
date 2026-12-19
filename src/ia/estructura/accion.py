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
             n_actions: int = N_ACTIONS, noise: float = 0.1, ties: bool = True) -> "Rewards":
        """`ties=False` (E9): each open theme has ONE good action, the same for everyone
        (the base says it is good, like sugar), and the rest is neutral."""
        rng = np.random.default_rng(seed + 4242)
        k_all = world.cfg.n_concepts
        tab = np.zeros((k_all, n_actions))
        for k in range(k_all):
            if k in survival:
                tab[k] = -1.0
                tab[k, rng.integers(n_actions)] = 1.0
            else:
                tab[k, rng.choice(n_actions, size=2 if ties else 1, replace=False)] = 0.5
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

    def personal(self, world: World, seed: int, n_pref: int = 2, n_avers: int = 2,
                 exclude: dict | None = None) -> tuple["Rewards", dict]:
        """One agent's own environment on top of the common base (E9).

        - aversion: in `n_avers` planned pairs of two open themes, the actions the base
          says are good there now cost -1 (it made this agent sick). Each theme alone is
          still as good as for everyone: only the pair turned aversive.
        - preference: in `n_pref` other open themes (not in an aversion) a neutral action
          is worth +1 to this agent; the base-good action keeps its +0.5: chocolate, on
          top of 'sweet is good'.
        `exclude`: personal contexts of someone else, avoided when possible (to build a
        witness whose own environment differs from this agent's).
        Returns the environment and which contexts are personal."""
        rng = np.random.default_rng(seed + 919)
        ex = exclude or {"preferencias": [], "aversiones": []}
        ex_themes = set(ex["preferencias"]) | {k for pr in ex["aversiones"] for k in pr}
        other = copy.deepcopy(self)
        cands = [tuple(sorted(d)) for d in world.decoys
                 if d[0] not in self.survival and d[1] not in self.survival]
        strict = [c for c in cands if not set(c) & ex_themes]
        other_pair = [c for c in cands if c not in ex["aversiones"]]
        pool = next((p for p in (strict, other_pair) if len(p) >= n_avers), cands)
        k = min(n_avers, len(pool))
        avers = [pool[i] for i in sorted(rng.choice(len(pool), size=k, replace=False))] if k else []
        for a, b in avers:
            r = self.table[[a, b]].mean(axis=0)   # what the base says about the pair
            for parent in (a, b):
                r[self.table[parent] == self.table[parent].max()] = -1.0
            other.bridge[(a, b)] = r
        in_avers = {t for pr in avers for t in pr}
        opens = [t for t in self.open if t not in in_avers]
        free_t = [t for t in opens if t not in ex_themes]
        pool_t = free_t if len(free_t) >= n_pref else opens
        prefs = sorted(rng.choice(pool_t, size=min(n_pref, len(pool_t)), replace=False).tolist())
        for t in prefs:
            row = other.table[t]
            row[int(rng.choice(np.flatnonzero(row == 0)))] = 1.0
        return other, {"preferencias": [int(x) for x in prefs],
                       "aversiones": [(int(a), int(b)) for a, b in avers]}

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
                 freq_rate: float = 0.05, self_bar: float = 0.5,
                 value_bridges: bool = False, v_bar: float = 0.8,
                 n_witness: int = 0, gamma: float = 0.5, part_trust: bool = True,
                 lr_trust: float = 0.05):
        """E9 switches. `value_bridges`: a bridge can also be born when two co-active
        themes keep getting a reward that their blended value does not predict (mean
        error >= v_bar over n_co_min co-activations): an aversion or a preference that
        belongs to the pair. `n_witness`: outside witnesses give advice (what each action
        will bring); the agent weighs each by how well it predicts, per nucleus when
        `part_trust` (it takes parts of each witness) or once per witness otherwise."""
        super().__init__(dim, out_dim, params, seed=seed)
        self.value_bridges, self.v_bar = value_bridges, v_bar
        self.vco: dict[tuple[int, int], list[float]] = {}
        self.n_witness, self.gamma, self.part_trust, self.lr_trust = (
            n_witness, gamma, part_trust, lr_trust)
        self.trust: dict[int, np.ndarray] = {}
        self.trust_global = np.full(n_witness, 0.5)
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

    def trust_of(self, eff: dict[int, float]) -> np.ndarray:
        if not self.part_trust:
            return self.trust_global.copy()
        tot = sum(eff.values())
        if tot <= 1e-9:
            return np.full(self.n_witness, 0.5)
        return sum(e * self.trust.get(k, np.full(self.n_witness, 0.5))
                   for k, e in eff.items()) / tot

    def trust_at(self, v: np.ndarray) -> np.ndarray:
        _, eff = self.activations(unit(v))
        return self.trust_of(eff)

    def _advice(self, eff, advice) -> np.ndarray:
        if advice is None or not self.n_witness:
            return np.zeros(self.n_actions)
        t = self.trust_of(eff)
        adv = np.asarray(advice)
        return self.gamma * (t[:, None] * (adv - adv.mean(axis=1, keepdims=True))).sum(axis=0)

    def self_of(self, nid: int) -> Nucleus | None:
        for s in self.selves:
            if s.parents[0] == nid:
                return s
        return None

    # ---------- acting and learning ----------
    def act(self, x: np.ndarray, advice=None) -> int:
        raw, eff = self.activations(x)
        qv = self.values(eff)
        h = self.self_prediction(raw)
        score = qv + self._advice(eff, advice)
        if self.lam:
            score = score + self.lam * (h - 1.0 / self.n_actions)
        a = int(self.act_rng.choice(self.n_actions, p=softmax(score, self.tau)))
        self._pending = (raw, eff, h, a, qv, advice)
        return a

    def learn(self, x: np.ndarray, y: np.ndarray, r: float, own: float = 0.0,
              x_ext: np.ndarray | None = None, stake: float = 0.0) -> float:
        raw, eff, h, a, qv, advice = self._pending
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
        if advice is not None and self.n_witness:
            err = np.abs(r - np.asarray(advice)[:, a])
            target = np.exp(-(err / 0.5) ** 2)
            if self.part_trust:
                if tot > 1e-9:
                    for k, e in eff.items():
                        if e > 0:
                            t = self.trust.setdefault(k, np.full(self.n_witness, 0.5))
                            t += self.lr_trust * (e / tot) * (target - t)
            else:
                self.trust_global += self.lr_trust * (target - self.trust_global)
        if self.value_bridges:
            self._value_tension(raw, abs(r - qv[a]), qv)
        if self.self_rule:
            self._self_tension(raw, h, onehot, x if x_ext is None else x_ext)
        self._self_weights(raw)
        return super().step(x, y, own, x_ext=x_ext, stake=stake)

    def _value_tension(self, raw, err: float, qv: np.ndarray) -> None:
        """Gus's bridge rule applied to what things are worth: two different themes fire
        together, and what happens keeps contradicting what their blend says it is
        worth. Unlike the outcome rule it does not ask the parents to disagree with each
        other: 'sweet is good' and 'this shape is fine' agree, and still the ice cream
        made me sick."""
        p = self.p
        on = [k for k, v in raw.items() if v >= p.co_min_act and self.nuclei[k].kind == "root"]
        for ii in range(len(on)):
            for jj in range(ii + 1, len(on)):
                a, b = self.nuclei[on[ii]], self.nuclei[on[jj]]
                if self.bridge_of(a.id, b.id) is not None or float(a.proto @ b.proto) >= p.distinct:
                    continue
                key = (min(a.id, b.id), max(a.id, b.id))
                rec = self.vco.setdefault(key, [0.0, 0.0])
                rec[0] += 1
                rec[1] += err
                if rec[0] < p.n_co_min or any(self.inhibited_until.get(k, -1) > self.t for k in key):
                    continue
                if rec[1] / rec[0] >= self.v_bar:
                    n = self._new_bridge(a, b, (a.pred + b.pred) / 2, 0.0)
                    self.q[n.id] = qv.copy()
                    self.events[-1] = Event(self.t, "birth_value_bridge", n.id, n.parents)
                    del self.vco[key]
                    return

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
         log: Log | None = None, witnesses: list[Rewards] | None = None,
         witness_noise: float = 0.2) -> Log:
    """Feed a life to an acting agent, with the loop: a share `beta` of each input is what
    the agent said on the previous step (its own context). `witnesses`: the environments
    each outside witness knows; before acting, each one says what every action will
    bring here (from what it sees of the outside episode, with noise)."""
    log = log or Log()
    rng = np.random.default_rng(seed)
    wrng = np.random.default_rng(seed + 31337)
    said = None
    for ep in episodes:
        if beta > 0 and said is not None:
            x, own = unit((1 - beta) * ep.x + beta * said), beta
        else:
            x, own = ep.x, 0.0
        if witnesses:
            advice = [w.expected(ep) + witness_noise * wrng.normal(size=len(w.table[0]))
                      for w in witnesses]
            a = agent.act(x, advice)
        else:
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
