"""The structural agent: a self made of memory nuclei that grow, inhibit and sleep.

Rules (all local; no central designer decides what is born):

1. Root nuclei (themes, people, projects). An input that matches no active nucleus first
   looks in the archive (a sleeping nucleus can wake up); if nothing matches, a new root is
   born (ART-style novelty). Each root gets an intrinsic state `z` that never changes with
   learning: its lineage.
2. Bridge nuclei (Gus's rule). When two nuclei co-activate repeatedly AND contradict each
   other (they predict different things) AND the contradiction stays unresolved (the error
   of the blended prediction stays high), a bridge is born. It fires only when both parents
   fire (a conjunction, the "corpus callosum" between them) and, when active, it takes over
   from its parents (the specific explains what the general could not). Its `z` is
   inherited from both parents.
3. Lateral inhibition (Nisioti et al. 2024). After a birth, the parents and their kin
   (nuclei of the same lineage, by `z`) cannot give birth for `inhibit_steps` steps.
4. Pruning that archives. Every nucleus loses weight with time and gains it with use. Below
   `w_min` it is archived with all its state (asleep, not deleted).

The self of the agent is read from the structure only: S = sum of the weighted
prototypes of its active nuclei. Nothing is written as instructions.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ia.estructura.mundo import unit


@dataclass
class Params:
    theta_new: float = 0.55      # vigilance: below this similarity to every root, novel
    theta_act: float = 0.45      # similarity at which a root starts to fire
    theta_full: float = 0.70     # similarity at which a root fires fully (a pair still does)
    lr_proto: float = 0.03
    theta_learn: float = 0.85    # a root reshapes its prototype only on a good match (ART)
    merge_sim: float = 0.92      # two roots this similar are the same nucleus
    distinct: float = 0.5        # a bridge links two DIFFERENT things (prototype cos below)
    lr_pred: float = 0.10
    co_min_act: float = 0.6      # both parents must fire clearly to count as co-activation
    n_co_min: int = 12           # repeated co-activation
    disagree: float = 1.0        # parents must predict different outcomes (distance)
    tension_min: float = 1.0     # mean unresolved error needed to give birth
    co_only_min: float = 0.05    # (ablation "solo coactivación") mean co-activation needed
    inhibit_steps: int = 200
    kin_sim: float = 0.7         # lineage similarity that counts as kin
    decay: float = 0.9985
    gain: float = 0.02
    w_max: float = 1.5
    w_min: float = 0.05
    slow_factor: float = 10.0     # the slow weight changes this many times more slowly
    bridge_budget: int | None = None  # at most this many active bridges (None = no limit)
    purpose_sim: float = 0.7      # how close a parent must be to a purpose theme
    witness: bool = False         # a contradiction counts only if the outside world shows it
    need_rate: float = 0.01       # how fast a nucleus' 'need' follows its costly errors
    retention: bool = False       # only bridges tied to the agent's need stay and consolidate
    surprise_k: float | None = None   # own bar for a birth: mean error + k sd of its errors
    surprise_rate: float = 0.002  # memory of that running mean and sd (~500 steps)
    sleep_margin: float = 0.5     # in sleep, a bridge that predicts what a parent already
                                  # predicts (closer than this) adds nothing and is let go
    min_age: int = 300
    kappa: float = 0.5           # how much the self colours what the agent says (loop)
    # switches for ablations
    bridges: bool = True
    contradiction: bool = True   # False = bridges from co-activation alone (Hebbian)
    inhibition: bool = True
    pruning: bool = True
    inheritance: bool = True
    higher_order: bool = False   # allow bridges between bridges (off in E7 v1)


@dataclass
class Nucleus:
    id: int
    kind: str                     # "root" | "bridge"
    proto: np.ndarray
    pred: np.ndarray
    z: np.ndarray                 # intrinsic, inherited state (lineage)
    born: int
    parents: tuple[int, ...] = ()
    w: float = 0.5
    w_slow: float = 0.5           # same rule as w, slow_factor times slower
    need: float = 0.0             # how much it is involved where errors cost the agent
    archived: bool = False
    own_share: float = 0.0        # share of self-generated context in the evidence for its birth
    uses: int = 0


@dataclass
class Event:
    t: int
    kind: str                     # "birth_root" | "birth_bridge" | "archive" | "wake"
    nucleus: int
    parents: tuple[int, ...] = ()
    own_share: float = 0.0


class StructuralSelf:
    def __init__(self, dim: int, out_dim: int, params: Params | None = None, seed: int = 0,
                 purpose: np.ndarray | None = None):
        """`purpose`: optional rows of theme vectors the agent is for. When given, only
        contradictions that touch one of them may give birth to a bridge."""
        self.p = params or Params()
        self.purpose = None if purpose is None else np.atleast_2d(purpose)
        self.released: set[int] = set()   # bridges let go by retention: they do not wake
        self.err_mu, self.err_var = 0.0, 0.0   # running surprise statistics
        self._x_ext = np.zeros(dim)
        self.dim, self.out_dim = dim, out_dim
        self.rng = np.random.default_rng(seed)
        self.nuclei: list[Nucleus] = []
        self.t = 0
        self.co: dict[tuple[int, int], list[float]] = {}  # pair -> [count, tension, own]
        self.inhibited_until: dict[int, int] = {}
        self.events: list[Event] = []
        self._last_out = np.zeros(dim)

    # ---------- structure ----------
    def active(self) -> list[Nucleus]:
        return [n for n in self.nuclei if not n.archived]

    def bridge_of(self, i: int, j: int) -> Nucleus | None:
        key = tuple(sorted((i, j)))
        for n in self.nuclei:
            if n.kind == "bridge" and tuple(sorted(n.parents)) == key:
                return n
        return None

    def _lineage(self) -> np.ndarray:
        return unit(self.rng.normal(size=self.dim))

    def _new_root(self, x: np.ndarray, y: np.ndarray, own: float) -> Nucleus:
        n = Nucleus(len(self.nuclei), "root", x.copy(), y.copy(), self._lineage(), self.t,
                    own_share=own)
        self.nuclei.append(n)
        self.events.append(Event(self.t, "birth_root", n.id, (), own))
        return n

    def _new_bridge(self, a: Nucleus, b: Nucleus, y: np.ndarray, own: float) -> Nucleus:
        if self.p.inheritance:
            z = unit(a.z + b.z + 0.1 * self.rng.normal(size=self.dim))
        else:
            z = self._lineage()
        n = Nucleus(len(self.nuclei), "bridge", unit(a.proto + b.proto), y.copy(), z, self.t,
                    parents=(a.id, b.id), own_share=own)
        self.nuclei.append(n)
        self.events.append(Event(self.t, "birth_bridge", n.id, n.parents, own))
        if self.p.inhibition:
            until = self.t + self.p.inhibit_steps
            for m in self.active():
                kin = any(float(m.z @ par.z) > self.p.kin_sim for par in (a, b)) \
                    if self.p.inheritance else m.id in (a.id, b.id)
                if kin or m.id in (a.id, b.id):
                    self.inhibited_until[m.id] = until
        return n

    def _ancestors(self, n: Nucleus) -> set[int]:
        out, stack = set(), list(n.parents)
        while stack:
            k = stack.pop()
            if k not in out:
                out.add(k)
                stack.extend(self.nuclei[k].parents)
        return out

    # ---------- dynamics ----------
    def activations(self, x: np.ndarray) -> tuple[dict[int, float], dict[int, float]]:
        """Raw activation of each active nucleus, and effective activation after children
        (bridges) take over from their parents."""
        raw: dict[int, float] = {}
        for n in self.nuclei:   # parents always come before children
            if n.archived:
                continue
            if n.kind == "root":
                c = float(x @ n.proto)
                raw[n.id] = float(np.clip((c - self.p.theta_act)
                                          / (self.p.theta_full - self.p.theta_act), 0, 1))
            else:
                a, b = (raw.get(k, 0.0) for k in n.parents)
                both = a >= self.p.co_min_act and b >= self.p.co_min_act
                raw[n.id] = float(np.sqrt(a * b)) if both else 0.0
        eff = dict(raw)
        for n in self.nuclei:
            if not n.archived and n.kind == "bridge" and raw[n.id] > 0:
                for k in self._ancestors(n):
                    if k in eff:
                        eff[k] *= (1.0 - min(1.0, raw[n.id]))
        return raw, eff

    def predict(self, x: np.ndarray) -> np.ndarray:
        _, eff = self.activations(x)
        tot = sum(eff.values())
        if tot <= 1e-9:
            return np.zeros(self.out_dim)
        return sum(a * self.nuclei[k].pred for k, a in eff.items()) / tot

    def say(self, x: np.ndarray) -> np.ndarray:
        """What the agent puts back into its own context: its activated structure,
        coloured by its self. This is the 'contexto propio' that closes the loop."""
        _, eff = self.activations(x)
        v = np.zeros(self.dim)
        for k, a in eff.items():
            v += a * self.nuclei[k].w * self.nuclei[k].proto
        return unit(unit(v) + self.p.kappa * self.self_vector())

    def step(self, x: np.ndarray, y: np.ndarray, own: float = 0.0,
             x_ext: np.ndarray | None = None, stake: float = 0.0) -> float:
        """One experience. `own` = share of the input that the agent generated itself;
        `x_ext` = the part that came from outside (the witness looks only at it);
        `stake` = how much getting this wrong costs the agent (0 = nothing at stake). The
        world gives the cost, never a list of what matters: each nucleus' need is learned
        from its own errors where something was at stake.
        Returns the prediction error made BEFORE learning."""
        p = self.p
        self._x_ext = x if x_ext is None else x_ext
        roots = [n for n in self.active() if n.kind == "root"]
        best = max((float(x @ n.proto) for n in roots), default=-1.0)
        if best < p.theta_new:
            sleeping = [n for n in self.nuclei if n.archived and n.kind == "root"]
            wake = max(sleeping, key=lambda n: float(x @ n.proto), default=None)
            if wake is not None and float(x @ wake.proto) >= p.theta_new:
                wake.archived, wake.w = False, 0.5
                self.events.append(Event(self.t, "wake", wake.id))
            else:
                self._new_root(x, y, own)
        # sleeping bridges wake when both parents are awake again
        for n in self.nuclei:
            if n.archived and n.kind == "bridge" and n.id not in self.released and all(
                    not self.nuclei[k].archived for k in n.parents):
                raw, _ = self.activations(x)
                if all(raw.get(k, 0) >= p.co_min_act for k in n.parents):
                    n.archived, n.w = False, 0.5
                    self.events.append(Event(self.t, "wake", n.id))

        raw, eff = self.activations(x)
        tot = sum(eff.values())
        y_hat = (sum(a * self.nuclei[k].pred for k, a in eff.items()) / tot
                 if tot > 1e-9 else np.zeros(self.out_dim))
        err = float(np.linalg.norm(y - y_hat))
        for n in self.active():
            n.need += p.need_rate * (raw.get(n.id, 0.0) * stake * err - n.need)
        a = p.surprise_rate
        self.err_mu += a * (err - self.err_mu)
        self.err_var += a * ((err - self.err_mu) ** 2 - self.err_var)

        # local learning. A root learns its shape and what follows it only from inputs
        # that are clearly about it alone (ART resonance); a bridge learns from the
        # conjunction it detects. Nobody absorbs an error that belongs to a pair.
        for n in self.active():
            if n.kind == "root" and float(x @ n.proto) >= p.theta_learn:
                n.proto = unit(n.proto + p.lr_proto * (x - n.proto))
                n.pred += p.lr_pred * (y - n.pred)
                n.uses += 1
            elif n.kind == "bridge" and raw.get(n.id, 0.0) > 0:
                n.pred += p.lr_pred * raw[n.id] * (y - n.pred)
                n.uses += 1
        for n in self.active():
            if n.kind == "bridge":
                n.proto = unit(sum(self.nuclei[k].proto for k in n.parents))

        if p.bridges:
            self._tension(raw, err, own)

        self._merge()
        # weight: decays with time, grows with use; below threshold -> archive
        for n in self.active():
            r = raw.get(n.id, 0.0)
            n.w = min(p.w_max, n.w * p.decay + p.gain * r)
            # slow weight: same equilibrium, slow_factor times slower; it lives in the
            # nucleus (a lesion destroys it too) and is kept, frozen, while archived
            slow_decay = 1.0 - (1.0 - p.decay) / p.slow_factor
            needed = not (p.retention and n.kind == "bridge") or self.is_needed(n)
            if needed:   # under retention, only needed bridges consolidate
                n.w_slow = min(p.w_max, n.w_slow * slow_decay + p.gain / p.slow_factor * r)
            elif self.t - n.born > p.min_age:   # and the rest are let go (archived)
                n.archived = True
                self.released.add(n.id)
                self.events.append(Event(self.t, "release", n.id))
                continue
            if p.pruning and n.w < p.w_min and self.t - n.born > p.min_age:
                n.archived = True
                self.events.append(Event(self.t, "archive", n.id))
        self.t += 1
        return err

    def _merge(self) -> None:
        """Two roots that became the same thing fuse (the younger is archived and its
        weight passes to the older): consolidation, not deletion."""
        roots = [n for n in self.active() if n.kind == "root"]
        for i in range(len(roots)):
            for j in range(i + 1, len(roots)):
                a, b = roots[i], roots[j]
                if not a.archived and not b.archived and float(a.proto @ b.proto) > self.p.merge_sim:
                    a.w = min(self.p.w_max, a.w + b.w)
                    a.w_slow = min(self.p.w_max, a.w_slow + b.w_slow)
                    b.archived = True
                    b.proto = a.proto.copy()
                    self.events.append(Event(self.t, "merge", b.id, (a.id,)))

    def _tension(self, raw: dict[int, float], err: float, own: float) -> None:
        p = self.p
        on = [k for k, a in raw.items() if a >= p.co_min_act
              and (p.higher_order or self.nuclei[k].kind == "root")]
        if p.witness:   # both themes must be present in what came from outside
            raw_ext, _ = self.activations(self._x_ext)
            on = [k for k in on if raw_ext.get(k, 0.0) >= p.co_min_act]
        n_bridges = sum(n.kind == "bridge" for n in self.active())
        for ii in range(len(on)):
            for jj in range(ii + 1, len(on)):
                i, j = on[ii], on[jj]
                a, b = self.nuclei[i], self.nuclei[j]
                if i in self._ancestors(b) or j in self._ancestors(a):
                    continue
                if self.bridge_of(i, j) is not None:
                    continue
                if float(a.proto @ b.proto) >= p.distinct:
                    continue
                if self.purpose is not None and not (
                        self._on_purpose(a) or self._on_purpose(b)):
                    continue
                key = (min(i, j), max(i, j))
                rec = self.co.setdefault(key, [0.0, 0.0, 0.0])
                strength = raw[i] * raw[j]
                if p.contradiction:
                    contradict = float(np.linalg.norm(a.pred - b.pred)) > p.disagree
                    evidence = err if contradict else 0.0
                else:
                    evidence = strength
                rec[0] += 1
                rec[1] += evidence
                rec[2] += own
                if rec[0] < p.n_co_min:
                    continue
                if any(self.inhibited_until.get(k, -1) > self.t for k in key):
                    continue
                if p.bridge_budget is not None and n_bridges >= p.bridge_budget:
                    continue
                mean = rec[1] / rec[0]
                if p.surprise_k is not None:   # the bar comes from the agent's own surprise
                    bar = self.err_mu + p.surprise_k * float(np.sqrt(max(self.err_var, 0.0)))
                else:
                    bar = p.tension_min if p.contradiction else p.co_only_min
                if mean >= bar:
                    self._new_bridge(a, b, (a.pred + b.pred) / 2,
                                     rec[2] / rec[0])
                    del self.co[key]
                    return   # one birth per step

    # ---------- offline ----------
    def sleep(self) -> int:
        """A stretch with no input: the structure reviews its bridges and lets go of the
        ones that predict nothing their parents do not already predict. Uses no outside
        information. Returns how many were let go."""
        gone = 0
        for n in self.active():
            if n.kind != "bridge" or self.t - n.born <= self.p.min_age:
                continue
            ps = [self.nuclei[k].pred for k in n.parents]
            refs = ps + [np.mean(ps, axis=0)]
            if min(float(np.linalg.norm(n.pred - r)) for r in refs) < self.p.sleep_margin:
                n.archived = True
                self.released.add(n.id)
                self.events.append(Event(self.t, "sleep_release", n.id))
                gone += 1
        return gone

    def wake_archive(self) -> int:
        """Wake every archived nucleus that still has its shape (pruned by disuse, not
        destroyed and not let go). Returns how many woke."""
        woke = 0
        for n in self.nuclei:
            if n.archived and n.id not in self.released and float(np.linalg.norm(n.proto)) > 0:
                n.archived, n.w = False, 0.5
                self.events.append(Event(self.t, "wake", n.id))
                woke += 1
        return woke

    def familiarity(self, xs: list[np.ndarray]) -> float:
        """How much a trace of experiences resonates with this structure: mean over the
        trace of the use-weighted activation of its nuclei."""
        vals = []
        for x in xs:
            raw, _ = self.activations(x)
            num = sum(self.nuclei[k].w * a for k, a in raw.items())
            den = sum(n.w for n in self.active()) or 1.0
            vals.append(num / den)
        return float(np.mean(vals))

    def mean_need(self) -> float:
        roots = [n.need for n in self.active() if n.kind == "root"]
        return float(np.mean(roots)) if roots else 0.0

    def is_needed(self, n: Nucleus) -> bool:
        """Tied to what the agent needs to keep going: the nucleus, or one of its parents,
        carries at least the average need of the agent's roots."""
        m = self.mean_need()
        if m <= 0:
            return True
        return max([n.need] + [self.nuclei[k].need for k in n.parents]) >= m

    def _on_purpose(self, n: Nucleus) -> bool:
        return bool(np.max(self.purpose @ n.proto) >= self.p.purpose_sim)

    # ---------- the self, read from structure ----------
    def self_vector(self, mode: str = "peso", by_need: bool = False) -> np.ndarray:
        """The self read from the structure.

        - "peso": every active nucleus weighted by its use (what the agent IS made of).
        - "distintivo": weights centred on the agent's own mean weight, so what every
          nucleus shares cancels out and what this life leans on stands out (what makes
          the agent DIFFERENT). Needs no population: it only uses the agent's own weights.
        - "combinado": a stable core plus a distinctive edge, with equal say:
          unit(unit(peso) + unit(distintivo)).
        - "peso_lento", "distintivo_lento": the same readouts from the slow weights.
        - "combinado_lento": the stable core read from the slow weights, the edge from
          the fast ones: unit(unit(peso_lento) + unit(distintivo)).
        - "distintivo_dos_ritmos": unit(unit(distintivo_lento) + unit(distintivo)).

        With `by_need`, every weight is first multiplied by 1 + need / mean need: the
        structure keeps everything, but what the agent needs to keep going weighs more
        when the self is read.
        """
        pairs = {"combinado": ("peso", "distintivo"),
                 "combinado_lento": ("peso_lento", "distintivo"),
                 "distintivo_dos_ritmos": ("distintivo_lento", "distintivo")}
        if mode in pairs:
            a, b = pairs[mode]
            return unit(self.self_vector(a, by_need) + self.self_vector(b, by_need))
        act = self.active()
        if mode in ("peso", "distintivo"):
            base = [n.w for n in act]
        elif mode in ("peso_lento", "distintivo_lento"):
            base = [n.w_slow for n in act]
        else:
            raise ValueError(f"modo desconocido: {mode}")
        if by_need:
            m = self.mean_need()
            if m > 0:
                base = [w * (1.0 + n.need / m) for w, n in zip(base, act)]
        if mode.startswith("distintivo"):
            mean = float(np.mean(base)) if act else 0.0
            ws = [w - mean for w in base]
        else:
            ws = base
        v = np.zeros(self.dim)
        for w, n in zip(ws, act):
            v += w * n.proto
        return unit(v)

    def lineage_vector(self) -> np.ndarray:
        v = np.zeros(self.dim)
        for n in self.active():
            v += n.w * n.z
        return unit(v)

    def lesion(self, frac: float, seed: int = 0) -> "StructuralSelf":
        """A copy with a random fraction of its active nuclei removed (archived and
        unable to wake: as if destroyed)."""
        other = copy.deepcopy(self)
        rng = np.random.default_rng(seed)
        act = other.active()
        k = int(round(frac * len(act)))
        for idx in rng.choice(len(act), size=k, replace=False):
            n = act[idx]
            n.archived = True
            n.proto = np.zeros_like(n.proto)   # destroyed: cannot wake
        return other

    def counts(self) -> dict[str, int]:
        act = self.active()
        return {
            "activos": len(act),
            "raices": sum(n.kind == "root" for n in act),
            "puentes": sum(n.kind == "bridge" for n in act),
            "archivados": sum(n.archived for n in self.nuclei),
            "total": len(self.nuclei),
            "despertares": sum(e.kind == "wake" for e in self.events),
        }
