"""Run the structural agent on Luna's REAL memory (local only; nothing leaves the machine).

    python -m ia.estructura.fuente_memoria                # uses ~/.luna/memoria.sqlite
    python -m ia.estructura.fuente_memoria --db otra.sqlite --guardar estructura.json

Each turn becomes a feature vector (hashed bag of words, no model needed) and what follows
it (the next turn) is the outcome. At the end the structure describes itself: the words that
define each nucleus and the bridges it grew. This answers step 5 of the NDP note: does the
structure look like how Gus organises his head, or like a flat list? Only Gus can judge that.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

from ia.estructura.mundo import unit
from ia.estructura.nucleos import Params, StructuralSelf

_WORD = re.compile(r"[a-záéíóúñü]{4,}", re.IGNORECASE)
STOP = set("""para pero como este esta esto estos estas porque cuando donde sobre entre
hasta desde tambien también todo toda todos todas algo nada muy más mas solo sólo bien
aquí aqui ahora tiene tienen hacer hace puede pueden será sería eres eres estoy estás
está están eso esa ese esos esas quiero creo dice dijo cosa cosas tengo tienes""".split())


def tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text) if w.lower() not in STOP]


def embed(words: list[str], dim: int) -> np.ndarray:
    v = np.zeros(dim)
    for w in words:
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 64) % 2 else -1.0
    return unit(v)


def load_turns(db: Path) -> list[str]:
    con = sqlite3.connect(str(db))
    rows = con.execute("SELECT content FROM episodes ORDER BY id").fetchall()
    return [r[0] for r in rows if r[0] and r[0].strip()]


def grow(turns: list[str], dim: int = 256, params: Params | None = None,
         seed: int = 0) -> tuple[StructuralSelf, list[list[str]]]:
    p = params or Params(theta_new=0.3, theta_act=0.2, theta_full=0.4, theta_learn=0.4,
                         co_min_act=0.5, disagree=0.5, tension_min=0.9)
    toks = [tokens(t) for t in turns]
    X = [embed(t, dim) for t in toks]
    agent = StructuralSelf(dim, dim, p, seed=seed)
    members: dict[int, Counter] = {}
    for i in range(len(X) - 1):
        agent.step(X[i], X[i + 1])
        raw, _ = agent.activations(X[i])
        if raw:
            k = max(raw, key=raw.get)
            members.setdefault(k, Counter()).update(toks[i])
    agent.members = members   # words seen by each nucleus, to name it
    return agent, toks


def describe(agent: StructuralSelf, top: int = 6) -> dict:
    """The self, in words, read from the structure: heaviest nuclei first."""
    def name(n) -> list[str]:
        c = agent.members.get(n.id)
        if c:
            return [w for w, _ in c.most_common(top)]
        return [] if n.kind == "root" else name(agent.nuclei[n.parents[0]]) + \
            ["+"] + name(agent.nuclei[n.parents[1]])
    act = sorted(agent.active(), key=lambda n: -n.w)
    return {
        "nucleos": [{"id": n.id, "tipo": n.kind, "peso": round(n.w, 3), "palabras": name(n),
                     "padres": list(n.parents)} for n in act],
        "dormidos": sum(n.archived for n in agent.nuclei),
        "conteo": agent.counts(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    home = Path.home() / ".luna"
    ap.add_argument("--db", type=Path, default=home / "memoria.sqlite")
    ap.add_argument("--guardar", type=Path, help="write the self-description as JSON")
    args = ap.parse_args()
    turns = load_turns(args.db)
    if len(turns) < 50:
        print(f"Solo hay {len(turns)} turnos en {args.db}; hacen falta al menos 50.")
        return
    agent, _ = grow(turns)
    d = describe(agent)
    print(f"{len(turns)} turnos -> {d['conteo']}")
    for n in d["nucleos"][:25]:
        tag = "puente" if n["tipo"] == "bridge" else "núcleo"
        print(f"  {tag:7} peso {n['peso']:.2f}: {' '.join(n['palabras'])}")
    if args.guardar:
        args.guardar.write_text(json.dumps(d, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()
