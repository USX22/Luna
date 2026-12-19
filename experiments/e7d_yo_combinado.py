"""E7d: yo combinado, un núcleo estable más un borde distintivo (prerregistrado).

    python experiments/e7d_yo_combinado.py               # 30 mundos nuevos x 6 vidas
    python experiments/e7d_yo_combinado.py --semillas 2  # prueba rápida

Mismo diseño y criterios que E7c, con la lectura "combinado" como la que decide.
Criterios fijados antes de correr: docs/investigacion/yo_estructural.md, sección 11.
Escribe evaluaciones/e7/e7d_<ts>.json y .md.
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool

from e7c_yo_distintivo import N_BIOS, OUT, decide, one_world, table

MODES = ("peso", "distintivo", "combinado")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, default=30)
    ap.add_argument("--desde", type=int, default=200)
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args()
    seeds = list(range(a.desde, a.desde + a.semillas))
    t0 = time.time()
    with Pool(a.procesos) as pool:
        per_world = pool.map(partial(one_world, modes=MODES), seeds)
    verdict = decide(per_world, mode="combinado")
    ts = int(time.time())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e7d_{ts}.json").write_text(json.dumps(
        {"semillas": seeds, "por_mundo": per_world, "decision": verdict}, indent=1))
    md = (f"# E7d: yo combinado ({len(seeds)} mundos x {N_BIOS} vidas)\n\n"
          f"{table(per_world, MODES)}\n\n## Decisión prerregistrada (lectura combinada)\n\n"
          f"```\n{json.dumps(verdict, indent=1, ensure_ascii=False)}\n```\n")
    (OUT / f"e7d_{ts}.md").write_text(md)
    print(md)
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
