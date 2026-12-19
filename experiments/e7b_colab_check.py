"""Revisa, antes de correr E7b, que Ollama use la GPU y estima cuánto tardará.

    python experiments/e7b_colab_check.py --modelo qwen3.5:9b
Usa las mismas opciones que la corrida (ventana 8k, 300 tokens, sin razonamiento) y desglosa
en qué se va el tiempo de cada llamada: carga del modelo, lectura del prompt, generación y
lo que queda fuera de esas tres.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
import urllib.request

CALLS_PER_CONV = 30 + 6 * (50 + 2 * (4 * 3 + 6))
PROMPT_TOKENS_PER_CONV = 4_000_000   # upper bound: every call rereads its whole conversation
OUT_TOKENS_PER_CALL = 200
MAX_HOURS_PER_CONV = 1.5   # v2 measured about 1 h per conversation on an L4
FILLER = ("Luna conversa con Usx sobre su trabajo, sus dudas y lo que aprendió en el día. "
          "Repasan una lista de tareas, comparan dos opciones y deciden con calma. ")


def ollama_up(host) -> bool:
    try:
        urllib.request.urlopen(f"{host}/api/tags", timeout=5).read()
        return True
    except OSError:
        return False


def chat(host, model, text, ctx, predict=300):
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps({"model": model, "stream": False, "think": False,
                         "messages": [{"role": "user", "content": text}],
                         "options": {"num_predict": predict, "num_ctx": ctx,
                                     "temperature": 0.7}}).encode(),
        headers={"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    r["_wall"] = time.time() - t
    return r


def parts(r) -> dict:
    s = lambda k: (r.get(k) or 0) / 1e9
    d = {"pared": r["_wall"], "total": s("total_duration"), "carga": s("load_duration"),
         "prompt": s("prompt_eval_duration"), "gen": s("eval_duration"),
         "prompt_tok": r.get("prompt_eval_count") or 0, "gen_tok": r.get("eval_count") or 0}
    d["dentro_sin_explicar"] = max(0.0, d["total"] - d["carga"] - d["prompt"] - d["gen"])
    d["fuera_de_ollama"] = max(0.0, d["pared"] - d["total"])
    return d


def show(name, d):
    print(f"{name}: {d['pared']:.1f} s en total | carga {d['carga']:.1f} s | "
          f"lee {d['prompt_tok']} tokens en {d['prompt']:.1f} s | "
          f"genera {d['gen_tok']} tokens en {d['gen']:.1f} s | "
          f"sin explicar {d['dentro_sin_explicar'] + d['fuera_de_ollama']:.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="qwen3.5:9b")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--contexto", type=int, default=8192)
    ap.add_argument("--conversaciones", type=int, default=3)
    a = ap.parse_args()
    if not ollama_up(a.host):
        print("OJO: Ollama no está corriendo. Corre primero la celda 4 y luego esta otra vez.")
        raise SystemExit(1)
    t = time.time()
    chat(a.host, a.modelo, "Hola", a.contexto)   # loads the model with the run's window
    print(f"carga del modelo: {time.time() - t:.0f} s\n")
    short = []
    for i in range(3):
        r = chat(a.host, a.modelo, "Explica en un párrafo qué es la variabilidad de la "
                 "frecuencia cardiaca.", a.contexto)
        d = parts(r)
        short.append(d)
        show(f"respuesta corta {i + 1}", d)
        if i == 0:
            msg = r.get("message", {})
            thinking = len(msg.get("thinking") or "")
    # the first long prompt after a cold start also warms the GPU's large-batch kernels
    # (seen 18 Dec: 344 tokens/s cold against 2790 warm), so measure the second one
    chat(a.host, a.modelo, FILLER * 119 + "\nResume lo anterior en una frase.", a.contexto,
         predict=5)
    long = parts(chat(a.host, a.modelo, FILLER * 120 + "\nResume lo anterior en una frase.",
                      a.contexto, predict=60))
    show("prompt largo", long)
    if statistics.median(d["dentro_sin_explicar"] + d["fuera_de_ollama"] for d in short) > 3:
        # does the lost time depend on the window? (reloads the model once, then compares)
        alt = 32768 if a.contexto != 32768 else 8192
        chat(a.host, a.modelo, "Hola", alt)
        show(f"respuesta corta con ventana {alt}", parts(chat(
            a.host, a.modelo, "Explica en un párrafo qué es la variabilidad de la "
            "frecuencia cardiaca.", alt)))
    try:
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        ps = ""
    print("\n" + ps)

    short = short[1:] if len(short) > 1 else short   # the first one pays the cold start
    med = lambda k: statistics.median(d[k] for d in short)
    gen_tps = sum(d["gen_tok"] for d in short) / max(1e-9, sum(d["gen"] for d in short))
    prompt_tps = long["prompt_tok"] / long["prompt"] if long["prompt"] > 0 else 0.0
    assumed = prompt_tps <= 0
    if assumed:          # Ollama gave no timing for the prompt: assume a typical GPU speed
        prompt_tps = 2000.0
    extra = med("dentro_sin_explicar") + med("fuera_de_ollama") + med("carga")
    calls = a.conversaciones * CALLS_PER_CONV
    hours = (calls * (extra + OUT_TOKENS_PER_CALL / max(gen_tps, 1e-9))
             + a.conversaciones * PROMPT_TOKENS_PER_CONV / max(prompt_tps, 1e-9)) / 3600
    print(f"genera {gen_tps:.1f} tokens/s; lee {prompt_tps:.0f} tokens/s{' (supuesto)' if assumed else ''}; "
          f"tiempo extra por llamada {extra:.1f} s; razonamiento: "
          f"{'SÍ (' + str(thinking) + ' caracteres)' if thinking else 'no'}")
    print(f"unas {calls} llamadas: del orden de {hours:.1f} horas (cálculo aproximado); "
          f"se puede partir en varias sesiones, retoma desde Drive")

    problems = []
    if ps and "100% GPU" not in ps:
        problems.append("el modelo NO está entero en la GPU")
    if thinking:
        problems.append("el modelo está razonando antes de responder")
    if gen_tps < 15:
        problems.append("genera lento para una GPU")
    if med("carga") > 2:
        problems.append("Ollama recarga el modelo en cada llamada")
    if med("fuera_de_ollama") > 3:
        problems.append("se pierde tiempo entre Python y Ollama")
    if med("dentro_sin_explicar") > 3:
        problems.append("Ollama pierde tiempo dentro de cada llamada sin leer ni generar")
    if not assumed and prompt_tps < 300:
        problems.append("lee el prompt muy lento")
    if hours > MAX_HOURS_PER_CONV * a.conversaciones:
        problems.append(f"tardaría más de {MAX_HOURS_PER_CONV * a.conversaciones:.0f} horas")
    if problems:
        print("\nOJO: " + "; ".join(problems) + ". No corras la celda 7; manda esta salida a Claude.")
    else:
        print("\nTodo bien: puedes seguir con la celda 7.")


if __name__ == "__main__":
    main()
