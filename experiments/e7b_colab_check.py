"""Revisa, antes de correr E7b, que Ollama use la GPU y estima cuánto tardará.

    python experiments/e7b_colab_check.py --modelo qwen3.5:9b
Usa las mismas opciones que la corrida (ventana 32k, 300 tokens, sin razonamiento), así que
el modelo queda cargado tal como lo usará el experimento.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request

CALLS_PER_CONV = 30 + 6 * (50 + 2 * (4 * 3 + 6))


def chat(host, model, text, ctx):
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps({"model": model, "stream": False, "think": False,
                         "messages": [{"role": "user", "content": text}],
                         "options": {"num_predict": 300, "num_ctx": ctx,
                                     "temperature": 0.7}}).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="qwen3.5:9b")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--contexto", type=int, default=32768)
    ap.add_argument("--conversaciones", type=int, default=3)
    a = ap.parse_args()
    t = time.time()
    chat(a.host, a.modelo, "Hola", a.contexto)   # loads the model with the run's window
    print(f"carga del modelo: {time.time() - t:.0f} s")
    t = time.time()
    r = chat(a.host, a.modelo, "Explica en un párrafo qué es la variabilidad de la frecuencia "
             "cardiaca.", a.contexto)
    wall = time.time() - t
    msg = r.get("message", {})
    thinking = len(msg.get("thinking") or "")
    n = r.get("eval_count") or 0
    tps = n / (r.get("eval_duration") or 1) * 1e9 if n else 0.0
    print((msg.get("content") or "")[:200], "...")
    print(f"\n{wall:.1f} s por respuesta, {n} tokens, {tps:.1f} tokens/s, "
          f"razonamiento: {'SÍ (' + str(thinking) + ' caracteres)' if thinking else 'no'}")
    try:
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        ps = ""
    print(ps)
    on_gpu = "100% GPU" in ps
    calls = a.conversaciones * CALLS_PER_CONV
    hours = calls * (wall + 4) / 3600     # +4 s: long conversations read more context
    print(f"unas {calls} llamadas: del orden de {hours:.1f} horas")
    if not on_gpu and ps:
        print("\nOJO: el modelo NO está entero en la GPU. No sigas; manda esta salida a Claude.")
    elif thinking:
        print("\nOJO: el modelo está razonando antes de responder. Manda esta salida a Claude.")
    elif tps and tps < 15:
        print("\nOJO: va lento para una GPU. Manda esta salida a Claude.")
    else:
        print("\nTodo bien: puedes seguir con la celda 7.")


if __name__ == "__main__":
    main()
