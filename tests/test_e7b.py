import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_e7b_runs_simulated_and_resumes(tmp_path):
    cmd = [sys.executable, str(ROOT / "experiments" / "e7b_persona_llm.py"), "--simulado",
           "--conversaciones", "2", "--desde", "100", "--turnos", "6", "--salida", str(tmp_path),
           "--condiciones", "nombre", "estructura", "testigo"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    first = json.loads((tmp_path / "resumen.json").read_text("utf-8"))
    assert set(first["adherencia_media"]) == {"nombre", "estructura", "testigo"}
    state = json.loads((tmp_path / "estado" / "estructura_100.json").read_text("utf-8"))
    assert state["hecho"] and len(state["historia"]) == 12
    assert {p["turno"] for p in state["pruebas"]} == {5}
    # v3: the same scenarios in every conversation and condition; the conversation is the unit
    other = json.loads((tmp_path / "estado" / "nombre_101.json").read_text("utf-8"))
    assert [p["escenario"] for p in state["pruebas"]] == [p["escenario"] for p in other["pruebas"]]
    assert len(state["pruebas"]) == 6
    assert first["conversaciones"] == [100, 101]
    structure = json.loads((tmp_path / "estructura_100.json").read_text("utf-8"))
    assert structure["estructura"].startswith("Esto es lo que se ha formado en ti")
    # running again resumes from the saved state and gives the same numbers
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    again = json.loads((tmp_path / "resumen.json").read_text("utf-8"))
    assert again["adherencia_media"] == first["adherencia_media"]


def test_e7b_window_drops_oldest_and_keeps_system_and_tail():
    sys.path.insert(0, str(ROOT / "experiments"))
    import e7b_persona_llm as m
    hist = []
    for i in range(40):
        hist += [{"role": "user", "content": f"tarea {i} " * 20},
                 {"role": "assistant", "content": "respuesta " * 120}]
    tail = [{"role": "user", "content": "pregunta final"}]
    msgs, start = m.window("Eres Luna.", hist, tail, 8192)
    assert msgs[0] == {"role": "system", "content": "Eres Luna."} and msgs[-1] == tail[0]
    assert start > 0 and start % m.DROP_STEP == 0 and msgs[1] == hist[start]
    assert m.est_tokens(msgs) <= 8192 - m.REPLY_ROOM
    short, s0 = m.window("Eres Luna.", hist[:6], tail, 8192)
    assert s0 == 0 and len(short) == 8
