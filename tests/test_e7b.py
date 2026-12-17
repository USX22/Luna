import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_e7b_runs_simulated_and_resumes(tmp_path):
    cmd = [sys.executable, str(ROOT / "experiments" / "e7b_persona_llm.py"), "--simulado",
           "--conversaciones", "1", "--turnos", "6", "--salida", str(tmp_path),
           "--condiciones", "nombre", "estructura", "testigo"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    first = json.loads((tmp_path / "resumen.json").read_text("utf-8"))
    assert set(first["adherencia_media"]) == {"nombre", "estructura", "testigo"}
    state = json.loads((tmp_path / "estado" / "estructura_0.json").read_text("utf-8"))
    assert state["hecho"] and len(state["historia"]) == 12
    assert {p["turno"] for p in state["pruebas"]} == {5}
    structure = json.loads((tmp_path / "estructura_0.json").read_text("utf-8"))
    assert structure["estructura"].startswith("Esto es lo que se ha formado en ti")
    # running again resumes from the saved state and gives the same numbers
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    again = json.loads((tmp_path / "resumen.json").read_text("utf-8"))
    assert again["adherencia_media"] == first["adherencia_media"]
