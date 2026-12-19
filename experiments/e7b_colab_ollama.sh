#!/usr/bin/env bash
# Arranca Ollama en Colab con la GPU (lo llama el cuaderno de E7b).
# pciutils y lshw dejan que el instalador vea la GPU; un solo turno en paralelo y un solo
# modelo cargado para que la ventana de 32k quepa entera en la GPU.
set -u
apt-get -qq update > /dev/null 2>&1
apt-get -qq install -y pciutils lshw zstd > /dev/null 2>&1
command -v ollama > /dev/null || (curl -fsSL https://ollama.com/install.sh | sh > /tmp/ollama_install.log 2>&1)
pkill -f "ollama serve" > /dev/null 2>&1 && sleep 2
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=-1
export LD_LIBRARY_PATH="/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"
nohup ollama serve > /content/ollama.log 2>&1 &
for i in $(seq 1 60); do
  curl -s http://127.0.0.1:11434/api/tags > /dev/null && break
  sleep 1
done
if curl -s http://127.0.0.1:11434/api/tags > /dev/null; then
  echo "Ollama listo"
  grep -iE "inference compute|no compatible GPUs|cuda" /content/ollama.log | tail -3
else
  echo "Ollama no arrancó: revisa /content/ollama.log"; tail -20 /content/ollama.log
fi
