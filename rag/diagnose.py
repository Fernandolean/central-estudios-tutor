"""Comprobación rápida de que el chat RAG de FARMACIA3 puede funcionar:
Ollama, modelos, carpetas de asignatura, índice. Adaptado del `diagnose.py`
que pide FERNANDOGPT_FARMACIA_PROYECTO.md (sección 35) a lo que este
proyecto realmente usa -- sin Qdrant/GPU-check propietario, reutilizando
`cargar_config` e `Indice.cargar` ya existentes en vez de reimplementar nada.

Uso:
    python -m rag.diagnose
"""
import argparse
import shutil
import sys
from pathlib import Path

import requests

from pipeline.utils import cargar_config
from .store import Indice

CONFIG_POR_DEFECTO = str(Path(__file__).resolve().parent.parent / "config.yaml")

# Debe coincidir con ASIGNATURAS de indexar.py -- se duplica aquí a propósito
# (mismo motivo que rag/app.py duplica ASIGNATURAS_INFO): diagnose.py no
# debería importar indexar.py solo por esta lista, y así queda sin
# dependencias además de las que ya usa el propio chat.
ASIGNATURAS = [
    "01_Química Farmacéutica",
    "02_Bioquímica Clínica",
    "03_Farmacología",
    "04_Metodología de la Investigación",
    "05_Microbiología y Parasitología Clínica",
    "06_Tecnología Farmacéutica",
]


class Resultado:
    def __init__(self):
        self.fallos = 0

    def ok(self, etiqueta, detalle=""):
        print(f"[OK]    {etiqueta}" + (f" -- {detalle}" if detalle else ""))

    def fallo(self, etiqueta, detalle=""):
        self.fallos += 1
        print(f"[FALLO] {etiqueta}" + (f" -- {detalle}" if detalle else ""))

    def aviso(self, etiqueta, detalle=""):
        # No cuenta como fallo: informativo, no bloquea el uso del chat.
        print(f"[AVISO] {etiqueta}" + (f" -- {detalle}" if detalle else ""))


def main():
    parser = argparse.ArgumentParser(description="Diagnóstico del chat RAG de FARMACIA3")
    parser.add_argument("--config", default=CONFIG_POR_DEFECTO)
    args = parser.parse_args()

    print("FernandoGPT / rag de FARMACIA3 -- diagnóstico\n")
    r = Resultado()

    try:
        cfg = cargar_config(args.config)
    except Exception as e:
        r.fallo("Cargar config.yaml", str(e))
        print(f"\n{r.fallos} fallo(s). No se puede continuar sin config.yaml.")
        return 1

    rcfg = cfg.get("rag", {})
    host = cfg.get("ollama", {}).get("host", "http://localhost:11434")

    # --- Ollama ---
    modelos_instalados = []
    try:
        resp = requests.get(f"{host}/api/tags", timeout=5)
        resp.raise_for_status()
        modelos_instalados = [m["name"] for m in resp.json().get("models", [])]
        r.ok("Ollama responde", host)
    except Exception as e:
        r.fallo("Ollama no responde", f"{host} -- {e}. ¿'systemctl is-active ollama'?")

    def modelo_presente(nombre):
        # Ollama puede listar "modelo:tag" o variantes "-opt"; basta con que
        # el nombre pedido sea substring de alguno de los instalados.
        return any(nombre in m for m in modelos_instalados)

    modelo_emb = rcfg.get("modelo_embeddings", "bge-m3")
    if modelos_instalados:
        if modelo_presente(modelo_emb):
            r.ok(f"Modelo de embeddings '{modelo_emb}' descargado")
        else:
            r.fallo(f"Modelo de embeddings '{modelo_emb}' NO está en 'ollama list'")

        modelo_chat = rcfg.get("modelo_chat", "qwen3.5:9b")
        if modelo_presente(modelo_chat):
            r.ok(f"Modelo de chat por defecto '{modelo_chat}' descargado")
        else:
            r.fallo(f"Modelo de chat por defecto '{modelo_chat}' NO está en 'ollama list'")

    # --- GPU (informativo, no bloquea el chat: puede correr en CPU, más lento) ---
    if shutil.which("nvidia-smi"):
        r.ok("nvidia-smi disponible (hay GPU NVIDIA accesible)")
    else:
        r.aviso("nvidia-smi no encontrado", "el chat funcionará, pero probablemente sobre CPU (más lento)")

    # --- Carpeta FARMACIA3 y asignaturas ---
    raiz = Path(cfg.get("farmacia3", {}).get("raiz", ""))
    if raiz.is_dir():
        r.ok("Carpeta FARMACIA3 accesible", str(raiz))
    else:
        r.fallo("Carpeta FARMACIA3 NO accesible", str(raiz))

    for asignatura in ASIGNATURAS:
        carpeta = raiz / asignatura
        if carpeta.is_dir():
            r.ok(f"Asignatura '{asignatura}'")
        else:
            r.fallo(f"Asignatura '{asignatura}' -- carpeta no encontrada", str(carpeta))

    # --- Índice ---
    indice_path = rcfg.get("indice_path")
    if not indice_path:
        r.fallo("rag.indice_path no está definido en config.yaml")
    else:
        try:
            indice = Indice.cargar(indice_path)
            if indice.fragmentos:
                r.ok(f"Índice cargado: {len(indice.fragmentos)} fragmentos", indice_path)
                archivos = len({f.archivo for f in indice.fragmentos})
                r.ok(f"{archivos} archivos distintos indexados")
            else:
                r.fallo("Índice vacío", "ejecuta 'python -m rag.indexar' antes de usar el chat")
        except Exception as e:
            r.fallo("No se pudo cargar el índice", f"{indice_path} -- {e}")

        # Permisos de escritura: hace falta para poder guardar tras indexar.
        d = Path(indice_path)
        try:
            d.mkdir(parents=True, exist_ok=True)
            prueba = d / ".diagnose_write_test"
            prueba.write_text("ok")
            prueba.unlink()
            r.ok("Permisos de escritura en el directorio del índice")
        except Exception as e:
            r.fallo("Sin permisos de escritura en el directorio del índice", f"{indice_path} -- {e}")

    # --- Backend del chat (informativo: puede estar apagado a propósito) ---
    puerto = rcfg.get("puerto_web", 5001)
    try:
        resp = requests.get(f"http://127.0.0.1:{puerto}/", timeout=3)
        if resp.status_code == 200:
            r.ok(f"Backend del chat (rag.app) respondiendo en el puerto {puerto}")
        else:
            r.aviso(f"Backend del chat respondió con estado {resp.status_code}")
    except Exception:
        r.aviso(f"Backend del chat (rag.app) apagado en el puerto {puerto}", "normal si no lo has encendido -- ENCENDER_CHAT.cmd")

    print(f"\n{r.fallos} fallo(s) encontrados." if r.fallos else "\nTodo correcto.")
    return 1 if r.fallos else 0


if __name__ == "__main__":
    sys.exit(main())
