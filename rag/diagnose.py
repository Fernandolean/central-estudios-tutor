"""Comprobación rápida de disponibilidad y diagnóstico del tutor RAG (MEJ-28).

Verifica: configuración válida, Ollama, modelos exactos instalados (sin falsos
positivos por subcadena), GPU, carpetas de apuntes, integridad y compatibilidad
del índice, generadores configurados y estado del backend web.

Uso:
    python -m rag.diagnose [--config ruta/config.yaml] [--json]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import requests

from pipeline import azure_openai
from pipeline.utils import ConfigError, cargar_config
from . import trabajos
from .catalogo import carpetas_asignaturas, consultar_modelos_ollama, modelo_instalado
from .store import Indice, IndiceError

CONFIG_POR_DEFECTO = str(Path(__file__).resolve().parent.parent / "config.yaml")
ASIGNATURAS = carpetas_asignaturas()


class Resultado:
    def __init__(self, silencioso: bool = False):
        self.fallos = 0
        self.avisos = 0
        self.silencioso = silencioso
        self.items: list[dict] = []

    def _registrar(self, nivel: str, etiqueta: str, detalle: str = ""):
        self.items.append({"nivel": nivel, "comprobacion": etiqueta, "detalle": detalle})
        if not self.silencioso:
            prefijo = {"ok": "[OK]   ", "fallo": "[FALLO]", "aviso": "[AVISO]"}[nivel]
            print(f"{prefijo} {etiqueta}" + (f" -- {detalle}" if detalle else ""))

    def ok(self, etiqueta: str, detalle: str = ""):
        self._registrar("ok", etiqueta, detalle)

    def fallo(self, etiqueta: str, detalle: str = ""):
        self.fallos += 1
        self._registrar("fallo", etiqueta, detalle)

    def aviso(self, etiqueta: str, detalle: str = ""):
        self.avisos += 1
        self._registrar("aviso", etiqueta, detalle)


def diagnosticar(ruta_config: str, silencioso: bool = False) -> dict:
    r = Resultado(silencioso=silencioso)
    try:
        cfg = cargar_config(ruta_config)
        r.ok("Configuración válida", ruta_config)
    except (ConfigError, Exception) as e:
        r.fallo("Cargar config.yaml", str(e))
        return {"ok": False, "fallos": r.fallos, "avisos": r.avisos, "comprobaciones": r.items}

    rcfg = cfg.get("rag", {})
    host = cfg.get("ollama", {}).get("host", "http://localhost:11434")

    # --- Ollama y coincidencia exacta de modelos ---
    instalados = consultar_modelos_ollama(host, timeout=5.0)
    if instalados is not None:
        r.ok("Ollama responde", f"{host} ({len(instalados)} modelos)")
        modelo_emb = rcfg.get("modelo_embeddings", "bge-m3")
        if modelo_instalado(modelo_emb, instalados):
            r.ok(f"Modelo de embeddings '{modelo_emb}' descargado")
        else:
            r.fallo(f"Modelo de embeddings '{modelo_emb}' NO está instalado", f"ejecuta 'ollama pull {modelo_emb}'")

        modelo_chat = rcfg.get("modelo_chat", "qwen3.5:9b")
        if modelo_instalado(modelo_chat, instalados):
            r.ok(f"Modelo de chat '{modelo_chat}' descargado")
        else:
            r.fallo(f"Modelo de chat '{modelo_chat}' NO está instalado", f"ejecuta 'ollama pull {modelo_chat}'")
    else:
        r.fallo("Ollama no responde", f"{host} -- comprueba si el servicio está activo")

    # --- Proveedor nube opcional ---
    if azure_openai.configurado():
        r.ok("Azure OpenAI (nube opcional) disponible", "el modelo local sigue siendo el predeterminado")
    else:
        r.aviso("Azure OpenAI no configurado", "modo 100 % local activo")

    # --- GPU ---
    if shutil.which("nvidia-smi"):
        r.ok("nvidia-smi disponible (GPU NVIDIA accesible)")
    else:
        r.aviso("nvidia-smi no encontrado", "el tutor puede funcionar en CPU, más lento")

    # --- Carpeta raíz y asignaturas ---
    raiz = Path(cfg.get("farmacia3", {}).get("raiz", ""))
    asignaturas = carpetas_asignaturas(cfg)
    if raiz.is_dir():
        r.ok("Carpeta raíz de apuntes accesible", str(raiz))
        presentes = [a for a in asignaturas if (raiz / a).is_dir()]
        ausentes = [a for a in asignaturas if not (raiz / a).is_dir()]
        if presentes:
            r.ok(f"Asignaturas encontradas ({len(presentes)}/{len(asignaturas)})", ", ".join(presentes))
        else:
            r.fallo("No se encontró ninguna carpeta de asignatura configurada", str(raiz))
        for a in ausentes:
            r.aviso(f"Asignatura opcional sin carpeta '{a}'", str(raiz / a))
    else:
        r.fallo("Carpeta raíz de apuntes NO accesible", str(raiz))

    # --- Índice: carga, compatibilidad y permisos ---
    indice_path = rcfg.get("indice_path")
    if not indice_path:
        r.fallo("rag.indice_path no está definido en config.yaml")
    else:
        try:
            indice = Indice.cargar(indice_path)
            if indice.fragmentos:
                archivos = len({f.archivo for f in indice.fragmentos})
                r.ok(f"Índice cargado: {len(indice.fragmentos)} fragmentos ({archivos} archivos)", indice_path)
                motivos = indice.verificar_compatibilidad(
                    rcfg.get("modelo_embeddings", "bge-m3"),
                    tam_chunk=rcfg.get("tam_chunk"),
                    solape_chunk=rcfg.get("solape_chunk"),
                )
                if motivos:
                    for m in motivos:
                        r.fallo("Compatibilidad del índice", m)
                else:
                    r.ok("Índice compatible con la configuración actual", f"esquema v{indice.meta.get('esquema')}")
            else:
                r.fallo("Índice vacío", "ejecuta 'python -m rag.indexar' antes de usar el chat")
        except IndiceError as e:
            r.fallo("Índice dañado o incompatible", f"{indice_path} -- {e}")
        except Exception as e:
            r.fallo("No se pudo cargar el índice", f"{indice_path} -- {e}")

        d = Path(indice_path)
        try:
            d.mkdir(parents=True, exist_ok=True)
            prueba = d / ".diagnose_write_test"
            prueba.write_text("ok", encoding="utf-8")
            prueba.unlink()
            r.ok("Permisos de escritura en el directorio del índice")
        except Exception as e:
            r.fallo("Sin permisos de escritura en el directorio del índice", f"{indice_path} -- {e}")

    # --- Generadores externos opcionales ---
    for tipo in ("infografia", "podcast"):
        if trabajos.configurado(cfg, tipo):
            r.ok(f"Generador '{tipo}' configurado")
        else:
            r.aviso(f"Generador '{tipo}' no configurado", "opcional; el tutor indicará que no está disponible")

    # --- Backend web ---
    puerto = rcfg.get("puerto_web", 5001)
    try:
        resp = requests.get(f"http://127.0.0.1:{puerto}/api/ready", timeout=3)
        if resp.status_code == 200:
            r.ok(f"Backend del chat listo en el puerto {puerto}")
        else:
            r.aviso(f"Backend del chat degradado en el puerto {puerto} (HTTP {resp.status_code})")
    except Exception:
        r.aviso(f"Backend del chat (rag.app) apagado en el puerto {puerto}", "normal si aún no lo has iniciado")

    return {"ok": r.fallos == 0, "fallos": r.fallos, "avisos": r.avisos, "comprobaciones": r.items}


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnóstico del tutor RAG local")
    parser.add_argument("--config", default=CONFIG_POR_DEFECTO)
    parser.add_argument("--json", action="store_true", dest="como_json", help="Salida estructurada en JSON")
    args = parser.parse_args()

    if not args.como_json:
        print("Central de Estudios · tutor RAG -- diagnóstico\n")
    informe = diagnosticar(args.config, silencioso=args.como_json)
    if args.como_json:
        print(json.dumps(informe, ensure_ascii=False, indent=2))
    else:
        print(f"\n{informe['fallos']} fallo(s), {informe['avisos']} aviso(s)." if informe["fallos"] else "\nTodo correcto.")
    return 0 if informe["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
