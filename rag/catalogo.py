"""Catálogo único de asignaturas y modelos del tutor (MEJ-02).

Centraliza listas que antes estaban duplicadas en rag/app.py, rag/indexar.py y
rag/diagnose.py, y permite detectar con coincidencia exacta qué modelos están
instalados realmente en Ollama.
"""
import requests

ASIGNATURAS_INFO: list[dict] = [
    {"folder": "01_Química Farmacéutica", "name": "Química Farmacéutica", "emoji": "🧪"},
    {"folder": "02_Bioquímica Clínica", "name": "Bioquímica Clínica", "emoji": "🩸"},
    {"folder": "03_Farmacología", "name": "Farmacología", "emoji": "💊"},
    {"folder": "04_Metodología de la Investigación", "name": "Metodología de la Investigación", "emoji": "📊"},
    {"folder": "05_Microbiología y Parasitología Clínica", "name": "Microbiología y Parasitología Clínica", "emoji": "🦠"},
    {"folder": "06_Tecnología Farmacéutica", "name": "Tecnología Farmacéutica", "emoji": "⚗️"},
]

MODELOS_LOCALES_INFO: list[dict] = [
    {"id": "qwen3.5:9b", "label": "qwen3.5:9b — rápido (recomendado)", "aviso": "",
     "proveedor": "ollama", "local": True},
    {"id": "gemma4:12b", "label": "gemma4:12b — rápido, algo más grande", "aviso": "",
     "proveedor": "ollama", "local": True},
    {"id": "gpt-oss:20b", "label": "gpt-oss:20b — MoE de OpenAI, razona antes de responder",
     "aviso": "Piensa internamente antes de contestar: normal que tarde algo más en preguntas complejas.",
     "proveedor": "ollama", "local": True},
    {"id": "qwen3.6:35b-a3b-opt", "label": "qwen3.6:35b-a3b-opt — más preciso, algo más lento",
     "aviso": "Se reparte entre GPU y RAM: algo más lento que qwen3.5:9b.",
     "proveedor": "ollama", "local": True},
]

MODELO_AZURE = "azure:gpt-4.1-mini"
MODELO_AZURE_INFO: dict = {
    "id": MODELO_AZURE,
    "label": "gpt-4.1-mini (Azure · nube opcional) — el más preciso",
    "aviso": "Envía los fragmentos de la consulta a Azure OpenAI (alrededor de 0,1 céntimos por pregunta).",
    "proveedor": "azure",
    "local": False,
}


def asignaturas_de(cfg: dict | None = None) -> list[dict]:
    """Devuelve el catálogo de asignaturas (configurable en farmacia3.asignaturas)."""
    personalizadas = (cfg or {}).get("farmacia3", {}).get("asignaturas")
    if not personalizadas:
        return [dict(a) for a in ASIGNATURAS_INFO]
    resultado = []
    for item in personalizadas:
        if isinstance(item, str) and item.strip():
            carpeta = item.strip()
            resultado.append({"folder": carpeta, "name": carpeta, "emoji": "📘"})
        elif isinstance(item, dict) and isinstance(item.get("folder"), str) and item["folder"].strip():
            carpeta = item["folder"].strip()
            resultado.append({
                "folder": carpeta,
                "name": str(item.get("name") or carpeta),
                "emoji": str(item.get("emoji") or "📘"),
            })
    return resultado or [dict(a) for a in ASIGNATURAS_INFO]


def carpetas_asignaturas(cfg: dict | None = None) -> list[str]:
    return [a["folder"] for a in asignaturas_de(cfg)]


def modelos_locales_de(cfg: dict | None = None) -> list[dict]:
    """Catálogo de modelos locales permitidos. Incluye rag.modelo_chat si el
    usuario configuró un modelo local personalizado en config.yaml."""
    rcfg = (cfg or {}).get("rag") or {}
    personalizados = rcfg.get("modelos_chat")
    if personalizadas := personalizados:
        base = []
        for item in personalizadas:
            if isinstance(item, str) and item.strip():
                mid = item.strip()
                base.append({"id": mid, "label": mid, "aviso": "", "proveedor": "ollama", "local": True})
            elif isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
                mid = item["id"].strip()
                base.append({
                    "id": mid,
                    "label": str(item.get("label") or mid),
                    "aviso": str(item.get("aviso") or ""),
                    "proveedor": "ollama",
                    "local": True,
                })
    else:
        base = [dict(m) for m in MODELOS_LOCALES_INFO]

    modelo_cfg = rcfg.get("modelo_chat")
    if isinstance(modelo_cfg, str) and modelo_cfg.strip() and modelo_cfg != MODELO_AZURE:
        if not any(m["id"] == modelo_cfg for m in base):
            base.insert(0, {
                "id": modelo_cfg,
                "label": f"{modelo_cfg} — configurado en config.yaml",
                "aviso": "",
                "proveedor": "ollama",
                "local": True,
            })
    return base


def _canon_ollama(nombre: str) -> str:
    """Ollama trata 'bge-m3' y 'bge-m3:latest' como el mismo tag por defecto."""
    n = nombre.strip()
    return n if ":" in n else f"{n}:latest"


def modelo_instalado(nombre: str, instalados: set[str] | list[str]) -> bool:
    """Coincidencia exacta de modelo en Ollama (teniendo en cuenta ':latest'),
    sin falsos positivos por subcadenas (p. ej. 'qwen3.5:9b' no coincide con 'qwen3.5:9b-otro')."""
    if not nombre:
        return False
    objetivo = _canon_ollama(nombre)
    return any(m == nombre or _canon_ollama(m) == objetivo for m in instalados)


def consultar_modelos_ollama(host: str, timeout: float = 2.0) -> set[str] | None:
    """Lista exacta de modelos descargados en Ollama, o None si Ollama no responde."""
    try:
        resp = requests.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        return {m["name"] for m in resp.json().get("models", []) if isinstance(m, dict) and m.get("name")}
    except Exception:
        return None
