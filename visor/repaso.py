"""Preguntas tipo examen y tarjetas de repaso de una clase, generadas con
gpt-4.1-mini en Azure OpenAI (credenciales en video-pipeline/.env).

Se guardan en repaso.json dentro de la carpeta de la clase, aparte de todo lo
que genera el pipeline (como extra.json y anotaciones.json): una regeneración
de la clase no las borra. La llamada a Azure: pipeline/azure_openai.py."""
import csv
import io
import json
import random
from datetime import datetime
from pathlib import Path

from pipeline.azure_openai import ENV_PATH, AzureError, chat, configurado, coste_usd, leer_env, url_base_v1  # noqa: F401
from pipeline.utils import escribir_json, hhmmss_a_seg

N_PREGUNTAS, N_TARJETAS = 10, 15
# ~100k tokens. Una clase de 1h30 ronda 80k caracteres; por encima se recorta
# el final para no disparar el gasto con un vídeo anómalo.
MAX_CARACTERES = 400_000
# Los errores de Azure y los propios del repaso se enseñan igual en la ficha
RepasoError = AzureError

PROMPT_SISTEMA = f"""Eres profesor de Farmacia y preparas a un alumno para el examen.
Recibes la transcripción de una clase con marcas de tiempo [mm:ss] o [h:mm:ss].
Devuelve SOLO un objeto JSON con esta forma:
{{"preguntas": [{{"pregunta": "...", "opciones": ["...", "...", "...", "..."], "correcta": 0,
  "explicacion": "...", "minuto": "mm:ss"}}],
 "tarjetas": [{{"frente": "...", "reverso": "..."}}]}}
Reglas:
- {N_PREGUNTAS} preguntas tipo test de 4 opciones con una sola correcta ("correcta" es su índice 0-3),
  de dificultad de examen universitario, sobre lo que el profesor explica o recalca.
  Distractores plausibles (el orden de las opciones se baraja después).
- "explicacion": 1-3 frases de por qué es la correcta (y por qué fallan las otras si ayuda).
- "minuto": la marca de tiempo de la transcripción donde se explica, copiada tal cual.
- {N_TARJETAS} tarjetas de memoria: concepto, mecanismo, fármaco o dato concreto en "frente";
  respuesta breve y exacta en "reverso".
- Ignora la logística (fechas, avisos, ruido) salvo lo que el profesor diga que entra en el examen.
- Usa solo lo que se dice en la clase; si la transcripción tiene errores evidentes de
  reconocimiento de voz en términos técnicos, escríbelos bien. Todo en español."""


def _texto_transcripcion(transcripcion: list[dict]) -> str:
    texto = "\n".join(f"[{s['ts']}] {s['text'].strip()}" for s in transcripcion if s["text"].strip())
    return texto[:MAX_CARACTERES]


def _segundos(minuto) -> float | None:
    try:
        return hhmmss_a_seg(str(minuto))
    except ValueError:
        return None


def barajar(pregunta: str, opciones: list[str], correcta: int) -> tuple[list[str], int]:
    """Baraja las opciones. gpt-4.1-mini pone la correcta en la A casi siempre
    (179 de 180 la primera vez, aunque el prompt pida variarla), y un examen
    así se aprueba marcando A. Semilla = texto de la pregunta: mismo orden
    cada vez que se lee, sin guardar estado."""
    orden = list(range(len(opciones)))
    random.Random(pregunta).shuffle(orden)
    return [opciones[i] for i in orden], orden.index(correcta)


def normalizar(datos: dict) -> dict:
    """Se queda con las preguntas y tarjetas bien formadas: el modelo a veces
    devuelve alguna con menos opciones o el índice fuera de rango."""
    preguntas = []
    for p in datos.get("preguntas") or []:
        if not isinstance(p, dict):
            continue
        opciones = [str(o).strip() for o in p.get("opciones") or [] if str(o).strip()]
        correcta = p.get("correcta")
        if not str(p.get("pregunta") or "").strip() or len(opciones) < 2 \
                or not isinstance(correcta, int) or not 0 <= correcta < len(opciones):
            continue
        minuto = str(p.get("minuto") or "").strip()
        opciones, correcta = barajar(str(p["pregunta"]).strip(), opciones, correcta)
        preguntas.append({"pregunta": str(p["pregunta"]).strip(), "opciones": opciones, "correcta": correcta,
                          "explicacion": str(p.get("explicacion") or "").strip(),
                          "minuto": minuto, "segundos": _segundos(minuto) if minuto else None})
    tarjetas = [{"frente": str(t["frente"]).strip(), "reverso": str(t["reverso"]).strip()}
                for t in datos.get("tarjetas") or []
                if isinstance(t, dict) and str(t.get("frente") or "").strip() and str(t.get("reverso") or "").strip()]
    return {"preguntas": preguntas, "tarjetas": tarjetas}


def generar(carpeta: Path, clase: dict) -> dict:
    """Llama a Azure con la transcripción de la clase y guarda repaso.json."""
    env = leer_env()
    if not configurado(env):
        raise RepasoError(f"Falta la clave de Azure en {ENV_PATH.name} (carpeta video-pipeline).")
    if not clase["transcripcion"]:
        raise RepasoError("Esta clase no tiene transcripción.")

    usuario = f"Clase: {clase['meta']['titulo']}\n\nTranscripción:\n{_texto_transcripcion(clase['transcripcion'])}"
    respuesta = chat([{"role": "system", "content": PROMPT_SISTEMA}, {"role": "user", "content": usuario}],
                     temperature=0.3, response_format={"type": "json_object"})
    try:
        datos = json.loads(respuesta["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise RepasoError("Azure devolvió una respuesta que no es JSON válido; prueba otra vez.") from e
    repaso = normalizar(datos if isinstance(datos, dict) else {})
    if not repaso["preguntas"] and not repaso["tarjetas"]:
        raise RepasoError("Azure no devolvió preguntas ni tarjetas válidas; prueba otra vez.")

    uso = respuesta.get("usage") or {}
    entrada, salida = int(uso.get("prompt_tokens") or 0), int(uso.get("completion_tokens") or 0)
    repaso.update({
        "generado": datetime.now().strftime("%Y-%m-%d %H:%M"), "modelo": env["AZURE_DEPLOYMENT"],
        "tokens_entrada": entrada, "tokens_salida": salida,
        "coste_usd": coste_usd(entrada, salida),
    })
    escribir_json(carpeta / "repaso.json", repaso)
    return repaso


def generar_pendientes(salida_dir: Path, espera_429_s: int = 60) -> None:
    """Genera el repaso de todas las clases con transcripción que aún no lo
    tienen, una tras otra (la cuota de la cuenta de estudiante es baja: ante un
    429 espera y reintenta una vez)."""
    import time

    from .datos import cargar_clase, listar_clases

    pendientes = [c["slug"] for c in listar_clases(salida_dir)
                  if not (Path(salida_dir) / c["slug"] / "repaso.json").exists()]
    print(f"{len(pendientes)} clases sin repaso.")
    total_usd = 0.0
    for i, slug in enumerate(pendientes, 1):
        clase = cargar_clase(salida_dir, slug)
        if not clase or not clase["transcripcion"]:
            print(f"[{i}/{len(pendientes)}] {slug}: sin transcripción, se salta.")
            continue
        for intento in (1, 2):
            try:
                repaso = generar(Path(salida_dir) / slug, clase)
                total_usd += repaso["coste_usd"]
                print(f"[{i}/{len(pendientes)}] {clase['meta']['titulo']}: {len(repaso['preguntas'])} preguntas, "
                      f"{len(repaso['tarjetas'])} tarjetas, {repaso['coste_usd'] * 100:.2f} céntimos")
                break
            except RepasoError as e:
                if "429" in str(e) and intento == 1:
                    time.sleep(espera_429_s)
                    continue
                print(f"[{i}/{len(pendientes)}] {slug}: ERROR {e}")
                break
    print(f"Hecho. Gasto aproximado: {total_usd * 100:.1f} céntimos de dólar.")


def anki_txt(repaso: dict) -> str:
    """Tarjetas en texto separado por tabuladores (Anki: Archivo > Importar)."""
    salida = io.StringIO()
    salida.write("#separator:tab\n#html:false\n")
    escritor = csv.writer(salida, delimiter="\t", lineterminator="\n")
    for t in repaso.get("tarjetas") or []:
        escritor.writerow([t["frente"], t["reverso"]])
    return salida.getvalue()


if __name__ == "__main__":
    # python -m visor.repaso (desde ~/video-pipeline): repaso de todas las clases que no lo tienen
    from pipeline.utils import cargar_config

    cfg = cargar_config(str(Path(__file__).resolve().parent.parent / "config.yaml"))
    generar_pendientes(Path(cfg["rutas"]["salida"]).resolve())
