"""Pruebas de Hito 3 y 4 (MEJ-15, MEJ-21, MEJ-38):
- Recomendaciones explicables de repaso (`que_estudio_ahora` y `/api/recomendaciones`).
- Búsqueda vectorial, léxica (BM25), híbrida (RRF) y diversificación por documento.
- Copia de seguridad y restauración verificable con SHA-256 (sin secretos ni zip-slip).
"""
from datetime import date
import json
from pathlib import Path
import zipfile

import pytest

import rag.app as rag_app
from rag.agente import Tutor
from rag.demo_tfm import escribir_config, escribir_progreso_demo
from rag.recomendaciones import recomendar_estudio
from rag.recuperacion import buscar_indice, diversificar_por_documento, tokenizar_tecnico
from rag.respaldo import exportar_respaldo, restaurar_respaldo
from rag.store import Fragmento, Indice


# --- MEJ-21: Recomendaciones explicables ---

def test_recomendaciones_priorizan_fallos_examen_y_clases_sin_practicar(tmp_path, monkeypatch):
    salida = escribir_progreso_demo(tmp_path)
    plan = recomendar_estudio(
        salida,
        tiempo_min=30,
        hoy=date(2026, 12, 22),
        fechas_examen={"03_Farmacología": "2027-01-10"},
    )
    assert plan["actividades"][0]["tipo"] == "repasar_fallos"
    assert "Leitner" in plan["actividades"][0]["motivo"]
    assert "examen en 19 días" in plan["actividades"][0]["motivo"]
    assert any(a["tipo"] == "practicar_nuevas" for a in plan["actividades"])

    # Sin historial ni clases devuelve recomendación útil de arranque
    vacio = recomendar_estudio(tmp_path / "sin_nada", tiempo_min=15)
    assert vacio["actividades"][0]["tipo"] == "primer_test"

    # Expuesto como herramienta del agente y endpoint HTTP
    cfg = {
        "rutas": {"salida": str(salida)},
        "ollama": {"host": "http://127.0.0.1:11434"},
        "rag": {"modelo_chat": "qwen3.5:9b", "modelo_embeddings": "bge-m3", "top_k": 3},
    }
    idx = Indice()
    idx.anadir([Fragmento("x", "/a/f.pdf", "03_Farmacología", "f.pdf", 1)], [[1.0, 0.0]])
    texto = Tutor(idx, cfg).ejecutar("que_estudio_ahora", {"tiempo_min": 20})
    assert "Repasar" in texto and "min" in texto

    monkeypatch.setattr(rag_app.azure_openai, "configurado", lambda: False)
    client = rag_app.create_app(cfg, idx).test_client()
    r = client.get("/api/recomendaciones?tiempo_min=20")
    assert r.status_code == 200 and r.get_json()["actividades"][0]["tipo"] == "repasar_fallos"
    assert client.get("/api/recomendaciones?tiempo_min=abc").status_code == 400


# --- MEJ-15: Búsqueda híbrida BM25 + vectorial y diversificación ---

def test_busqueda_hibrida_rescata_terminos_tecnicos_y_diversifica():
    assert "tr-7" in tokenizar_tecnico("Antagonista del receptor TR-7 con pKa 6,3")
    assert "6.3" in tokenizar_tecnico("pKa 6,3")

    idx = Indice()
    # Dos fragmentos con embeddings densos idénticos, pero solo el segundo menciona CYP9Z1
    f1 = Fragmento("Generalidades sobre interacciones farmacológicas en hígado.", "/a/d1.pdf",
                   "03_Farmacología", "doc_general.pdf", 1)
    f2 = Fragmento("El extracto de ardisia inhibe la enzima CYP9Z1 y triplica velnoxán.", "/a/d2.pdf",
                   "03_Farmacología", "doc_interacciones.pdf", 2)
    f3 = Fragmento("Otra página general sobre interacciones en el hígado.", "/a/d1.pdf",
                   "03_Farmacología", "doc_general.pdf", 2)
    f4 = Fragmento("Tercera página de doc_general sin datos nuevos.", "/a/d1.pdf",
                   "03_Farmacología", "doc_general.pdf", 3)
    idx.anadir([f1, f2, f3, f4], [[1.0, 0.0], [0.99, 0.01], [0.995, 0.005], [0.994, 0.006]])

    # En modo híbrido, la coincidencia exacta BM25 de CYP9Z1 sube f2 al primer puesto
    res_hib = buscar_indice(idx, "¿Qué inhibe CYP9Z1?", [1.0, 0.0], top_k=3, modo="hibrida")
    assert res_hib[0][0].nombre_mostrar == "doc_interacciones.pdf"

    # En modo léxico puro funciona sin vector
    res_lex = buscar_indice(idx, "CYP9Z1 ardisia", None, top_k=2, modo="lexica")
    assert len(res_lex) == 1 and res_lex[0][0].nombre_mostrar == "doc_interacciones.pdf"

    # Diversificación limita a 1 fragmento por documento antes de repetir
    div = diversificar_por_documento([(f1, 0.9), (f3, 0.85), (f4, 0.8), (f2, 0.7)], top_k=2, max_por_doc=1)
    assert {f.nombre_mostrar for f, _ in div} == {"doc_general.pdf", "doc_interacciones.pdf"}


# --- MEJ-38: Copia y restauración verificable de progreso ---

def test_exportar_y_restaurar_respaldo_verifica_integridad_y_sin_secretos(tmp_path):
    escribir_config(tmp_path)
    salida = escribir_progreso_demo(tmp_path)
    cfg = {
        "rutas": {"salida": str(salida)},
        "rag": {"indice_path": str(tmp_path / "indice_demo"), "token_local": "clave_privada_local"},
    }
    zip_path = tmp_path / "backups" / "respaldo.zip"
    exp = exportar_respaldo(cfg, zip_path)
    assert zip_path.is_file() and exp["n_archivos"] >= 4

    # El respaldo NO contiene el token secreto
    with zipfile.ZipFile(zip_path, "r") as zf:
        cfg_txt = zf.read("config_sin_secretos.yaml").decode("utf-8")
        assert "clave_privada_local" not in cfg_txt and "[OMITIDO]" in cfg_txt

    # Restauración en carpeta nueva recupera progreso.json intacto
    nuevo_destino = tmp_path / "restaurado"
    res = restaurar_respaldo(zip_path, nuevo_destino)
    assert res["archivos_restaurados"] >= 3
    assert (nuevo_destino / "progreso.json").read_text(encoding="utf-8") == (salida / "progreso.json").read_text(encoding="utf-8")

    # Restaurar encima crea copia de seguridad previa
    res2 = restaurar_respaldo(zip_path, nuevo_destino)
    assert res2["copia_previa"] and Path(res2["copia_previa"]).is_file()

    # Un archivo manipulado dentro del ZIP falla la verificación SHA-256
    zip_roto = tmp_path / "roto.zip"
    with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(zip_roto, "w") as zout:
        for item in zin.infolist():
            datos = b'{"manipulado": true}' if item.filename == "progreso.json" else zin.read(item.filename)
            zout.writestr(item, datos)
    with pytest.raises(ValueError, match="SHA-256"):
        restaurar_respaldo(zip_roto, tmp_path / "no_debe_restaurar")

    # Zip-slip (ruta con ..) es rechazado
    zip_slip = tmp_path / "slip.zip"
    mal_bytes = b"x"
    import hashlib
    man = {"esquema_respaldo": 1, "archivos": {"../escape.txt": {"bytes": 1, "sha256": hashlib.sha256(mal_bytes).hexdigest()}}}
    with zipfile.ZipFile(zip_slip, "w") as zf:
        zf.writestr("manifiesto_respaldo.json", json.dumps(man))
        zf.writestr("../escape.txt", mal_bytes)
    with pytest.raises(ValueError, match="no segura"):
        restaurar_respaldo(zip_slip, tmp_path / "aislado")
