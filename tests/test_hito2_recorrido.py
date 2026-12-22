"""Pruebas de integración de Hito 2 (MEJ-04, 13, 16, 17, 19, 20, 23, 24).

Sin Ollama: comprueba el recorrido completo de demo aislada, tablas DOCX,
fuentes verificables con apertura segura de PDF, memoria conversacional y
filtros coherentes en modo tutor, calidad/reintento de tests, corrección en
backend conectada a Leitner (`mis_fallos`/`consultar_progreso`), cancelación y
detección de procesos caídos en `rag/trabajos.py`, y protocolo MCP real por
subproceso stdio.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import docx

import rag.app as rag_app
from pipeline.utils import cargar_config
from rag import trabajos
from rag.agente import Tutor, validar_test
from rag.demo_tfm import DOCUMENTOS, escribir_config, escribir_pdf, escribir_progreso_demo
from rag.extract import extraer_docx
from rag.herramientas import NOMBRES_HERRAMIENTAS
from rag.store import Fragmento, Indice, id_documento, id_fragmento


def _cfg_con_raiz(tmp_path: Path) -> dict:
    return {
        "rutas": {"salida": str(tmp_path / "salida")},
        "ollama": {"host": "http://127.0.0.1:11434", "temperatura": 0.2},
        "farmacia3": {"raiz": str(tmp_path / "apuntes")},
        "rag": {
            "indice_path": str(tmp_path / "indice"),
            "modelo_embeddings": "bge-m3",
            "modelo_chat": "qwen3.5:9b",
            "tam_chunk": 500,
            "solape_chunk": 50,
            "top_k": 3,
            "puerto_web": 5011,
            "ventana_contexto_chat": 6144,
        },
    }


# --- MEJ-04: Demo aislada con clases, repaso y progreso inicial ---

def test_demo_aislada_incluye_progreso_y_no_toca_rutas_reales(tmp_path):
    cfg_path = escribir_config(tmp_path)
    salida_demo = escribir_progreso_demo(tmp_path)
    cfg = cargar_config(str(cfg_path))
    assert Path(cfg["rutas"]["salida"]).resolve() == salida_demo.resolve()
    assert Path(cfg["farmacia3"]["raiz"]).resolve() == (tmp_path / "corpus_demo").resolve()

    idx = Indice()
    idx.anadir(
        [Fragmento("Velnoxán antagoniza TR-7.", "/a/f.pdf", "03_Farmacología", "f.pdf", 1)],
        [[1.0, 0.0]],
    )
    tutor = Tutor(idx, cfg)
    fallos = tutor.mis_fallos("Farmacologia")
    assert "aclaramiento de creatinina" in fallos and "1 tocan hoy" in fallos
    progreso = tutor.consultar_progreso()
    assert "03_Farmacología" in progreso and "Exámenes hechos: 1" in progreso


# --- MEJ-13: Extracción de tablas en DOCX ---

def test_extraer_docx_incluye_parrafos_y_tablas(tmp_path):
    ruta = tmp_path / "tabla_farma.docx"
    d = docx.Document()
    d.add_paragraph("Resumen de antagonistas TR.")
    tabla = d.add_table(rows=2, cols=2)
    tabla.cell(0, 0).text = "Fármaco"
    tabla.cell(0, 1).text = "Semivida"
    tabla.cell(1, 0).text = "Velnoxán"
    tabla.cell(1, 1).text = "9 horas"
    d.save(str(ruta))

    texto = extraer_docx(ruta)
    assert "Resumen de antagonistas TR." in texto
    assert "Velnoxán | 9 horas" in texto


# --- MEJ-16: Fuentes verificables y apertura segura de documento ---

def test_fuentes_verificables_y_apertura_restringida_a_biblioteca(tmp_path, monkeypatch):
    cfg = _cfg_con_raiz(tmp_path)
    pdf_dentro = tmp_path / "apuntes" / "03_Farmacología" / "guia.pdf"
    escribir_pdf(pdf_dentro, ["El velnoxán antagoniza el receptor TR-7."])
    pdf_fuera = tmp_path / "privado.pdf"
    escribir_pdf(pdf_fuera, ["Archivo fuera de la biblioteca."])

    f_ok = Fragmento("El velnoxán antagoniza el receptor TR-7.", str(pdf_dentro),
                     "03_Farmacología", "03_Farmacología/guia.pdf", 1)
    f_fuera = Fragmento("Secreto externo.", str(pdf_fuera), "03_Farmacología", "privado.pdf", 1)
    idx = Indice()
    idx.anadir([f_ok, f_fuera], [[1.0, 0.0], [0.0, 1.0]])

    monkeypatch.setattr(rag_app.azure_openai, "configurado", lambda: False)
    client = rag_app.create_app(cfg, idx).test_client()

    # Fragmento verificado por ID
    r_frag = client.get(f"/api/fuente/{id_fragmento(f_ok)}")
    assert r_frag.status_code == 200
    assert "TR-7" in r_frag.get_json()["texto"]
    assert client.get("/api/fuente/frag_inventado").status_code == 404

    # Documento dentro de la biblioteca se sirve correctamente
    r_doc = client.get(f"/api/documento/{id_documento(f_ok)}")
    assert r_doc.status_code == 200 and r_doc.data.startswith(b"%PDF")

    # Documento cuya ruta cae fuera de farmacia3.raiz se bloquea con 403
    r_block = client.get(f"/api/documento/{id_documento(f_fuera)}")
    assert r_block.status_code == 403 and r_block.get_json()["codigo"] == "origen_no_permitido"


# --- MEJ-17: Memoria conversacional y filtro explícito coherente en modo tutor ---

def test_memoria_conversacional_y_filtro_explicito_en_tutor(tmp_path, monkeypatch):
    cfg = _cfg_con_raiz(tmp_path)
    idx = Indice()
    idx.anadir(
        [
            Fragmento("El velnoxán antagoniza TR-7.", "/a/f.pdf", "03_Farmacología", "farma.pdf", 1),
            Fragmento("Bacillus ferrandensis crece en agar Montalbo.", "/a/m.pdf",
                      "05_Microbiología y Parasitología Clínica", "micro.pdf", 1),
        ],
        [[1.0, 0.0], [0.9, 0.1]],
    )
    recibidos = []
    respuestas = iter([
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "buscar_apuntes", "arguments": {"consulta": "velnoxán"}}}
        ]},
        {"role": "assistant", "content": "Solo consulté Microbiología."},
    ])

    def falso_modelo(mensajes, **extra):
        recibidos.append(mensajes)
        return next(respuestas)

    tutor = Tutor(
        idx, cfg, llamar=falso_modelo, embeber=lambda _: [1.0, 0.0],
        asignaturas_filtro={"05_Microbiología y Parasitología Clínica"},
    )
    res = tutor.responder(
        "Explícamelo más fácil",
        historial=[{"rol": "user", "texto": "¿Qué es Bacillus ferrandensis?"},
                   {"rol": "asistente", "texto": "Es un bacilo grampositivo."}],
    )
    # El historial llega entre system y la pregunta actual
    assert recibidos[0][1] == {"role": "user", "content": "¿Qué es Bacillus ferrandensis?"}
    assert recibidos[0][2] == {"role": "assistant", "content": "Es un bacilo grampositivo."}
    assert recibidos[0][3] == {"role": "user", "content": "Explícamelo más fácil"}
    # El filtro explícito de asignatura restringe las fuentes al conjunto elegido
    assert [f["asignatura"] for f in res["fuentes"]] == ["05_Microbiología y Parasitología Clínica"]

    # Validación de historial mal formado en /api/chat
    monkeypatch.setattr(rag_app.azure_openai, "configurado", lambda: False)
    client = rag_app.create_app(cfg, idx).test_client()
    assert client.post("/api/chat", json={"pregunta": "hola", "historial": "mal"}).status_code == 400


# --- MEJ-20 y MEJ-23: Calidad de test, reintento, corrección en backend y registro en mis_fallos ---

def test_validar_test_calidad_y_recorrido_corregir_a_mis_fallos(tmp_path, monkeypatch):
    # validar_test descarta opciones duplicadas, vacías y enunciados repetidos
    datos_sucios = {"preguntas": [
        {"pregunta": "¿Receptor?", "opciones": ["TR-7", "TR-7", "H1", "D2"], "correcta": 0, "fuente": "f.pdf"},
        {"pregunta": "¿Enzima?", "opciones": ["ESX-2", " ", "CYP", "MAO"], "correcta": 0, "fuente": "f.pdf"},
        {"pregunta": "¿Dosis de carga?", "opciones": ["40 mg", "10 mg", "20 mg", "80 mg"], "correcta": 0,
         "explicacion": "40 mg según la guía.", "fuente": "farma.pdf (pág. 1)"},
        {"pregunta": "¿Dosis de carga?", "opciones": ["40 mg", "10 mg", "20 mg", "80 mg"], "correcta": 0,
         "explicacion": "Repetida.", "fuente": "farma.pdf (pág. 1)"},
    ]}
    validas = validar_test(datos_sucios, 5, fuentes_validas={"farma.pdf (pág. 1)"})
    assert len(validas) == 1 and validas[0]["fuente_verificada"] is True

    # Recorrido completo: reintento en generar_test -> guardado backend -> /api/test/corregir -> mis_fallos
    cfg = _cfg_con_raiz(tmp_path)
    idx = Indice()
    idx.anadir(
        [Fragmento("El velnoxán tiene dosis de carga de 40 mg y antagoniza TR-7.", "/a/f.pdf",
                   "03_Farmacología", "farma.pdf", 1)],
        [[1.0, 0.0]],
    )
    respuestas_modelo = iter([
        {"role": "assistant", "content": "json roto primer intento"},
        {"role": "assistant", "content": json.dumps({"preguntas": [
            {"pregunta": "¿Dosis de carga del velnoxán?", "opciones": ["40 mg", "10 mg", "20 mg", "80 mg"],
             "correcta": 0, "explicacion": "40 mg.", "fuente": "farma.pdf (pág. 1)"},
            {"pregunta": "¿Receptor del velnoxán?", "opciones": ["TR-7", "TR-5", "H1", "D2"],
             "correcta": 0, "explicacion": "Antagonista TR-7.", "fuente": "farma.pdf (pág. 1)"},
        ]})},
    ])
    tutor = Tutor(idx, cfg, llamar=lambda m, **k: next(respuestas_modelo), embeber=lambda _: [1.0, 0.0])
    aviso = tutor.generar_test("velnoxán", n=2)
    assert "Test de 2 preguntas generado" in aviso and tutor.test_id

    # El alumno acierta la pregunta 0 y falla la pregunta 1
    p0_ok = tutor.test[0]["correcta"]
    p1_mal = (tutor.test[1]["correcta"] + 1) % 4

    monkeypatch.setattr(rag_app.azure_openai, "configurado", lambda: False)
    client = rag_app.create_app(cfg, idx).test_client()
    r = client.post("/api/test/corregir", json={"test_id": tutor.test_id, "respuestas": {"0": p0_ok, "1": p1_mal}})
    assert r.status_code == 200
    corr = r.get_json()
    assert corr["aciertos"] == 1 and corr["fallos"] == 1 and not corr["ya_registrado"]

    # Reenviar el mismo test_id es idempotente (no cuenta el examen dos veces)
    r_dup = client.post("/api/test/corregir", json={"test_id": tutor.test_id, "respuestas": {"0": p0_ok, "1": p1_mal}})
    assert r_dup.status_code == 200 and r_dup.get_json()["ya_registrado"] is True

    # El fallo aparece inmediatamente en mis_fallos() y consultar_progreso()
    fallos_txt = tutor.mis_fallos("Farmacologia")
    assert "¿Receptor del velnoxán?" in fallos_txt and "correcta: TR-7" in fallos_txt
    prog_txt = tutor.consultar_progreso("Farmacologia")
    assert "Exámenes hechos: 1" in prog_txt and "50%" in prog_txt


# --- MEJ-24: Ciclo de vida de trabajos (cancelación y proceso interrumpido) ---

def test_trabajos_cancelacion_y_deteccion_de_proceso_interrumpido(tmp_path):
    cfg = {
        "trabajos": {
            "dir": str(tmp_path / "trabajos"),
            "candado": str(tmp_path / "gpu.lock"),
            "infografia": {"comando": ["sleep", "30"]},
        }
    }
    reg = trabajos.lanzar(cfg, "infografia", "Farmacología · Tema 1", tema="Tema 1")
    time.sleep(0.2)
    cancelado = trabajos.cancelar(cfg, reg["id"])
    assert cancelado is not None and cancelado["estado_codigo"] == "cancelado"

    # Simular trabajo cuyo PID ya no existe y nunca escribió .rc (p. ej. tras reinicio)
    huerfano = {"id": "20261222-000000-000000-podcast", "tipo": "podcast", "descripcion": "Tema X",
                "inicio": "2026-12-22T10:00:00", "pid": 999999}
    (tmp_path / "trabajos" / f"{huerfano['id']}.json").write_text(json.dumps(huerfano), encoding="utf-8")
    estado = trabajos.obtener(cfg, huerfano["id"])
    assert estado is not None and estado["estado_codigo"] == "interrumpido"


# --- MEJ-19: Servidor MCP real por subproceso stdio sin contaminar stdout ---

def test_mcp_server_subproceso_stdio(tmp_path):
    cfg_path = escribir_config(tmp_path)
    idx = Indice()
    idx.configurar_meta("bge-m3", tam_chunk=500, solape_chunk=50)
    idx.anadir([Fragmento("Velnoxán", "/a/f.pdf", "03_Farmacología", "f.pdf", 1)], [[1.0, 0.0]])
    idx.guardar(tmp_path / "indice_demo")

    proc = subprocess.Popen(
        [sys.executable, "-m", "rag.mcp_server", "--config", str(cfg_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        init_req = {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                       "clientInfo": {"name": "pytest", "version": "1.0"}},
        }
        initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        list_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}

        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(init_req) + "\n")
        proc.stdin.flush()
        linea_init = proc.stdout.readline().strip()
        assert linea_init, f"Sin respuesta initialize (stderr={proc.stderr.read() if proc.stderr else ''})"
        resp_init = json.loads(linea_init)  # si hubo logs en stdout, falla aquí
        assert resp_init.get("id") == 1 and "result" in resp_init

        proc.stdin.write(json.dumps(initialized) + "\n")
        proc.stdin.write(json.dumps(list_req) + "\n")
        proc.stdin.flush()
        linea_tools = proc.stdout.readline().strip()
        resp_tools = json.loads(linea_tools)
        assert resp_tools.get("id") == 2
        nombres = {t["name"] for t in resp_tools["result"]["tools"]}
        assert nombres == set(NOMBRES_HERRAMIENTAS)
        proc.stdin.close()
    finally:
        proc.terminate()
        proc.wait(timeout=5)
