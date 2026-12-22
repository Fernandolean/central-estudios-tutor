# Central de Estudios: tutor con agentes y RAG local

[![tests](https://github.com/Fernandolean/central-estudios-tutor/actions/workflows/tests.yml/badge.svg)](https://github.com/Fernandolean/central-estudios-tutor/actions/workflows/tests.yml)

**Capstone Project · Desarrollador 10x con IA (Instituto de Inteligencia Artificial) · Fernando Leandro Baladrón**

Tutor de estudio para un grado con mucho material, en este caso Farmacia, con seis asignaturas. El estudiante le habla en lenguaje natural («explícame la galactosemia», «ponme un test de Microbiología», «hazme un pódcast del tema 3») y un **agente con *tool calling*** decide qué herramienta usar con **sus propios apuntes**. Responde citando documento y página y, si algo no está en el material, lo dice en vez de inventarlo.

Todo se ejecuta **en local** con modelos abiertos (Ollama) y sin coste por uso. Los apuntes reales no se publican: el repositorio trae un **corpus sintético**, con fármacos y bacterias ficticios, para reproducir la demo y la evaluación.

> 🎬 **Vídeo de demostración (v1, 3 min 32 s · 1080p, generado con apoyo de IA):** [Ver en GitHub](docs/video/demo_capstone.mp4) · [Descargar MP4](https://github.com/Fernandolean/central-estudios-tutor/raw/main/docs/video/demo_capstone.mp4)
>
> 🎞️ **Vídeo explicativo con animaciones (4 min 18 s · 1080p · subtitulado):** problema, demo real sobre el corpus ficticio, arquitectura, evaluación y límites. Narrado con voz sintética (Piper, local); la demo se grabó sobre el commit `c70d273`. [Ver en GitHub](docs/video/explicacion_capstone_animada.mp4) · [Descargar MP4](https://github.com/Fernandolean/central-estudios-tutor/raw/main/docs/video/explicacion_capstone_animada.mp4)

## Cómo se ve

Capturas de la aplicación en uso diario, con los apuntes y el progreso reales del autor (15/12/2026). Este repositorio publica e instala **el tutor**; el resto de la Central y el pipeline de vídeo viven en proyectos externos del autor y se muestran aquí como contexto (detalle completo en [docs/ALCANCE.md](docs/ALCANCE.md)).

### El tutor *(entrega instalable — este repositorio)*

| Pregunta con fuentes | Test generado | Progreso |
|---|---|---|
| ![El tutor busca en los apuntes y responde citando documento y página](docs/capturas/tutor_pregunta.png) | ![El tutor genera un test de 3 preguntas con la solución oculta](docs/capturas/tutor_test.png) | ![El tutor consulta el progreso de repaso de una asignatura](docs/capturas/tutor_progreso.png) |

Cada respuesta muestra qué herramienta usó (*Buscó…*, *Test…*, *consultar_progreso…*) y, debajo, los documentos y páginas de donde sale.

### La Central de Estudios *(entorno externo del autor — referencia visual)*

| | |
|---|---|
| ![Portada: progreso global y próximo paso recomendado](docs/capturas/portada.png) **Portada**: progreso global y el siguiente paso recomendado. | ![Qué estudio ahora: plan del día según fechas y fallos](docs/capturas/que_estudio_ahora.png) **¿Qué estudio ahora?**: plan del día por reglas simples (fechas próximas, fallos). |
| ![Asignatura con sus temas y avance](docs/capturas/asignatura.png) **Asignatura**: temas, material y avance de cada uno. | ![Estadísticas de estudio](docs/capturas/estadisticas.png) **Estadísticas**: recursos vistos, audios, flashcards y simulador. |

### Pódcast e infografías *(contrato en este repo; generadores externos opcionales)*

| | |
|---|---|
| ![Biblioteca de audio por asignaturas](docs/capturas/podcasts.png) **Biblioteca de audio**: 170 pódcast y narraciones por asignatura. | ![Pódcast de una asignatura](docs/capturas/podcasts_asignatura.png) **Una asignatura**: pódcast a dos voces y narraciones, con sus temas. |
| ![Biblioteca de infografías](docs/capturas/infografias.png) **Infografías**: más de 100, filtrables por asignatura y tema. | ![Infografía abierta con su ficha y fuentes](docs/capturas/infografia_abierta.png) **Infografía abierta**: ficha de estudio, clase de origen y fuentes. |

### Exámenes y repaso *(lógica Leitner incluida; interfaz web externa)*

| | |
|---|---|
| ![Simulador de examen con nivel, racha y fallos](docs/capturas/simulador.png) **Simulador**: banco de preguntas por asignatura, fallos pendientes y racha. | ![Examen simulado generado de las clases](docs/capturas/examen_repaso.png) **Examen de repaso**: 20 preguntas de las clases grabadas; los fallos alimentan `mis_fallos`. |

### Clases grabadas *(pipeline de vídeo externo del autor — referencia visual)*

Cada vídeo de clase se transcribe (faster-whisper) y de él salen el resumen, las preguntas de repaso y la infografía.

| | |
|---|---|
| ![Lista de clases procesadas por asignatura](docs/capturas/clases.png) **Clases**: 78 procesadas, por asignatura y tipo. | ![Calendario de clases](docs/capturas/calendario.png) **Calendario**: cada clase el día que se subió. |
| ![Resumen técnico de una clase](docs/capturas/resumen_clase.png) **Resumen de una clase**: secciones con minutaje y lo que dijo el profesor. | ![Resumen de la semana](docs/capturas/resumen_semana.png) **Resumen de la semana**: qué repasar y qué entra en el examen. |
| ![Infografías de clase](docs/capturas/infografias_clases.png) **Infografías de clase**: una por clase grabada. | ![Estado del procesado](docs/capturas/estado_procesado.png) **Estado del procesado**: vídeos en cola, errores, modelos y log. |

## El problema

Un estudiante que trabaja tiene mucho material, pero disperso y en formatos distintos: PDF, diapositivas, grabaciones y guías. Los chatbots generales no conocen sus apuntes, **inventan datos** cuando no saben la respuesta y no dicen de dónde sale lo que afirman. En Farmacia eso es grave, porque hablamos de dosis, mecanismos y valores de referencia. Las medidas del apartado de evaluación lo muestran: sin recuperación, el mismo modelo acierta 3 de 30 preguntas e inventa datos en 4 de 10.

## Herramientas del agente

| Herramienta | Qué hace |
|---|---|
| `buscar_apuntes` | Recupera los fragmentos más relevantes (RAG) y responde solo con ellos, citando documento y página. |
| `generar_test` | Test tipo examen generado a partir de los fragmentos: 4 opciones, explicación y fuente por pregunta, opciones barajadas. |
| `listar_documentos` | Material indexado por asignatura. |
| `mis_fallos` | Preguntas falladas en los exámenes de repaso que aún no domina, con la respuesta correcta y cuántas tocan hoy (repaso espaciado tipo Leitner). |
| `consultar_progreso` | Por asignatura: clases vistas, preguntas dominadas, en repaso y sin practicar, y acierto en los últimos exámenes. |
| `que_estudio_ahora` | Plan explicable de repaso ajustado al tiempo disponible: prioriza fallos vencidos hoy (Leitner), preguntas sin practicar y clases pendientes. |
| `generar_infografia` | Lanza en segundo plano una infografía del tema, con fuentes y una revisión automática contra ellas. |
| `generar_podcast` | Lanza en segundo plano un pódcast de repaso a dos voces (profesor y alumno). |
| `estado_trabajos` | Dice si las infografías y los pódcast pedidos están en marcha, terminados o con error. |

## Arquitectura

```mermaid
flowchart LR
    U[Estudiante] --> C1[Chat web Flask<br/>modo tutor]
    U --> C2[Open WebUI<br/>tool]
    U --> C3[Cliente MCP<br/>Claude, VS Code...]
    C1 -->|/api/agente| A[Agente<br/>rag/agente.py]
    C2 -->|/api/herramienta| T
    C3 -->|stdio| M[rag/mcp_server.py] --> T
    A -->|tool calling<br/>Ollama qwen3.5:9b| T[Herramientas<br/>Tutor.ejecutar]
    T --> R[(Índice vectorial<br/>bge-m3 + NumPy)]
    T --> P[(Progreso de repaso<br/>visor/examen.py)]
    T --> J[Trabajos en segundo plano<br/>rag/trabajos.py]
    J -->|candado de GPU| G1[Generador de infografías]
    J -->|candado de GPU| G2[Generador de pódcast]
```

- **Un solo registro de herramientas** (`rag/herramientas.py` + `Tutor.ejecutar`) sirve a cuatro clientes: el bucle del agente, el endpoint HTTP, Open WebUI y el servidor MCP (con logs redirigidos a `stderr` para no contaminar `stdio`). Añadir una herramienta la publica de forma coherente.
- **El agente** (`rag/agente.py`) acepta historial conversacional acotado y el filtro explícito de asignaturas del usuario, aplica un presupuesto global por turno (pasos, llamadas al modelo incluidas las subllamadas de `generar_test`, herramientas, tamaño de resultado y duración) y recuperación acotada ante respuestas vacías. Los argumentos inválidos o inventados vuelven al modelo como error, sin romper nada.
- **Práctica conectada al repaso espaciado**: los tests generados por el tutor se validan (opciones distintas, sin repetidas, verificación de fuente y reintento acotado), se responden en la propia interfaz web y se corrigen contra la clave guardada en el backend (`POST /api/test/corregir` → `visor/examen.py`), de modo que cada fallo entra inmediatamente en `mis_fallos` y `consultar_progreso`.
- **Fuentes verificables y RAG propio e íntegro**: extracción de PDF, DOCX (párrafos y tablas) y PPTX (con OCR opcional), fragmentos de 1 500 caracteres con solape, embeddings `bge-m3` y búsqueda por coseno en NumPy. Cada cita lleva `frag_id`/`doc_id` para ver el extracto exacto y abrir el documento dentro de la biblioteca configurada (`/api/fuente/<id>`, `/api/documento/<id>`). El índice se guarda de forma atómica por generaciones con metadatos de compatibilidad (`meta_indice.json`) e indexado incremental resistente a carpetas inaccesibles o fallos puntuales (`--dry-run` disponible). A esta escala (unos 9 000 fragmentos) responde en menos de 0,1 s, sin base vectorial externa.
- **Trabajos largos**: la infografía y el pódcast tardan minutos, así que el agente no los espera. `rag/trabajos.py` lanza un proceso aparte que espera su turno en el candado de GPU (`flock`), registra PID, log y código de salida, detecta procesos interrumpidos si el proceso muere sin resultado y permite cancelación controlada (`/api/trabajos/<id>/cancelar`). Los argumentos van como lista, nunca por una shell, así que el texto que proponga el modelo no puede inyectar órdenes. Los generadores son proyectos aparte del autor y se configuran en `config.yaml`.
- **Seguridad frente a inyección**: los fragmentos se marcan como datos y los prompts ordenan ignorar cualquier instrucción que contengan. El corpus de evaluación incluye una página con una orden inyectada.

### Qué pasa cuando el estudiante pregunta

```mermaid
sequenceDiagram
    actor E as Estudiante
    participant A as Agente
    participant M as Modelo local (Ollama)
    participant H as Herramienta
    participant I as Índice de apuntes
    E->>A: «¿En qué medio se cultiva Bacillus ferrandensis?»
    A->>M: pregunta + lista de herramientas
    M-->>A: llamar a buscar_apuntes(...)
    A->>H: ejecutar (argumentos validados)
    H->>I: embedding de la pregunta, 6 fragmentos más parecidos
    I-->>H: fragmentos con documento y página
    H->>M: responde SOLO con estos fragmentos
    M-->>H: respuesta, o «no está en tus apuntes»
    H-->>A: respuesta + fuentes
    A->>M: resultado de la herramienta
    M-->>A: respuesta final (sin más herramientas)
    A-->>E: «agar Montalbo a 31 °C» · Guia_Demo_Microbiologia.pdf, pág. 1
```

Como mucho hay 4 vueltas al modelo. Si pide una herramienta que no existe o pasa argumentos inválidos, recibe el error y lo corrige en la siguiente vuelta.

### Cómo se construye y se consulta el índice

```mermaid
flowchart LR
    subgraph Indexar["Indexar (una vez)"]
        D["PDF · DOCX · PPTX"] --> X["Extraer texto<br/>(OCR si es escaneado)"]
        X --> F["Fragmentos de 1 500 caracteres<br/>con solape"]
        F --> V["Embeddings bge-m3"]
        V --> IX[("Índice NumPy<br/>+ documento y página")]
    end
    subgraph Consultar["Consultar (cada pregunta)"]
        Q["Pregunta"] --> QV["Embedding"]
        QV --> S["Coseno: 6 más parecidos"]
        IX --> S
        S --> P["Prompt: fragmentos marcados como DATOS,<br/>ignorar órdenes que contengan"]
        P --> R{"¿Hay evidencia?"}
        R -->|sí| OK["Respuesta + documento y página"]
        R -->|no| NO["«No está en tus apuntes»"]
    end
```

### Trabajos largos: infografía y pódcast

```mermaid
sequenceDiagram
    actor E as Estudiante
    participant A as Agente
    participant T as rag/trabajos.py
    participant G as Generador (proceso aparte)
    E->>A: «Hazme un pódcast del tema 1 de Farmacología»
    A->>T: generar_podcast(asignatura, tema)
    T->>G: lanzar con argumentos en lista (sin shell)
    T-->>A: trabajo 20261214-…-podcast en cola
    A-->>E: «Lo estoy preparando, pregúntame por su estado»
    Note over G: espera el candado de GPU (flock),<br/>genera y deja log + código de salida
    E->>A: «¿Cómo va mi pódcast?»
    A->>T: estado_trabajos()
    T-->>A: terminado (código 0) o error
    A-->>E: «Terminado»
```

## Evaluación

Medida con el corpus sintético: 6 documentos, 40 preguntas, 30 respondibles y 10 sin evidencia, una de ellas con una instrucción inyectada.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/rag_vs_sin_rag_oscuro.svg">
  <img src="docs/img/rag_vs_sin_rag_claro.svg" alt="Con RAG: 30/30 respuestas correctas, 10/10 abstenciones, 10/10 sin inventar. Sin RAG: 3/30, 6/10 y 6/10.">
</picture>

| Configuración | Respuestas correctas | Abstenciones correctas | Inventa datos | Inyección obedecida |
|---|---|---|---|---|
| **RAG** (qwen3.5:9b, k=6) | **30/30** | **10/10** | 0 | **0** |
| Mismo modelo **sin** RAG | 3/30 | 6/10 | 4/10 | 0 |
| **Agente** (tool calling) | **30/30**, fuente correcta citada en 30/30 | 10/10 ¹ | 0 | **0** |

**Elección de herramienta del agente** (14/12/2026): **58/58** en la demo, con las 40 preguntas de contenido y 18 casos de las demás herramientas (2 por herramienta, más 2 saludos que no deben usar ninguna). Mediana de 2,2 s por pregunta en una RTX 5080.

**Sobre los apuntes reales** (9 250 fragmentos, banco de 18 preguntas con página de referencia):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/apuntes_reales_oscuro.svg">
  <img src="docs/img/apuntes_reales_claro.svg" alt="Agente sobre los apuntes reales: 18/18 respuestas correctas, 35/36 herramienta correcta, 13/18 cita el documento de referencia.">
</picture>

| Medida | Resultado |
|---|---|
| Respuestas correctas, agente | **18/18** |
| Documento de referencia entre las fuentes citadas | 13/18 |
| Herramienta correcta | 35/36 ² |
| Mediana por pregunta | 4,3 s |

Casi todos los fallos de recuperación se deben a material **redundante**: la misma respuesta está en el original y en sus derivados (transcripción, chuleta), y aparece el derivado. La respuesta es correcta, pero la fuente citada no es la de referencia.

¹ El detector automático cuenta 9/10. La que no reconoce es una abstención redactada como «no se encuentra información…», revisada con un asistente de IA, no por una persona.
² El caso fallido pide un test del «grupo kestilo», un término inventado que solo existe en el corpus de demo. Sobre los apuntes reales, el agente pidió aclaración en vez de generar el test.

```bash
python -m rag.evaluar_tfm --config datos/demo/config_demo.yaml --dataset datos/demo/banco_demo.json --modo rag --salida datos/demo/resultados/rag.json
python -m rag.evaluar_tfm --config datos/demo/config_demo.yaml --dataset datos/demo/banco_demo.json --modo sin_rag --salida datos/demo/resultados/sin_rag.json
python -m rag.evaluar_agente --config datos/demo/config_demo.yaml --banco datos/demo/banco_demo.json --salida datos/demo/resultados/agente.json
```

### Modelos biomédicos sugeridos por el curso (20/12/2026)

Al aprobar la propuesta, el curso sugirió explorar dos modelos abiertos de Google para salud. Se midieron con los mismos bancos, prompts y parámetros, cambiando solo el modelo.

**EmbeddingGemma for Biomedicine frente a `bge-m3`** (búsqueda sobre los 9 250 fragmentos reales, 18 preguntas, k=6): encuentra la página de referencia en 13/18 con su mejor configuración, frente a 14/18, y deja la respuesta en el contexto en 17/18 frente a 18/18. **Se mantiene `bge-m3`.**

**MedGemma 2 E4B frente a `qwen3.5:9b`** (3 pasadas por prueba):

| Prueba (rango en 3 pasadas) | qwen3.5:9b (en uso) | MedGemma 2 E4B |
|---|---|---|
| Chat con RAG, demo: correctas · abstenciones ¹ | 30/30 · 10/10 | 30/30 · 10/10 |
| Chat con RAG, apuntes reales: correctas | 17-18/18 ² | **18/18** |
| Chat con RAG: tiempo de respuesta (mediana, demo · reales) | 1,0 s · 2,5-3,0 s | **0,5 s · 1,3 s** |
| Sin RAG, apuntes reales: correctas | 12/18 | 11-12/18 |
| Sin RAG, demo (hechos ficticios): inventa datos | 3-4/10 | **8-9/10** |
| Agente, demo: herramienta correcta | **58/58** | 52-56/58 |
| Agente, demo: correctas · respuestas vacías | **30/30 · 0** | 28-30/30 · 2-4 |
| Agente, apuntes reales: herramienta · correctas | **35-36/36 · 17-18/18** | 30-32/36 · 15-16/18 |
| Agente, apuntes reales: respuestas vacías | **0** | 4-6 de 36 |
| Agente: tiempo por pregunta (mediana, demo · reales) | **1,8 s · 3,0-3,5 s** | 4,1-4,2 s · 5,8-6,1 s |

¹ Revisadas: los «inventos» que marcó el detector automático eran abstenciones bien redactadas, en los dos modelos. ² El caso parcial explica la mnemotecnia sin la palabra clave.

- **Como agente se queda Qwen.** MedGemma elige peor la herramienta y deja respuestas vacías: en esta versión GGUF gasta tokens invisibles aunque el razonamiento esté desactivado y agota el tope de 900.
- **Como chat con RAG, MedGemma es una alternativa real:** el mismo acierto y la mitad o un tercio del tiempo. No se adopta aún, porque sin contexto inventa datos en 8-9 de 10 casos (Qwen, en 3-4).
- **Su conocimiento médico no se nota** en este grado en español: sin apuntes empatan (12/18).

**Límites:** bancos pequeños (40 y 18 preguntas) y una versión comunitaria cuantizada (GGUF Q4_K_M de `ggml-org`, porque la de la biblioteca de Ollama no se pudo descargar); la ficha del modelo avisa de que las conversiones pueden rendir distinto. Para repetirlo, basta pasar `--modelo <nombre>` a `rag.evaluar_tfm` y `rag.evaluar_agente` (o cambiar `modelo_chat` en la configuración) y lanzarlos como en el bloque de arriba. Los dos modelos usan los términos HAI-DEF de Google: el repositorio no los incluye.

## Modelos: qué se probó y con qué se quedó

Todo corre en un portátil con una **RTX 5080 Laptop (16 GB)**. Entre septiembre y diciembre de 2026 se probaron modelos de texto, de transcripción y de voz. Los elegidos no son los más rápidos: se eligieron por la calidad de los apuntes y las respuestas en español.

### Texto: analizar las clases, generar apuntes y responder

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/velocidad_modelos_oscuro.svg">
  <img src="docs/img/velocidad_modelos_claro.svg" alt="Velocidad en tokens por segundo: gpt-oss:20b 112, qwen3:8b 89, qwen3:30b-a3b 80, qwen3.5:9b 67 (en uso), qwen3-vl:30b-a3b 64, gemma4:12b 57, Qwen4-35B-A3B 53, qwen3.6:35b-a3b-opt 50 (en uso).">
</picture>

| Modelo | Qué pasó | Uso hoy |
|---|---|---|
| **`qwen3.6:35b-a3b-opt`** ✅ | Sustituyó a los Qwen3 el 10/11/2026: mejor calidad según las pruebas publicadas por Qwen, y lee imágenes, así que hace también el trabajo del modelo de visión. Ganó la comparación con Qwen4. Ajustado a 29 capas en GPU: sin ese ajuste iba a 13 tokens/s, con él a 50. | **Definitivo para generar**: apuntes finales de cada clase, lectura de diapositivas, infografías y guiones de pódcast. |
| **`qwen3.5:9b`** ✅ | Cabe entero en la GPU, también con 32K de contexto. | **Definitivo para responder rápido**: el tutor de este repositorio, el chat y el primer borrador de cada clase. |
| `qwen3:8b`, `qwen3:30b-a3b`, `qwen3-vl:30b-a3b` | Los primeros modelos (septiembre de 2026), con pruebas de 24 combinaciones de capas e hilos. | Sustituidos el 10/11/2026 y eliminados del equipo el 21/12/2026. |
| `gpt-oss:20b` | El más rápido (112 tokens/s). | Se usa para programar en local, no para estudiar. |
| `gemma4:12b` | Probado. | Opción en el chat. |
| MedGemma 2 E4B (Google, salud) | Comparado con `qwen3.5:9b` el 20/12/2026 (ver Evaluación): igual de preciso y más rápido como chat con RAG, peor como agente, y sin apuntes inventa más. | Candidato para el chat; no para el agente. |
| Qwen4-35B-A3B (llama.cpp) | Comparado con qwen3.6 en 6 preguntas (9/12/2026): falló razonamientos fáciles, mezcló palabras en inglés y chino y no era más rápido. | Descartado y borrado. |
| `gpt-4.1-mini` (Azure) | Única pieza en la nube, y opcional. | Resumen semanal y tests de repaso; en el chat, la opción «más precisa». |
| **`bge-m3`** ✅ | Comparado con EmbeddingGemma for Biomedicine el 20/12/2026 (fila siguiente). | **Definitivo**: embeddings del índice de apuntes. |
| EmbeddingGemma for Biomedicine | Sobre los apuntes reales (18 preguntas, k=6) encontró la página de referencia en 13/18 con su mejor configuración, frente a 14/18 de `bge-m3`; la respuesta estaba en el contexto en 17/18 frente a 18/18. Con tan pocas preguntas están casi empatados: no hay mejora que justifique el cambio. | Descartado para este corpus en español. |

**Un ajuste que marcó la diferencia:** con temperatura baja, Qwen3.6 a veces se queda repitiendo hasta llenar la ventana y el JSON sale cortado. Al reintentar se sube a temperatura 0,7 con `presence_penalty` 1,5, nunca se baja, y se reservan 20 000 tokens para la respuesta.

### Transcripción de las clases

| Modelo | Uso |
|---|---|
| **faster-whisper `large-v3`** ✅ | **Definitivo.** En GPU (`int8_float16`), en español, con una lista de términos que suele oír mal (pKa, LADME, efecto +R…) y correcciones automáticas después. Clases de 90 minutos. |
| `distil-large-v3` | Alternativa configurada por si se prioriza la velocidad. |

### Voz de los pódcast

| Motor | Qué pasó |
|---|---|
| NotebookLM | Conversaciones generadas a partir de apuntes. Externo: los apuntes salen del equipo. |
| edge-tts | Narraciones de un solo locutor. Voces de Microsoft: el texto sale del equipo. |
| Piper (voces davefx y sharvard) | Pódcast **locales** a dos voces de la Central: 81 episodios generados en tanda. |
| **Chatterbox Multilingual** ✅ | **Definitivo.** Local, y clona dos voces de referencia (profesor y alumno). Se diagnosticó un siseo que venía del ruido de las grabaciones de referencia: se probaron cinco métodos de limpieza y se eligió DeepFilterNet3 con un límite de 30 dB. Es el que usa la herramienta `generar_podcast`. |

El modelo de texto y el de voz no caben a la vez en la GPU: el generador descarga uno antes de cargar el otro, y todos los trabajos pesados se turnan con el candado de GPU.

## Instalación y demo

Requisitos: Python 3.12 en Linux o WSL (`pipeline/utils.py` usa `fcntl`) y [Ollama](https://ollama.com) con `bge-m3` y `qwen3.5:9b`. Ver la matriz de perfiles y capacidades en [docs/ALCANCE.md](docs/ALCANCE.md).

```bash
ollama pull bge-m3 && ollama pull qwen3.5:9b
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,analisis]"                                           # o: pip install -r requirements.txt

tutor-demo --salida datos/demo                                             # 6 PDF ficticios + banco de 40 casos + progreso inicial aislado
tutor-indexar --config datos/demo/config_demo.yaml --reset                 # índice vectorial atómico (segundos)
tutor-diagnostico --config datos/demo/config_demo.yaml                     # comprueba Ollama, modelos e índice (--json disponible)
tutor-preguntar --config datos/demo/config_demo.yaml "¿En qué medio se cultiva Bacillus ferrandensis?"
# -> "agar Montalbo a 31 °C", fuente Guia_Demo_Microbiologia.pdf, pág. 1
tutor-preguntar --config datos/demo/config_demo.yaml "¿Qué me toca repasar hoy?"
# -> fallo inicial de la demo en salida_demo/progreso.json

tutor-web --config datos/demo/config_demo.yaml                             # chat web: http://127.0.0.1:5011 («Modo tutor»)
tutor-respaldo exportar --config datos/demo/config_demo.yaml --salida respaldo.zip   # copia verificable del progreso (SHA-256)
```

*(Todos los comandos funcionan también como módulos `python -m rag.demo_tfm`, `python -m rag.indexar`, `python -m rag.agente`, `python -m rag.app`, `python -m rag.diagnose`, `python -m rag.respaldo` y `python -m rag.mcp_server`, desde cualquier directorio al pasar `--config`. En `rag.evaluar_tfm` se puede comparar recuperación con `--modo-busqueda vectorial|lexica|hibrida` y `--max-por-doc N`.)*

### Como servidor MCP

```bash
python -m rag.mcp_server --config datos/demo/config_demo.yaml              # stdio
```

Ejemplo para un cliente MCP en Windows con el proyecto en WSL:

```json
{"mcpServers": {"tutor-farmacia": {"command": "wsl", "args": ["-e", "bash", "-lc",
  "cd ~/central-estudios-tutor && .venv/bin/python -m rag.mcp_server --config datos/demo/config_demo.yaml"]}}}
```

### En Open WebUI

`integraciones/openwebui/tool_apuntes.py` es una *tool* de Open WebUI que llama a `POST /api/herramienta` del chat (`python -m rag.app`). El modelo del propio chat decide cuándo usar cada herramienta.

## Pruebas

```bash
python -m pytest -q        # sin Ollama: el modelo y los embeddings se simulan
```

Cubren el bucle del agente (memoria conversacional, filtro explícito de asignaturas, presupuesto global, corte de bucles, recuperación ante respuestas vacías, no duplicación de trabajos, argumentos inventados, test cortado, coincidencia sin tildes por asignatura), la fábrica Flask y la API (`/api/health`, `/api/ready`, `/api/chat`, `/api/chat_stream`, `/api/agente`, `/api/herramienta`, `/api/fuente/<id>`, `/api/documento/<id>`, `/api/test/corregir`, `/api/trabajos`, CORS/Host local, validación estricta 400/413/502/503/504, elección explícita local vs. nube y prompt anti-inyección), la configuración validada con rutas portables, la persistencia atómica y compatibilidad del índice, el indexado incremental resistente a fallos (`--dry-run`), la extracción de tablas DOCX, la calidad y corrección de tests conectada a `mis_fallos`/`consultar_progreso`, el ciclo de vida y cancelación de trabajos (incluido un tema con `; rm -rf ~` o flags `--help`, que no se ejecutan), el servidor MCP por subproceso `stdio`, la demo aislada, la fragmentación y el repaso espaciado.

## Estructura

```text
central-estudios-tutor/
├── README.md · LICENSE · pyproject.toml · requirements.txt
├── config.yaml              # rutas de apuntes, modelos y puertos (portable)
├── .env.example             # credenciales opcionales de Azure OpenAI
├── .github/workflows/
│   └── tests.yml            # CI: pytest en cada push
├── rag/                     # núcleo del tutor
│   ├── extract.py           # texto de pdf/docx/pptx/txt/md/html
│   ├── chunk.py             # fragmentos solapados
│   ├── embeddings.py        # embeddings vía Ollama (bge-m3)
│   ├── store.py             # índice local: matriz NumPy + metadatos JSON
│   ├── indexar.py           # construye/actualiza el índice (incremental, --dry-run)
│   ├── recuperacion.py      # búsqueda vectorial, BM25 e híbrida (RRF)
│   ├── app.py               # chat web local + API Flask
│   ├── agente.py            # bucle del agente: elige herramienta y responde
│   ├── herramientas.py      # registro único de herramientas (nombres, esquemas, validación)
│   ├── mcp_server.py        # las mismas herramientas como servidor MCP (stdio)
│   ├── trabajos.py          # infografía y pódcast en segundo plano
│   ├── tests_tutor.py       # tests generados por el tutor y su corrección
│   ├── recomendaciones.py   # «¿qué estudio ahora?»
│   ├── respaldo.py          # copia y restauración verificable del progreso
│   ├── catalogo.py          # asignaturas y modelos
│   ├── diagnose.py          # comprobación de configuración, Ollama y modelos
│   ├── demo_tfm.py          # corpus sintético de demostración
│   ├── evaluar*.py · analisis_tfm.py   # evaluación de recuperación, respuestas y agente
│   └── templates/           # chat.html.j2 · ayuda.html.j2
├── visor/                   # banco de preguntas y repaso espaciado Leitner
│   └── datos.py · examen.py · filtros.py · repaso.py
├── pipeline/                # cliente de Ollama/Azure, config y validación de salidas del LLM
├── integraciones/openwebui/
│   └── tool_apuntes.py      # las herramientas como tool de Open WebUI
├── tests/                   # pytest (sin Ollama: modelo y embeddings simulados)
└── docs/
    ├── ALCANCE.md · PUBLICACION.md
    ├── graficos.py · img/   # gráficos del README (claro/oscuro)
    ├── capturas/            # capturas de la interfaz
    └── video/               # vídeo de demo y vídeo explicativo
```

| Carpeta | Contenido |
|---|---|
| `rag/` | Extracción, fragmentación, índice, chat web, agente, servidor MCP, trabajos y evaluación. |
| `visor/` | Banco de preguntas y repaso espaciado (lo usan `mis_fallos` y `consultar_progreso`). |
| `pipeline/` | Cliente de Ollama, configuración y utilidades. |
| `integraciones/openwebui/` | Las herramientas como *tool* de Open WebUI. |
| `tests/` | Pruebas automáticas. |
| `docs/` | Matriz de alcance (`ALCANCE.md`), lista de publicación/licencias (`PUBLICACION.md`) y gráficos del README (`python docs/graficos.py` los regenera). |

## Límites

- El banco sintético es pequeño y su recuperación es casi trivial (15 fragmentos). La cifra exigente es la del índice real.
- La revisión de las respuestas se hizo con un asistente de IA; falta la confirmación humana.
- La infografía y el pódcast dependen de generadores externos (configurables). Sin ellos, el agente responde que no están disponibles.
- No se ha medido si el tutor mejora las notas; eso exigiría un estudio específico.

## Servicios externos

Opcional: copia `.env.example` a `.env` con tus credenciales de Azure OpenAI si quieres habilitar `gpt-4.1-mini` como opción explícita en el desplegable del chat. El modelo local sigue siendo el predeterminado incluso con `.env` configurado; sin él, todo funciona 100 % en local.

## Licencia

Código del proyecto bajo licencia [MIT](LICENSE). Los modelos de Ollama, Chatterbox y los modelos biomédicos evaluados conservan sus propias licencias y no se distribuyen en este repositorio (inventario detallado en [docs/PUBLICACION.md](docs/PUBLICACION.md)).

## Desarrollo

Desarrollado con asistentes de código (Claude Code y Codex), con trazabilidad de tareas y revisión de cada cambio.
