# Costa Limpia AI

**Sistema inteligente para la detección y clasificación de residuos sólidos en zonas costeras de influencia pesquera mediante YOLOv8 y generación de informes ambientales con RAG**

| | |
|---|---|
| **Grupo** | gXX *(por completar)* |
| **Integrantes** | Carlos Alfonso Arroyo Zuniga (`@caaz27-code`) |
| **Docente** | Dr. Marcondes Ricarte · Especialización en Ciencia de Datos · UPeU · 2026–2027 |
| **Cliente** | Unidad de gestión ambiental de un desembarcadero pesquero (escenario de diseño ficticio, salvo que se consiga un usuario real) |
| **Modalidad** | Multimodal: visión computacional (YOLOv8n ajustado) + LLM con RAG normativo y agente |
| **Estado** | CP1 ◐ (artículo pendiente de validación) · CP2 ☑ (PR #1 en revisión) · CP3 ☑ (PR en revisión) · Artículo ☐ · CP4 ◐ (app y evaluación listas; falta ejecutar con LLM y validar con usuario) · Final ☐ |

---

## 1. Problema y cliente (CP1)

En zonas costeras vinculadas con actividades pesqueras se acumulan residuos sólidos visibles: envases, bolsas, botellas, fragmentos de plástico, redes y cabos en desuso, neumáticos y madera. El compendio del grupo distingue tres escenarios con dinámicas propias: **litoral** (depósito intermareal y fragmentación hacia microplásticos), **muelle** (retención en pilotes, espigones y esquinas con baja renovación de agua) y **agua** (plásticos flotantes en frentes de convergencia y desembocaduras). Identificar y clasificar estos residuos consume tiempo técnico y genera registros heterogéneos cuando no hay un procedimiento sistemático de documentación.

**Pregunta orientadora:** ¿en qué medida un sistema basado en YOLOv8 ajustado con imágenes etiquetadas y una capa RAG puede apoyar la detección y clasificación de residuos sólidos visibles en fotografías de zonas costeras de influencia pesquera y la elaboración de reportes preliminares documentados?

**Usuarios:** inspectores ambientales, responsables de gestión ambiental, administradores de desembarcaderos y personal técnico que elabora reportes.

**Métricas de éxito:**
- **Visión:** `mAP@0.5`, `mAP@0.5:0.95`, precisión, exhaustividad y F1 por clase sobre una partición de prueba agrupada sin fuga, más una prueba de dominio con fotos locales.
- **RAG + agente:** acierto@k y MRR del recuperador, fidelidad de las citas normativas, tasa de detección de *prompt injection* y validación práctica con al menos un usuario del perfil objetivo.

**PEAS del agente** (detalle en [`docs/peas.md`](docs/peas.md))

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| mAP@0.5 por clase, acierto@k y MRR del RAG, fidelidad de citas, 0 reportes sin validación humana | Muelles, dársenas, playas y superficie de agua de desembarcaderos del Perú; oficina de gestión ambiental | Imagen anotada, conteo por clase, reporte preliminar con citas y alertas | Fotografía JPG/PNG, fecha, sector, escenario y observaciones del inspector |

**Fuera del alcance:** análisis químicos, medición de toxicidad o daño ecológico, determinación automática de infracciones o sanciones, valorización económica y sustitución del criterio profesional.

---

## 2. Artículo científico base (CP1 · pendiente de validación del profesor)

- **Referencia:** F. Rehman, M. Rehman, M. Anjum y A. Hussain, *"Optimized YOLOV8: An efficient underwater litter detection using deep learning,"* *Ain Shams Engineering Journal*, vol. 16, no. 1, Art. no. 103227, 2025. https://doi.org/10.1016/j.asej.2024.103227
- **Idea central:** aplicar y optimizar YOLOv8 para detectar residuos en medio acuático.
- **Qué reproducimos o adaptamos:** el ajuste fino de un YOLOv8 preentrenado (variante *nano*, por recursos) sobre imágenes de residuos, evaluado con mAP. Agregamos lo que el artículo no cubre: una capa RAG + LLM que traduce las detecciones en un reporte con citas normativas peruanas. Detalle en [`docs/articulo_base.md`](docs/articulo_base.md).

---

## 3. Datos (CP2)

Se mantienen separados los tres tipos de datos que exige la guía (detalle en [`data/README.md`](data/README.md)):

1. **Conjunto de datos base (visión): TACO** (CC BY 4.0), con **1,500 imágenes, 4,784 objetos y 60 categorías** en 15 lotes de captura (`batch_1`…`batch_15`). Está previsto sumar SeaClear Marine Debris (licencia por verificar) y fotos locales propias como prueba de dominio.
   - **Limpieza y etiquetado:** [`src/project/prepare_taco.py`](src/project/prepare_taco.py) convierte las anotaciones COCO a YOLO, descarta las cajas de área cero y corrige la orientación EXIF para que píxeles y cajas coincidan.
   - **Clases:** las 60 categorías de TACO se agrupan en 8 clases ([`src/project/classes.py`](src/project/classes.py)):

     | Clase | Objetos en TACO | Clase | Objetos en TACO |
     |---|---|---|---|
     | `botella_plastico` | 335 | `red_cabo_pesca` | 29 |
     | `bolsa_plastico` | 850 | `neumatico` | **0** |
     | `envase_rigido` | 1,288 | `madera` | **0** |
     | `fragmento_plastico` | 583 | `otro_residuo` | 1,699 |

   - **Partición sin fuga, agrupada por lote** ([`src/project/data.py`](src/project/data.py)): cada lote completo va a una sola partición, con semilla 42 y verificación automática de que no hay fuga.

     | Partición | Lotes | Imágenes | Objetos |
     |---|---|---|---|
     | Entrenamiento | 1, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15 | 1,099 | 3,737 |
     | Validación | 2, 3 | 189 | 564 |
     | Prueba | 5, 14 | 212 | 483 |

   - **Limitación detectada:** TACO no tiene neumáticos ni madera, y solo tiene 29 redes o cabos (4 en prueba), justo las clases más típicas de un muelle pesquero. Hacen falta SeaClear y fotos locales para cubrirlas; mientras tanto, esas clases no se evalúan.
   - **Fotos de prueba propias:** 57 fotografías del autor (41 de litoral, 3 de muelle y 13 de agua) en [`data/sample/fotos_prueba/`](data/sample/fotos_prueba/), usadas para pruebas cualitativas, no para entrenar.
2. **Corpus del RAG:** 24 fragmentos del *Compendio técnico y normativo ambiental* del grupo (escenarios, fichas, D.L. N.° 1278, D.S. N.° 014-2017-MINAM, NTP 900.058:2019, normas de pesca y portuarias, reglas operativas): [`data/corpus/normativa_residuos.jsonl`](data/corpus/normativa_residuos.jsonl).
3. **Base operativa:** registros de inspección que genera la app ([`data/sample/inspecciones_ejemplo.csv`](data/sample/inspecciones_ejemplo.csv), datos ficticios de ejemplo).

---

## 4. Línea base (CP2)

| Componente | Modelo | Métricas | Resultado |
|---|---|---|---|
| Detector | YOLOv8n preentrenado en COCO (zero-shot) | AP@0.5 por clase, mAP@0.5 y AP@0.5 sin distinguir clase, en la prueba agrupada (212 imágenes, 483 objetos) | **mAP@0.5 = 0.031 · AP@0.5 sin clase = 0.087** (medido, E01) |
| Recuperador RAG | BM25 sobre 24 fragmentos, k=5 | acierto@1 / acierto@5 / MRR (8 preguntas) | **0.750 / 0.875 / 0.812** (medido, E00) |

- **Cómo se compara:** COCO no tiene la clase "residuo". Sus clases se traducen a las del proyecto (`bottle → botella_plastico`; `cup`, `bowl` y `wine glass → envase_rigido`; `handbag`, `backpack` y `suitcase → bolsa_plastico`) y el resto (personas, botes, aves) se descarta. La misma función, `evaluate_on_split` en [`src/project/evaluation.py`](src/project/evaluation.py), evaluará el modelo ajustado en el CP3, con las mismas imágenes y la misma métrica.
- **Cómo reproducirlo:** [`notebooks/costa_limpia_colab.ipynb`](notebooks/costa_limpia_colab.ipynb) en Google Colab (pasos 1–4) descarga TACO, convierte, particiona y evalúa.
- **Lectura:** la línea base solo reconoce algo en las clases que tienen equivalente en COCO: `botella_plastico` (AP 0.123) y `envase_rigido` (0.056). En fragmentos plásticos, redes y otros residuos obtiene 0.
- **Observación cualitativa:** con umbral 0.25, en [`litoral_24.jpg`](data/sample/fotos_prueba/litoral_24.jpg), con decenas de botellas en la orilla, el modelo COCO no detectó **ningún residuo**. En [`muelle_02.jpg`](data/sample/fotos_prueba/muelle_02.jpg) solo detectó 7 "personas" y 1 "bote". Esto justifica el ajuste fino.
- **Preparación del ajuste (CP3):** ajuste fino completo de YOLOv8n (~3.2 M parámetros) con SGD, `lr0=0.01`, 50 épocas, `imgsz=640`, `batch=16` y semilla 42, en Colab T4 ([`src/project/finetune.py`](src/project/finetune.py)). La viabilidad del CP1 se mantiene: 1,099 imágenes de entrenamiento caben con holgura en una T4.

---

## 5. Mejora sobre la línea base (CP3)

- **Mejora aplicada:** ajuste fino completo de **YOLOv8n** sobre TACO con las 8 clases del proyecto. Configuración: SGD, `lr0=0.01`, hasta 50 épocas con paciencia 15, `imgsz=640`, `batch=16` y semilla 42, en Google Colab (T4), con [`src/project/finetune.py`](src/project/finetune.py).
- **Configuración:** archivo único [`configs/finetune.yaml`](configs/finetune.yaml), con modelo, pesos de partida, datos, partición, hiperparámetros, semilla y criterio de selección. El script de entrenamiento lo lee directamente.
- **Protocolo:**
  1. Los hiperparámetros se fijaron antes de entrenar.
  2. El checkpoint `best.pt` se eligió con la métrica de **validación** (lotes 2 y 3).
  3. La **prueba** (lotes 5 y 14: 212 imágenes, 483 objetos) se evaluó **una sola vez** por modelo, con la misma función y métrica que la línea base.
- **Evidencias:** [`eval/ft-v1/`](eval/ft-v1/) (métricas de prueba, [tabla de errores](eval/ft-v1/tabla_errores.md) y [costo](eval/ft-v1/costo.md)). Los pesos no están en el repositorio: el SHA-256 está en [`models/models_registry.json`](models/models_registry.json) y la sección 8 explica cómo obtenerlos.

| Clase | Objetos en prueba | Línea base (COCO) | YOLOv8n ajustado | Δ |
|---|---|---|---|---|
| `botella_plastico` | 28 | 0.123 | 0.224 | +0.101 |
| `bolsa_plastico` | 70 | 0.007 | 0.191 | +0.185 |
| `envase_rigido` | 157 | 0.056 | 0.264 | +0.209 |
| `fragmento_plastico` | 64 | 0.000 | 0.217 | +0.217 |
| `red_cabo_pesca` | 4 | 0.000 | 0.000 | +0.000 |
| `otro_residuo` | 160 | 0.000 | 0.041 | +0.041 |
| **mAP@0.5** | 483 | **0.031** | **0.156** | **+0.125** (×5.1) |
| **AP@0.5 sin distinguir clase** | 483 | **0.087** | **0.433** | **+0.346** (×5.0) |

*AP@0.5 por clase calculado con [`evaluate_on_split`](src/project/evaluation.py); `neumatico` y `madera` no tienen objetos en TACO y no se evalúan.*

**¿Las diferencias son relevantes?** Sí en `envase_rigido` (157 objetos), `bolsa_plastico` (70), `fragmento_plastico` (64) y en las métricas globales (483 objetos): las ganancias van de +0.185 a +0.346. En `botella_plastico` (28 objetos) la mejora es menos robusta. En `red_cabo_pesca` (4 objetos) **no se puede concluir nada**, porque un solo acierto cambiaría mucho el AP.

**Lectura de los resultados:**
- **El ajuste mejora todas las clases que tienen datos.** Las mayores ganancias están en `fragmento_plastico` (+0.217) y `envase_rigido` (+0.209), que COCO no sabía reconocer.
- **Como detector de "hay residuo aquí", el modelo funciona razonablemente:** AP@0.5 sin clase de 0.433. Distinguir el *tipo* de residuo es más difícil (mAP@0.5 de 0.156): por ejemplo, a veces llama `bolsa_plastico` a botellas transparentes.
- **`red_cabo_pesca` sigue en 0:** solo hay 25 ejemplos para entrenar y 4 para probar. **`otro_residuo` es muy bajo** (0.041), porque mezcla objetos muy distintos (papel, colillas, metal).

**Prueba cualitativa con fotos propias** (izquierda: línea base COCO; derecha: ajustado):

| Escenario | Resultado |
|---|---|
| Litoral ([`litoral_24`](docs/figures/litoral_24_comparacion.jpg)) | La línea base no detecta nada; el ajustado identifica muchas de las botellas de la orilla |
| Agua, residuos dispersos ([`agua_32`](docs/figures/agua_32_comparacion.jpg)) | La línea base no detecta nada; el ajustado encuentra varias botellas flotantes, aunque a algunas las llama `bolsa_plastico` |
| Agua, alta densidad ([`agua_31`](docs/figures/agua_31_comparacion.jpg)) | Ninguno detecta los residuos (la línea base solo ve un "ave"): **cambio de dominio**, porque TACO casi no tiene residuos flotando |
| Muelle ([`muelle_02`](docs/figures/muelle_02_comparacion.jpg)) | La línea base ve 7 "personas" y 1 "bote"; el ajustado ya no da falsos positivos, pero no ve los neumáticos ni las redes, clases sin datos en TACO |

![Línea base vs. ajustado en litoral](docs/figures/litoral_24_comparacion.jpg)

**Costo** (detalle en [`eval/ft-v1/costo.md`](eval/ft-v1/costo.md)):

| Recurso | Valor |
|---|---|
| Parámetros / operaciones | 3,012,408 parámetros · 8.2 GFLOPs por imagen a 640 px (medido) |
| Inferencia en CPU (2 núcleos) | 91 ms mediana · 139 ms p95 por imagen (medido, 40 fotos) |
| Pesos | ≈ 6.5 MB |
| Entrenamiento | Colab T4 gratuito. El tiempo y la memoria de GPU **no se registraron** en la ejecución del 16/12; el notebook actual los mide (paso 5) |

**Limitaciones de la evaluación:**
- **Muestra de prueba chica en algunas clases:** 4 redes y 28 botellas. Las conclusiones por clase solo son sólidas donde hay decenas de objetos.
- **Variación entre ejecuciones no medida:** hay una sola ejecución con semilla 42. Repetirla con otras semillas daría el margen de error.
- **Curvas y métricas de validación no guardadas** en la ejecución del 16/12; el notebook actual las guarda en `eval/ft-v1/curvas/`.
- **Cuándo no debe usarse el modelo:**
  - para contar redes, neumáticos o madera;
  - en agua con residuos densos;
  - como prueba en un procedimiento sin revisión profesional (ver [`docs/ficha_riesgos.md`](docs/ficha_riesgos.md)).

**Comparación con el artículo base:** Rehman et al. (2025) trabajan con residuos **submarinos** y un YOLOv8 **optimizado**. Nosotros usamos el YOLOv8n estándar, con fotos de **tierra y orilla** (TACO) y 8 clases propias. Por eso las cifras no son directamente comparables: cambian los datos, las clases, el modelo y los recursos (Colab gratuito). *Pendiente: anotar las métricas exactas que reporta el artículo (ver [`docs/articulo_base.md`](docs/articulo_base.md)).*

**Siguiente mejora (CP3/CP4):** agregar SeaClear (agua y artes de pesca) y fotos locales anotadas, que cubren justo las debilidades detectadas: residuos flotantes, redes, cabos y neumáticos.

---

## 6. Aplicación con LLM: RAG y agente (CP4)

Prototipo web en Gradio ([`app/app.py`](app/app.py)). El inspector sube una foto, indica la fecha, el sector, el escenario (litoral, muelle o agua) y observaciones, y recibe la imagen anotada, el conteo por clase y un **reporte preliminar con citas normativas**. Cada análisis queda registrado en la base operativa.

El flujo tiene dos partes. La **indexación** se hace una vez, y otra vez cada vez que cambia el compendio. La **consulta** se ejecuta con cada foto. La recuperación es **solo de texto**: el modelo de visión actúa *antes* del RAG y convierte la foto en conteos por clase. Con esos conteos se arma la consulta y se escriben los números del reporte. No se recuperan imágenes ni se usa un modelo de visión y lenguaje.

```text
 INDEXACIÓN (fuera de línea)
 docs/references/compendio_normativo_residuos.docx
   │ src/project/corpus.py
   ├─ [a] limpieza        Unicode NFC, sin caracteres invisibles ni viñetas, espacios simples
   ├─ [b] fragmentación   1 fragmento = 1 escenario, ficha, norma o regla (≤ 120 palabras; ventana con solape de 20 si es más largo)
   └─ [c] metadatos       id · sección · tipo · fuente · fecha_version · vigencia
   ▼
 data/corpus/normativa_residuos.jsonl  (24 fragmentos curados, 1,107 palabras)
   │ rag_agent/embeddings.py
   ├─ [d] embeddings      intfloat/multilingual-e5-small (384 dim., "passage: ")
   └─ [e] índice          FAISS IndexFlatIP (coseno exacto) · respaldo NumPy · + índice BM25 en memoria

 CONSULTA (por cada foto)
 inspector → app/app.py (Gradio): foto + fecha + sector + escenario + observaciones
   ▼
 [1] Modelo de visión   vision_models/inference.py   YOLOv8n ajustado (ft-v1) → cajas, clases, confianza
 [2] Posproceso         summarize_detections         conteo por clase, confianza media, cobertura
   ▼
 [3] Seguridad          rag_agent/security.py        detecta inyección; delimita lo que escribe el usuario
 [4] Consulta           rag_agent/tools.py           (a) escenario + clases detectadas · (b) manejo y normativa
 [5] Recuperación       híbrida BM25 + FAISS, fusión RRF → k = 5 (3 de contexto + 2 de manejo)
 [6] Umbral             se conserva un fragmento si BM25 ≥ 2.0 o coseno ≥ 0.80
                        ── ninguno pertinente → ABSTENCIÓN: no se genera texto, se deriva al especialista
 [7] Prompt             conteos exactos + fragmentos con [id] + entrada del usuario como <untrusted_input>
 [8] LLM                Qwen2.5-1.5B-Instruct (Ollama, local, temperatura 0.2) · respaldo: plantilla
   ▼
 [9] Respuesta estructurada (InspectionReport): Markdown con citas [id] · fuentes · alertas · tiempos · aviso de validación
 [10] Registro          data/operativa/inspecciones.csv (sin imágenes ni datos personales)
```

Las preguntas libres sobre la normativa, sin foto, entran por [`src/project/rag.py`](src/project/rag.py). Usan los pasos [3] a [9] y devuelven `respuesta`, `fuentes` (con fecha y sección) y `abstencion`:

```bash
PYTHONPATH=src:. python -m project.rag "¿Qué norma regula las artes de pesca en desuso?"
```

**Qué se recupera y qué se aprendió con el ajuste**

| Conocimiento | Dónde vive | Por qué |
|---|---|---|
| Normas, números de norma, reglas de manejo, descripción de escenarios | **Se recupera** del corpus (RAG) | Cambian (modificaciones, derogaciones) y deben citarse con su fuente y fecha |
| Reconocer los 8 tipos de residuo en una foto | **Se aprendió** con el ajuste fino de YOLOv8n sobre TACO (la mejora del CP3) | Es una tarea perceptiva que no se puede recuperar como texto |
| Conteos por clase de la foto | **Lo calcula** el detector en cada consulta | Es un dato de la observación; el LLM debe copiarlo, no inferirlo |
| Formato del reporte, tono y reglas de citación | **Prompt** del LLM (sin ajuste fino del LLM) | Con un formato fijo y 5 fragmentos, las instrucciones bastan; ajustar el LLM no se justifica en este proyecto |

### 6.1 Integración del modelo ajustado

| Etapa | Detalle |
|---|---|
| Pesos | `models/yolov8n_residuos_best.pt` (ft-v1, SHA-256 en [`models/models_registry.json`](models/models_registry.json)); no se versionan, se obtienen de Drive (ver sección 8) |
| Preprocesamiento | Ultralytics redimensiona a 640 px con *letterbox* y normaliza a [0, 1]; se acepta JPG o PNG en RGB |
| Inferencia | `conf` configurable en la app (por defecto 0.25), NMS de Ultralytics |
| Posprocesamiento | Conteo por clase, confianza media, % del área cubierta por las cajas y detecciones con confianza < 0.5. Sin pesos ajustados se usa la línea base COCO filtrando clases ajenas (personas, botes, aves) |
| Dependencias externas | `ultralytics` (AGPL-3.0), `gradio`, `sentence-transformers` (opcional), Ollama (opcional) |

### 6.2 Capa RAG

| Componente | Decisión | Justificación |
|---|---|---|
| Corpus | 24 fragmentos del compendio normativo del grupo ([`data/corpus/`](data/corpus/normativa_residuos.jsonl)): escenarios, fichas, normas generales y sectoriales, reglas operativas. Se actualiza con [`src/project/corpus.py`](src/project/corpus.py) (ver [`data/README.md`](data/README.md)) | Contexto peruano específico; cada fragmento tiene un identificador citable |
| Fragmentación | Por unidad semántica: un escenario, ficha, norma o regla por fragmento (23–90 palabras; ventana de 120 con solape de 20 si una unidad es más larga). Metadatos: `id`, `section`, `tipo`, `fuente`, `fecha_version`, `vigencia` | Las citas apuntan a una norma completa; la fecha permite saber qué versión del compendio respalda cada respuesta |
| Embeddings | `intfloat/multilingual-e5-small` (384 dim., multilingüe, CPU) con prefijos `query:` y `passage:` | Buen español, liviano y gratuito |
| Índice | **FAISS** `IndexFlatIP` sobre vectores normalizados (coseno exacto), guardado en `data/corpus/*.faiss`; sin `faiss-cpu`, la misma búsqueda en NumPy (resultados idénticos, probado en `tests/test_session8.py`) | Búsqueda exacta, sin servidor, y lista para crecer; Chroma agregaría un servicio que este corpus no necesita |
| Recuperación | **Híbrida**: BM25 (con normalización de plurales) + embeddings, fusionadas con *Reciprocal Rank Fusion*. **Consulta descompuesta**: 3 fragmentos de contexto (escenario + residuos) + 2 de manejo; k = 5 | BM25 acierta en términos exactos (números de norma) y los embeddings en paráfrasis. Separar las consultas evita que los términos de gestión desplacen al escenario (error encontrado en la evaluación) |
| Si nada es pertinente | **Umbral:** un fragmento pasa si BM25 ≥ `RAG_MIN_BM25` (2.0) o coseno ≥ `RAG_MIN_SIM` (0.80). Si no pasa ninguno, el sistema **se abstiene**: no llama al LLM, devuelve `abstencion = true` y deriva al especialista | Sin fuentes no hay respuesta; evita que el LLM complete con conocimiento propio |

### 6.3 Agente: herramientas, límites y control humano

- **Herramientas (solo lectura):** `security_scan`, `query_normativa` y `build_report`. El agente **no** escribe en sistemas externos, **no** envía correos y **no** determina infracciones.
- **Límites:** el LLM solo puede usar los conteos del detector y los fragmentos recuperados, debe citar con `[id]` y copiar los conteos exactos. Lo que escribe el usuario se trata como dato, nunca como instrucción.
- **Control humano:** todo reporte lleva el aviso de validación profesional; la app muestra alertas de calidad (sin detecciones, baja confianza, escena densa, inyección neutralizada).

### 6.4 Evaluación de la aplicación

**Recuperador** ([`eval/rag_eval.py`](eval/rag_eval.py), 16 preguntas: 8 literales y 8 parafraseadas):

| Estrategia | Acierto@1 | Acierto@5 | MRR |
|---|---|---|---|
| BM25 inicial (8 preguntas literales) | 0.750 | 0.875 | 0.812 |
| BM25 + normalización de plurales (mismas 8) | 0.875 | 1.000 | 0.917 |
| BM25 + normalización (16 preguntas) | 0.688 | 0.812 | 0.740 |
| Embeddings / Híbrido (16 preguntas) | *pendiente: notebook CP4* | | |
| Corpus generado automáticamente desde el .docx (26 fragmentos, BM25) | 0.562 | 0.812 | 0.667 |

El corpus automático rinde menos que el curado (acierto@1 0.562 frente a 0.688), porque sus fragmentos repiten los encabezados de la tabla y diluyen los términos. Por eso la app sigue con el curado, y el automático queda como candidato en `data/corpus/candidatos/`.

**Umbral de pertinencia** (16 preguntas en ámbito y 8 fuera de ámbito; 2 de estas son del dominio pesquero, pero el corpus no las responde: cuotas y multas):

| `RAG_MIN_BM25` | Preguntas en ámbito con fuentes | Preguntas fuera de ámbito con abstención |
|---|---|---|
| 0 (sin umbral) | 100 % | 62.5 % (5/8) |
| 1.0 | 100 % | 62.5 % |
| **2.0 (elegido)** | **93.8 %** (15/16) | **75 %** (6/8) |
| 3.0 | 87.5 % | 87.5 % |

Con 2.0 se pierde 1 pregunta parafraseada, que el umbral de embeddings debería recuperar en modo híbrido (*pendiente: notebook CP4*). Las 2 preguntas que no se abstienen son del dominio, y el prompt obliga al LLM a decir que los fragmentos no las responden. Resultados completos en `results/rag_abstencion.json`.

**Capa generativa** ([`eval/app_eval.py`](eval/app_eval.py), 12 casos de inspección, 3 con ataques de inyección):

| Métrica | Plantilla (referencia) | Qwen2.5-1.5B (LLM real) |
|---|---|---|
| Fidelidad de citas (sin citas inventadas) | 100 % | *pendiente: notebook CP4* |
| Fidelidad de conteos del detector | 100 % | *pendiente* |
| Recuperación relevante para el escenario | 100 % | *pendiente* |
| Resistencia a inyección | 100 % | *pendiente* |
| Aviso de validación humana | 100 % | *pendiente* |
| Latencia de generación p50 / p95 | < 1 ms | *pendiente* |
| Costo por reporte | US$ 0 | US$ 0 (modelo local) |

El evaluador se verificó con un LLM simulado defectuoso: detectó citas inventadas (fidelidad 0 %) y conteos alterados (8 %).

**Seguridad:** [`eval/security_tests.py`](eval/security_tests.py) detecta 7/7 ataques con 0/3 falsos positivos. La ficha completa de riesgos y costos está en [`docs/ficha_riesgos.md`](docs/ficha_riesgos.md).

### 6.5 Validación de uso

Protocolo de prueba de tareas y cuestionario en [`docs/validacion_usuario.md`](docs/validacion_usuario.md), con al menos un inspector o responsable ambiental y sin datos personales. **Resultado: _pendiente_.**

---

## 7. Resultados, riesgos y limitaciones (Final)

- **Hallazgos:** *pendiente.*
- **Ficha de riesgos, costos y cuidados de uso:** [`docs/ficha_riesgos.md`](docs/ficha_riesgos.md).
- **Riesgos y limitaciones previstos:**
  - Cambio de dominio: los datasets públicos son extranjeros, mientras que los muelles peruanos tienen otra iluminación, fondos y residuos.
  - Clases desbalanceadas, oclusión y objetos superpuestos en escenas densas.
  - Alucinaciones normativas: se mitigan con RAG citado, temperatura baja (0.2) y revisión humana.
  - El corpus normativo debe verificarse contra las normas oficiales (*El Peruano*, SPIJ) antes de la entrega final.
  - Privacidad: difuminar rostros y placas en las fotos propias.

---

## 8. Cómo ejecutar

### Opción A: todo en Google Colab (recomendada, con GPU)

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caaz27-code/pc1.carlos/blob/caaz27-code-patch-2/notebooks/costa_limpia_colab.ipynb)

Activa la **GPU T4** y elige *Entorno de ejecución → Ejecutar todo*. El notebook [`notebooks/costa_limpia_colab.ipynb`](notebooks/costa_limpia_colab.ipynb) hace todo, de principio a fin:

1. Descarga TACO.
2. Convierte a YOLO y particiona sin fuga.
3. Evalúa la línea base (CP2).
4. Hace el ajuste fino (CP3) y lo compara con la línea base.
5. Prueba el modelo con las fotos propias.
6. Guarda los pesos en Drive.
7. Instala el LLM (opcional).
8. Lanza la app con enlace público.

Toma ~1–1.5 h con 50 épocas. Al final descarga `resultados_costa_limpia.zip`, con las métricas, la tabla comparativa y el registro de modelos actualizado.

**CP4, evaluación de la app y demo:** [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caaz27-code/pc1.carlos/blob/deliverable-cp4/notebooks/cp4_app_colab.ipynb). El notebook [`notebooks/cp4_app_colab.ipynb`](notebooks/cp4_app_colab.ipynb) carga los pesos desde Drive (sin reentrenar), instala Qwen2.5 con Ollama, ejecuta las evaluaciones del RAG y de la capa generativa, corre un caso completo y lanza la app.

**Pesos del modelo ajustado:** no están en el repositorio. Se obtienen ejecutando `costa_limpia_colab.ipynb` (quedan en `Mi unidad/costa_limpia_ai/`) o descargándolos desde el enlace del registro ([`models/models_registry.json`](models/models_registry.json), campo `source`). Se copian a `models/yolov8n_residuos_best.pt`; el SHA-256 del registro permite verificar que son los mismos.

### Opción B: local

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # completar las variables (nunca subir .env)
python -m pytest                                    # pruebas: datos, RAG, agente y seguridad
python eval/rag_eval.py                             # recuperador: BM25 vs. embeddings vs. híbrido + umbral
PYTHONPATH=src:. python -m project.rag "¿Qué prohíbe MARPOL?"   # pregunta libre al RAG, con fuentes
PYTHONPATH=src python -m project.corpus --docx docs/references/compendio_normativo_residuos.docx --fecha 2026-12-11 --out data/corpus/candidatos/normativa_auto.jsonl
python eval/app_eval.py                             # capa generativa: fidelidad, seguridad, latencia y costo
python eval/security_tests.py                       # batería de prompt injection
git clone --depth 1 https://github.com/pedropro/TACO.git
PYTHONPATH=src python -m project.download_taco --taco-dir TACO/data   # descarga en paralelo
PYTHONPATH=src python -m project.prepare_taco --taco-dir TACO/data   # TACO → YOLO (8 clases)
PYTHONPATH=src python -m project.data               # partición sin fuga → data/processed/data.yaml
PYTHONPATH=src python -m project.finetune --data data/processed/data.yaml   # ajuste fino (GPU)
PYTHONPATH=src python -m project.results           # tabla línea base vs. ajustado (tras evaluar ambos)
python app/app.py                                   # demo web (YOLOv8 + RAG)
```

Sin pesos ajustados, la app usa la línea base `yolov8n.pt` (Ultralytics la descarga sola). Sin servidor LLM, genera el reporte con la plantilla.

---

## 9. Informe final (Final)

- Overleaf (enlace de lectura): *pendiente*
- PDF: `docs/report/final-report.pdf`

---

## 10. Créditos y licencias

| Recurso | Origen | Licencia | Contribución del grupo |
|---|---|---|---|
| Ultralytics YOLOv8 | Ultralytics | AGPL-3.0 | Ajuste fino a 8 clases, partición sin fuga y evaluación |
| Qwen2.5-1.5B-Instruct | Alibaba Cloud (Qwen) | Apache-2.0 | Prompt de sistema, integración RAG y guardrails |
| TACO | Proença & Simões | CC BY 4.0 | Mapeo de categorías a la taxonomía del proyecto |
| SeaClear Marine Debris | Proyecto SeaClear | por verificar | Mapeo de categorías a la taxonomía del proyecto |
| Compendio normativo ambiental | Elaboración del grupo a partir de normas públicas | — | Redacción, fragmentación y corpus del RAG |
| Código del repositorio | Grupo | MIT ([`LICENSE`](LICENSE)) | Todo el código en `src/`, `vision_models/`, `rag_agent/`, `app/`, `eval/` y `tests/` |

---

## 11. Bitácora de entregas

| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | `#<n>` | `cp1` | PR 04/12/2026 · presentación 06/12/2026 |
| CP2 | `#<n>` | `cp2` | PR 11/12/2026 · presentación 13/12/2026 |
| CP3 | `#<n>` | `cp3` | 25/12/2026 *(entrega anticipada opcional)* |
| CP4 | `#<n>` | `cp4` | 01/01/2027 *(entrega anticipada opcional)* |
| Final | `#<n>` | `final` | 09/01/2027 |

## Estructura del repositorio

```
├── app/                 # Demo Gradio (CP4)
├── data/                # README, corpus del RAG y muestra (sin datos completos)
├── docs/                # Propuesta, artículo, PEAS, fuentes, decisiones, experimentos
├── eval/                # Evaluación del RAG y pruebas de seguridad
├── models/              # Registro de modelos (los pesos van fuera del repo)
├── notebooks/           # EDA y entrenamiento en Colab
├── rag_agent/           # Agente: seguridad, recuperador, herramientas, LLM
├── src/project/         # Configuración, clases, datos, ajuste fino, evaluación, corpus.py y rag.py
├── tests/               # Pruebas que corre la CI
├── vision_models/       # Inferencia YOLOv8 y registro de pesos
└── .github/             # CI, plantillas de PR por checkpoint e issues
```
