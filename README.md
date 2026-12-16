# Costa Limpia AI

**Sistema inteligente para la detección y clasificación de residuos sólidos en zonas costeras de influencia pesquera mediante YOLOv8 y generación de informes ambientales con RAG**

| | |
|---|---|
| **Grupo** | gXX *(por completar)* |
| **Integrantes** | Carlos Alfonso Arroyo Zuniga (`@caaz27-code`) |
| **Docente** | Dr. Marcondes Ricarte · Especialización en Ciencia de Datos · UPeU · 2026–2027 |
| **Cliente** | Unidad de gestión ambiental de un desembarcadero pesquero (escenario de diseño ficticio, salvo que se consiga un usuario real) |
| **Modalidad** | Multimodal: visión computacional (YOLOv8n ajustado) + LLM con RAG normativo y agente |
| **Estado** | CP1 ◐ (artículo pendiente de validación) · CP2 ◐ (datos listos; métrica de línea base pendiente) · Artículo ☐ · CP3 ☐ · CP4 ◐ (esqueleto) · Final ☐ |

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
   - **Fotos de prueba propias:** 31 fotografías del autor (16 de litoral, 3 de muelle y 12 de agua) en [`data/sample/fotos_prueba/`](data/sample/fotos_prueba/), usadas para pruebas cualitativas, no para entrenar.
2. **Corpus del RAG:** 24 fragmentos del *Compendio técnico y normativo ambiental* del grupo (escenarios, fichas, D.L. N.° 1278, D.S. N.° 014-2017-MINAM, NTP 900.058:2019, normas de pesca y portuarias, reglas operativas): [`data/corpus/normativa_residuos.jsonl`](data/corpus/normativa_residuos.jsonl).
3. **Base operativa:** registros de inspección que genera la app ([`data/sample/inspecciones_ejemplo.csv`](data/sample/inspecciones_ejemplo.csv), datos ficticios de ejemplo).

---

## 4. Línea base (CP2)

| Componente | Modelo | Métricas | Resultado |
|---|---|---|---|
| Detector | YOLOv8n preentrenado en COCO (zero-shot) | AP@0.5 por clase, mAP@0.5 y AP@0.5 sin distinguir clase, en la prueba agrupada (212 imágenes) | *pendiente: ejecutar el notebook* |
| Recuperador RAG | BM25 sobre 24 fragmentos, k=5 | acierto@1 / acierto@5 / MRR (8 preguntas) | **0.750 / 0.875 / 0.812** (medido, E00) |

- **Cómo se compara:** COCO no tiene la clase "residuo". Sus clases se traducen a las del proyecto (`bottle → botella_plastico`; `cup`, `bowl` y `wine glass → envase_rigido`; `handbag`, `backpack` y `suitcase → bolsa_plastico`) y el resto (personas, botes, aves) se descarta. La misma función, `evaluate_on_split` en [`src/project/evaluation.py`](src/project/evaluation.py), evaluará el modelo ajustado en el CP3, con las mismas imágenes y la misma métrica.
- **Cómo reproducirlo:** [`notebooks/costa_limpia_colab.ipynb`](notebooks/costa_limpia_colab.ipynb) en Google Colab (pasos 1–4) descarga TACO, convierte, particiona y evalúa.
- **Observación cualitativa:** con umbral 0.25, en [`litoral_24.jpg`](data/sample/fotos_prueba/litoral_24.jpg), con decenas de botellas en la orilla, el modelo COCO no detectó **ningún residuo**. En [`muelle_02.jpg`](data/sample/fotos_prueba/muelle_02.jpg) solo detectó 7 "personas" y 1 "bote". Esto justifica el ajuste fino.
- **Preparación del ajuste (CP3):** ajuste fino completo de YOLOv8n (~3.2 M parámetros) con SGD, `lr0=0.01`, 50 épocas, `imgsz=640`, `batch=16` y semilla 42, en Colab T4 ([`src/project/finetune.py`](src/project/finetune.py)). La viabilidad del CP1 se mantiene: 1,099 imágenes de entrenamiento caben con holgura en una T4.

---

## 5. Mejora sobre la línea base (CP3)

- **Mejora prevista:** ajuste fino completo de **YOLOv8n** (`epochs=50`, `imgsz=640`, `batch=16`, `lr0=0.01`, `seed=42`) en Google Colab (T4), con [`src/project/finetune.py`](src/project/finetune.py). Plan alternativo: congelar el *backbone* o usar un subconjunto de datos.

| Modelo | mAP@0.5 | mAP@0.5:0.95 | Δ vs. línea base |
|---|---|---|---|
| Línea base: YOLOv8n COCO | *pendiente* | *pendiente* | — |
| YOLOv8n ajustado (v1) | *pendiente* | *pendiente* | *pendiente* |
| YOLOv8n ajustado: fotos locales | *pendiente* | *pendiente* | *pendiente* |

La tabla por clase se genera automáticamente en `results/comparison.md` (paso 6 del notebook).

---

## 6. Aplicación con LLM: RAG y agente (CP4)

```text
 usuario (inspector ambiental) → app/app.py (Gradio)
        │  foto + fecha + sector + escenario + observaciones
        ▼
 vision_models/inference.py   YOLOv8n → conteo por clase, confianza, cobertura
        │
        ▼
 rag_agent/agent.py  (orquestador)
   ├─► security.py     detecta y neutraliza prompt injection en los campos de texto
   ├─► tools.py        arma la consulta (escenario + clases) y alertas de calidad
   ├─► retriever.py    BM25 sobre el corpus normativo (top-k = 5)
   └─► llm_client.py   Qwen2.5-1.5B-Instruct vía API compatible OpenAI (Ollama)
                       └─ respaldo: plantilla determinista si no hay LLM
        │
        ▼
 Imagen anotada + reporte preliminar con citas [id] + alertas + marca de validación humana
```

- **Control humano:** el agente solo lee y redacta un borrador; no determina infracciones ni sanciones, y todo reporte lleva la marca de validación humana obligatoria.
- **Seguridad:** los campos del usuario se envían al LLM dentro de `<untrusted_input>`; la batería [`eval/security_tests.py`](eval/security_tests.py) detecta 7/7 ataques con 0/3 falsos positivos.

---

## 7. Resultados, riesgos y limitaciones (Final)

- **Hallazgos:** *pendiente.*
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

### Opción B: local

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # completar las variables (nunca subir .env)
python -m pytest                                    # pruebas: datos, RAG, agente y seguridad
python eval/rag_eval.py                             # evaluación del recuperador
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
├── src/project/         # Configuración, clases, datos, ajuste fino, evaluación
├── tests/               # Pruebas que corre la CI
├── vision_models/       # Inferencia YOLOv8 y registro de pesos
└── .github/             # CI, plantillas de PR por checkpoint e issues
```
