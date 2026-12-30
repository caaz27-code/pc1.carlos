# Datos, corpus y base operativa

Según la guía del curso, se mantienen separados el **conjunto de datos base** (entrenamiento y evaluación), el **corpus del RAG** (recuperación) y la **base operativa** (registros del sistema). Uno no sustituye al otro.

## 1. Conjunto de datos base (visión computacional)

| Fuente | Contenido | Licencia | Volumen | Estado |
|---|---|---|---|---|
| TACO (Trash Annotations in Context) | Residuos en playas, calles y entornos naturales con anotación COCO | CC BY 4.0 | 1,500 imágenes · 4,784 objetos · 60 categorías · 15 lotes | conversor listo (`prepare_taco.py`) |
| SeaClear Marine Debris | Residuos submarinos y de superficie con anotación por objeto | por verificar en la fuente | por confirmar tras la descarga | pendiente |
| Fotos locales propias | Muelles y playas de influencia pesquera (Perú) tomadas por el grupo | propia | por capturar | pendiente |

**Estructura esperada (no se versiona):**

```
data/raw/<fuente>/<escena_o_sesion>/imagen.jpg   # imágenes
data/raw/<fuente>/<escena_o_sesion>/imagen.txt   # etiquetas YOLO
```

**Preparación** (o todo junto en `notebooks/costa_limpia_colab.ipynb`):

```bash
git clone --depth 1 https://github.com/pedropro/TACO.git
PYTHONPATH=src python -m project.download_taco --taco-dir TACO/data   # descarga en paralelo
PYTHONPATH=src python -m project.prepare_taco --taco-dir TACO/data   # → data/raw/taco/<batch>/
PYTHONPATH=src python -m project.data                              # → data/processed/data.yaml y split_summary.json
```

- **Partición sin fuga:** ~80/10/10 agrupada por `fuente/lote` (`src/project/data.py`). En TACO, con semilla 42: prueba = lotes 5 y 14 (212 imágenes), validación = lotes 2 y 3 (189), entrenamiento = el resto (1,099). Fotos de un mismo lote nunca quedan repartidas entre particiones.
- **Clases:** taxonomía de 8 clases en `src/project/classes.py`, con mapeo desde las categorías de TACO y SeaClear.

### Fotos de prueba propias

`data/sample/fotos_prueba/`: 57 fotografías aportadas por el autor en dos tandas (41 de litoral, 3 de muelle y 13 de agua), redimensionadas a ≤ 1280 px. Se usan para **pruebas cualitativas** del detector y de la demo, no para entrenar, porque no tienen etiquetas. El detalle por archivo está en su [`README`](sample/fotos_prueba/README.md). Se excluyeron 8 imágenes: 7 con textos, logos o marcas de agua de terceros (p. ej., Shutterstock) y 1 con rótulos que parecían de evidencia.

Para la prueba de dominio cuantitativa (CP3) se anotará un subconjunto con etiquetas YOLO, siguiendo la nota técnica de registro fotográfico del corpus: georreferencia, escala, vista panorámica y vista de detalle.

## 2. Corpus del RAG

| Fuente | Contenido | Licencia | Tamaño | Fecha de versión |
|---|---|---|---|---|
| *Compendio técnico y normativo ambiental: residuos sólidos en muelles y costa del Perú*, elaborado por el autor ([`docs/references/compendio_normativo_residuos.docx`](../docs/references/compendio_normativo_residuos.docx); versión legible en [`catalogo_residuos_normativa.md`](../docs/references/catalogo_residuos_normativa.md)) | Parte I: escenarios (litoral, muelles, agua), 3 fichas y nota de registro fotográfico. Parte II: 6 normas generales (D.L. N.° 1278, D.S. N.° 014-2017-MINAM, NTP 900.058:2019, entre otras), 7 regímenes sectoriales (pesca, portuario/MARPOL, etc.) y 4 reglas operativas | Texto propio del autor. Las normas citadas son textos oficiales del Estado peruano, de dominio público | 1 documento · 5 tablas · 38 KB | 2026-12-11 |

**Archivos**

| Archivo | Uso | Fragmentos | Palabras |
|---|---|---|---|
| `data/corpus/normativa_residuos.jsonl` | **Corpus de la app** (curado a mano: un fragmento por idea, textos condensados) | 24 | 1,107 |
| `data/corpus/candidatos/normativa_auto.jsonl` | Candidato generado automáticamente desde el `.docx` (filas completas de las tablas) | 26 | 1,447 |
| `data/corpus/candidatos/id_map.json` | Equivalencia de ids curado → candidato, para evaluar el candidato con las mismas preguntas | — | — |
| `data/corpus/*.npy`, `*.faiss` | Caché de embeddings e índice FAISS; se regeneran solos y no se versionan | — | — |

Cada fragmento tiene `id`, `document`, `section`, `text`, `tipo` (escenario, ficha, nota, norma o regla), `fuente`, `fecha_version`, `vigencia` y `n_palabras`. En el corpus de la app hay 13 normas, 4 reglas, 3 escenarios, 3 fichas y 1 nota.

**Cómo actualizar el corpus** (cuando cambie una norma o el compendio):

1. Editar el compendio y guardar la nueva versión en `docs/references/compendio_normativo_residuos.docx`.
2. Regenerar el candidato:
   ```bash
   PYTHONPATH=src python -m project.corpus --docx docs/references/compendio_normativo_residuos.docx \
       --fecha AAAA-MM-DD --out data/corpus/candidatos/normativa_auto.jsonl
   ```
3. Si el cambio es puntual, editar también el fragmento curado correspondiente en `normativa_residuos.jsonl` (sin cambiar su `id`) y actualizar los metadatos:
   ```bash
   PYTHONPATH=src python -m project.corpus --enrich data/corpus/normativa_residuos.jsonl \
       --fecha AAAA-MM-DD --out data/corpus/normativa_residuos.jsonl
   ```
4. Evaluar: `python eval/rag_eval.py` (y `--corpus data/corpus/candidatos/normativa_auto.jsonl --id-map data/corpus/candidatos/id_map.json` para el candidato). El candidato reemplaza al curado solo si no empeora acierto@1 ni MRR.
5. Registrar el cambio en `docs/decisions.md`. El índice FAISS se reconstruye solo, porque su nombre lleva un hash del contenido.

> Antes de la entrega final, verificar la vigencia y el número de cada norma en *El Peruano* o en el SPIJ (campo `vigencia`, que hoy dice "por verificar").

## 3. Base operativa

`data/sample/inspecciones_ejemplo.csv`: formato de los registros que genera la aplicación. Son **datos ficticios** de ejemplo; no son mediciones reales.
