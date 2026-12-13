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

**Preparación** (o todo junto en `notebooks/cp2_datos_linea_base.ipynb`):

```bash
git clone --depth 1 https://github.com/pedropro/TACO.git
python TACO/download.py --dataset_path TACO/data/annotations.json
PYTHONPATH=src python -m project.prepare_taco --taco-dir TACO/data   # → data/raw/taco/<batch>/
PYTHONPATH=src python -m project.data                              # → data/processed/data.yaml y split_summary.json
```

- **Partición sin fuga:** ~80/10/10 agrupada por `fuente/lote` (`src/project/data.py`). En TACO, con semilla 42: prueba = lotes 5 y 14 (212 imágenes), validación = lotes 2 y 3 (189), entrenamiento = el resto (1,099). Fotos de un mismo lote nunca quedan repartidas entre particiones.
- **Clases:** taxonomía de 8 clases en `src/project/classes.py`, con mapeo desde las categorías de TACO y SeaClear.

### Fotografías de referencia (no se versionan)

Las 36 fotografías reunidas por el grupo (`FOTOS.zip`) provienen de medios y sitios web, y varias tienen marcas de agua o texto superpuesto. **No se suben al repositorio** porque no tenemos licencia para redistribuirlas. Sirven solo como referencia visual de los escenarios **litoral**, **muelle** y **agua**, y para pruebas cualitativas de la demo. Guardarlas localmente en `data/evidencia/`, que está ignorada por git.

Para el conjunto de prueba "local" se necesitan fotos **propias** tomadas en un desembarcadero, siguiendo la nota técnica de registro fotográfico del corpus: georreferencia, escala, vista panorámica y vista de detalle.

## 2. Corpus del RAG

`data/corpus/normativa_residuos.jsonl` tiene 24 fragmentos (`id`, `document`, `section`, `text`) transcritos del *Compendio técnico y normativo ambiental: residuos sólidos en muelles y costa del Perú* (`docs/references/catalogo_residuos_normativa.md`):

- **Parte I:** escenarios (litoral, muelles, agua), fichas descriptivas y nota sobre registro fotográfico.
- **Parte II:** D.L. N.° 1278, D.S. N.° 014-2017-MINAM, NTP 900.058:2019, normas sectoriales (pesca, portuario/MARPOL, etc.) y reglas operativas.

> Antes de la entrega final, verificar la vigencia y el número de cada norma en *El Peruano* o en el SPIJ, y añadir los textos oficiales en PDF si se requiere más detalle.

## 3. Base operativa

`data/sample/inspecciones_ejemplo.csv`: formato de los registros que genera la aplicación. Son **datos ficticios** de ejemplo; no son mediciones reales.
