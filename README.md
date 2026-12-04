# Sistema inteligente para la detección y clasificación de residuos sólidos en zonas costeras de influencia pesquera mediante YOLOv8 y generación de informes ambientales con RAG

**Proyecto aplicado de Inteligencia Artificial** · Especialización en Ciencia de Datos · UPeU · 2026–2027

**Integrantes:** _Carlos Alfonso Arroyo Zuniga_ _Manuel Tuesta Moreno_
**Docente:** Dr. Marcondes Ricarte

> Entrega: **Checkpoint 1 (CP1)**: problema, cliente y artículo científico base.
> PR: 04/12/2026 · Presentación: 06/12/2026 (5 + 3 min).

## Problema

En zonas costeras vinculadas con actividades pesqueras se observan residuos sólidos visibles (envases, bolsas, botellas, fragmentos de plástico y materiales de actividades marítimas). Identificarlos y clasificarlos consume tiempo del personal técnico y genera registros heterogéneos cuando no hay un procedimiento sistemático de documentación.

**Pregunta orientadora:** ¿En qué medida un sistema basado en YOLOv8 ajustado con imágenes etiquetadas y una capa RAG puede apoyar la detección y clasificación de residuos sólidos visibles en fotografías de zonas costeras de influencia pesquera y la elaboración de reportes preliminares documentados?

## Cliente y beneficiarios

- **Cliente de diseño:** unidad o responsable de gestión ambiental de un desembarcadero pesquero (escenario ficticio, salvo que se consiga un usuario real).
- **Usuarios:** inspectores ambientales, responsables de gestión ambiental, administradores de desembarcaderos y personal técnico que elabora reportes.
- **Beneficio:** agilizar la organización de la evidencia fotográfica y estandarizar un primer registro de residuos visibles, manteniendo la validación humana.

## Solución

| Etapa | Descripción |
|---|---|
| Entrada | Fotografía JPG/PNG, fecha, ubicación/sector y observaciones opcionales. |
| Visión artificial | YOLOv8n detecta objetos: clase, caja y confianza. |
| Recuperación | RAG busca fragmentos pertinentes en un corpus de normativa ambiental. |
| Generación | Un LLM (Qwen2.5-1.5B-Instruct) redacta un reporte preliminar con referencias. |
| Salida | Imagen anotada, conteo por clase y reporte revisable por una persona. |

**Fuera del alcance:** análisis químicos, medición de toxicidad o daño ecológico, determinación automática de infracciones o sanciones, valorización económica y sustitución del criterio profesional.

## Artículo científico base

Rehman, F., Rehman, M., Anjum, M., & Hussain, A. (2025). *Optimized YOLOV8: An efficient underwater litter detection using deep learning.* Ain Shams Engineering Journal, 16(1), 103227. https://doi.org/10.1016/j.asej.2024.103227

Estado: **pendiente de validación del profesor.** Detalle en [`docs/articulo_base.md`](docs/articulo_base.md).

## Documentos del CP1

| Documento | Contenido |
|---|---|
| [`docs/propuesta_CP1.md`](docs/propuesta_CP1.md) | Propuesta completa: problema, solución, artículo, modelo, datos, viabilidad, evaluación, riesgos y cronograma. |
| [`docs/articulo_base.md`](docs/articulo_base.md) | Referencia completa, justificación y estado de validación. |
| [`docs/fuentes_datos.md`](docs/fuentes_datos.md) | Datasets (SeaClear, TACO, fotos locales): fuente, formato, licencia y volumen. |
| [`docs/peas.md`](docs/peas.md) | Descripción PEAS del agente y propiedades del entorno. |

## Lista de verificación CP1

- [x] Título y descripción del problema.
- [x] Cliente/beneficiarios y evidencia inicial a recopilar.
- [x] Solución, entradas, salidas y alcance.
- [x] Artículo base con título, autores, año y DOI (lectura y validación pendientes).
- [x] Modelo preentrenado, versión, pesos, licencia y tarea original.
- [x] LLM previsto y arquitectura RAG.
- [ ] Dataset: volumen real disponible (pendiente tras la descarga).
- [x] Viabilidad técnica: entorno, parámetros, GPU y plan alternativo.
- [x] Plan de adaptación, línea base, métricas y riesgos.
- [ ] Distribución de responsabilidades (completar integrantes).
- [ ] Pull Request abierto para revisión del profesor.

## Estructura del repositorio

```
├── README.md
├── docs/          # Documentos del CP1
├── data/          # raw/ y processed/ (no se suben datos con restricciones)
├── notebooks/     # Exploración de datos (CP2)
├── src/           # Entrenamiento, evaluación e inferencia (CP2–CP3)
├── rag/           # Corpus y pipeline RAG (CP4)
├── app/           # Aplicación integrada (CP4)
├── requirements.txt
└── .gitignore
```
