# Evidencias de la ejecución ft-v1 (CP3)

Configuración: [`configs/finetune.yaml`](../../configs/finetune.yaml) · Pesos: fuera del repositorio (ver [`models/models_registry.json`](../../models/models_registry.json), SHA-256 `5766712c…b5b7ffa`).

| Archivo | Contenido | Estado |
|---|---|---|
| [`test_baseline.json`](test_baseline.json) | Métricas de la línea base (YOLOv8n COCO) en la partición de prueba | ✅ medido (2026-12-16) |
| [`test_finetuned.json`](test_finetuned.json) | Métricas del modelo ajustado en la misma partición de prueba | ✅ medido (2026-12-16) |
| [`tabla_errores.md`](tabla_errores.md) | Errores corregidos y persistentes, con su causa probable | ✅ |
| [`costo.md`](costo.md) | Tamaño del modelo, latencia de inferencia, tiempo y memoria de entrenamiento | ✅ parcial (ver nota) |
| `curvas/` y `run_info.json` | Curvas de entrenamiento (`results.png`, `results.csv`), matriz de confusión, curva PR, mejor época y métricas de **validación** | ⏳ no se guardaron en la ejecución del 16/12 |

## Protocolo de evaluación

1. Los hiperparámetros se fijaron **antes** de entrenar (CP2) y no se cambiaron después de ver la prueba.
2. Ultralytics eligió el checkpoint `best.pt` con la métrica de **validación** (lotes 2 y 3), no con la prueba.
3. La partición de **prueba** (lotes 5 y 14: 212 imágenes, 483 objetos) se evaluó **una sola vez** por modelo, con la misma función (`evaluate_on_split`) para la línea base y el modelo ajustado.

## Nota sobre las evidencias faltantes

La ejecución del 16/12 se hizo con una versión anterior del notebook que no copiaba `runs/` al repositorio, y la sesión de Colab ya se cerró. El notebook actual ([`notebooks/costa_limpia_colab.ipynb`](../../notebooks/costa_limpia_colab.ipynb), paso 6b) guarda automáticamente en esta carpeta las curvas, las métricas de validación, el tiempo de entrenamiento, la memoria de GPU y la latencia en T4. Si se vuelve a ejecutar con la misma configuración y semilla, también permitirá **medir la variación entre ejecuciones**, que hoy no está medida.
