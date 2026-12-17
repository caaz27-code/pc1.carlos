# Registro de experimentos

Solo se registran resultados **medidos**; las estimaciones se marcan como tales.

| ID | Fecha | Modelo | Datos | Configuración | Métricas | Conclusión |
|---|---|---|---|---|---|---|
| E00 | 2026-12-12 | RAG BM25 | 8 preguntas sobre el corpus (24 fragmentos) | k=5 | acierto@1 = 0.750 · acierto@5 = 0.875 · MRR = 0.812 | Línea base del recuperador; ampliar las preguntas con el usuario objetivo |
| E01 | 2026-12-16 | YOLOv8n COCO (línea base) | TACO prueba (lotes 5 y 14; 212 img, 483 obj) | zero-shot, clases COCO traducidas, conf=0.001, imgsz=640 | mAP@0.5 = 0.031 · AP@0.5 sin clase = 0.087 · botella 0.123 · envase 0.056 · bolsa 0.007 · resto 0 | Solo reconoce las clases con equivalente en COCO; justifica el ajuste |
| E02 | 2026-12-16 | YOLOv8n ajustado (ft-v1) | TACO: entrenamiento 1,099 · validación 189 · prueba 212 (agrupados por lote) | SGD, hasta 50 épocas (paciencia 15), imgsz=640, batch=16, lr0=0.01, seed=42; Colab T4 | mAP@0.5 = 0.156 (+0.125) · AP@0.5 sin clase = 0.433 (+0.346) · envase 0.264 · botella 0.224 · fragmento 0.217 · bolsa 0.191 · otro 0.041 · red 0.000 | Mejora ×5 sobre la línea base; las redes y el agua densa siguen fallando por falta de datos |
| E03 | 2026-12-16 | YOLOv8n ajustado (ft-v1) | 6 fotos propias, cualitativo (`docs/figures/`) | conf=0.25 | Mejora clara en litoral y agua dispersa; falla en agua densa y no ve neumáticos ni redes en el muelle | Cambio de dominio; agregar SeaClear y fotos locales anotadas |

**Nota sobre la línea base COCO:** COCO incluye `bottle` y `cup`, pero no tiene redes, neumáticos ni fragmentos plásticos. Sus clases se traducen a las del proyecto con `COCO_TO_PROJECT` (`src/project/evaluation.py`); las clases sin equivalente obtienen AP = 0, lo que justifica el ajuste fino.

**Prueba de humo (2026-12-12, no es resultado):** el flujo completo (conversión, partición, entrenamiento de 1 época y evaluación) se verificó con 10 fotos y etiquetas simuladas. Sirve solo para comprobar que el código corre.
