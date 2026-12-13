# Registro de experimentos

Solo se registran resultados **medidos**; las estimaciones se marcan como tales.

| ID | Fecha | Modelo | Datos | Configuración | Métricas | Conclusión |
|---|---|---|---|---|---|---|
| E00 | 2026-12-12 | RAG BM25 | 8 preguntas sobre el corpus (24 fragmentos) | k=5 | acierto@1 = 0.750 · acierto@5 = 0.875 · MRR = 0.812 | Línea base del recuperador; ampliar las preguntas con el usuario objetivo |
| E01 | pendiente | YOLOv8n COCO (línea base) | TACO prueba (lotes 5 y 14; 212 img, 483 obj) | zero-shot, clases COCO traducidas, conf=0.001, imgsz=640 | AP@0.5 por clase, mAP@0.5, AP@0.5 sin distinguir clase: pendiente (notebook CP2) | — |
| E02 | pendiente | YOLOv8n ajustado | entrenamiento/validación agrupados | SGD, epochs=50, imgsz=640, batch=16, lr0=0.01, seed=42 | pendiente | — |
| E03 | pendiente | YOLOv8n ajustado | fotos locales (prueba de dominio) | igual que E02 | pendiente | — |

**Nota sobre la línea base COCO:** COCO incluye `bottle` y `cup`, pero no tiene redes, neumáticos ni fragmentos plásticos. Sus clases se traducen a las del proyecto con `COCO_TO_PROJECT` (`src/project/evaluation.py`); las clases sin equivalente obtienen AP = 0, lo que justifica el ajuste fino.

**Prueba de humo (2026-12-12, no es resultado):** el flujo completo (conversión, partición, entrenamiento de 1 época y evaluación) se verificó con 10 fotos y etiquetas simuladas. Sirve solo para comprobar que el código corre.
