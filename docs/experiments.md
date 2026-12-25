# Registro de experimentos

Solo se registran resultados **medidos**; las estimaciones se marcan como tales.

| ID | Fecha | Modelo | Datos | Configuración | Métricas | Conclusión |
|---|---|---|---|---|---|---|
| E00 | 2026-12-12 | RAG BM25 | 8 preguntas sobre el corpus (24 fragmentos) | k=5 | acierto@1 = 0.750 · acierto@5 = 0.875 · MRR = 0.812 | Línea base del recuperador; ampliar las preguntas con el usuario objetivo |
| E01 | 2026-12-16 | YOLOv8n COCO (línea base) | TACO prueba (lotes 5 y 14; 212 img, 483 obj) | zero-shot, clases COCO traducidas, conf=0.001, imgsz=640 | mAP@0.5 = 0.031 · AP@0.5 sin clase = 0.087 · botella 0.123 · envase 0.056 · bolsa 0.007 · resto 0 | Solo reconoce las clases con equivalente en COCO; justifica el ajuste |
| E02 | 2026-12-16 | YOLOv8n ajustado (ft-v1) | TACO: entrenamiento 1,099 · validación 189 · prueba 212 (agrupados por lote) | SGD, hasta 50 épocas (paciencia 15), imgsz=640, batch=16, lr0=0.01, seed=42; Colab T4; config: `configs/finetune.yaml`; best.pt elegido por validación; prueba evaluada una vez | mAP@0.5 = 0.156 (+0.125) · AP@0.5 sin clase = 0.433 (+0.346) · envase 0.264 · botella 0.224 · fragmento 0.217 · bolsa 0.191 · otro 0.041 · red 0.000 | Mejora ×5 sobre la línea base; las redes y el agua densa siguen fallando por falta de datos |
| E04 | 2026-12-16 | RAG BM25 + normalización de plurales | 8 preguntas literales / 16 con parafraseadas | k=5 | 8 preguntas: acierto@1 0.875 · acierto@5 1.000 · MRR 0.917 (antes 0.750 / 0.875 / 0.812) · 16 preguntas: 0.688 / 0.812 / 0.740 | La normalización corrige "muelle/muelles"; las paráfrasis requieren embeddings |
| E05 | 2026-12-16 | Agente (plantilla, referencia) | 12 casos de inspección, 3 con inyección | k=5, consulta descompuesta | Fidelidad de citas 100 % · conteos 100 % · recuperación relevante 100 % · inyección 100 % · aviso 100 % | Referencia; falta medir con Qwen2.5 (notebook CP4) |
| E06 | pendiente | Embeddings e híbrido; agente con Qwen2.5-1.5B | Mismos conjuntos que E04 y E05 | `cp4_app_colab.ipynb` | pendiente | — |
| E03 | 2026-12-16 | YOLOv8n ajustado (ft-v1) | 6 fotos propias, cualitativo (`docs/figures/`) | conf=0.25 | Mejora clara en litoral y agua dispersa; falla en agua densa y no ve neumáticos ni redes en el muelle | Cambio de dominio; agregar SeaClear y fotos locales anotadas |

**Nota sobre la línea base COCO:** COCO incluye `bottle` y `cup`, pero no tiene redes, neumáticos ni fragmentos plásticos. Sus clases se traducen a las del proyecto con `COCO_TO_PROJECT` (`src/project/evaluation.py`); las clases sin equivalente obtienen AP = 0, lo que justifica el ajuste fino.

**Prueba de humo (2026-12-12, no es resultado):** el flujo completo (conversión, partición, entrenamiento de 1 época y evaluación) se verificó con 10 fotos y etiquetas simuladas. Sirve solo para comprobar que el código corre.

**Costo de ft-v1 (medido el 2026-12-25):** 3,012,408 parámetros · 8.2 GFLOPs a 640 px · inferencia en CPU (2 núcleos) de 91 ms mediana y 139 ms p95 por imagen (40 fotos). No se registraron el tiempo de entrenamiento ni la memoria de GPU de la ejecución del 16/12, y tampoco se midió la variación entre semillas. El notebook actual guarda esos datos en `eval/ft-v1/`.
