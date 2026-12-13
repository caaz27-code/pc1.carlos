# Registro de decisiones

| Fecha | Decisión | Alternativas consideradas | Motivo |
|---|---|---|---|
| 2026-12-04 | Detector YOLOv8n (Ultralytics) | YOLOv8s, RT-DETR | El artículo base usa YOLOv8; *nano* entrena rápido en una T4 de Colab |
| 2026-12-04 | LLM Qwen2.5-1.5B-Instruct | Llama 3.2 3B, API comercial | Licencia Apache-2.0, corre en CPU con Ollama, buen español |
| 2026-12-12 | Taxonomía de 8 clases (`src/project/classes.py`) | Clases originales de TACO (60) | Clases útiles para el inspector y con suficientes ejemplos por clase |
| 2026-12-12 | Partición agrupada por lote de TACO (prueba = lotes 5 y 14, validación = 2 y 3) | Partición aleatoria por imagen | Evita fuga entre fotos parecidas del mismo lote de captura |
| 2026-12-12 | Mapeo explícito de las supercategorías TACO → 8 clases (vidrio en `envase_rigido`; papel y colillas en `otro_residuo`) | Usar las 60 categorías originales | Muchas categorías tienen < 10 objetos; las 8 clases responden a lo que registra el inspector |
| 2026-12-12 | Línea base COCO evaluada traduciendo sus clases a las del proyecto | Evaluar con las 80 clases de COCO | La comparación con el modelo ajustado debe usar las mismas clases, imágenes y métrica |
| 2026-12-12 | Optimizador SGD fijo en el ajuste fino | `optimizer=auto` | Con `auto`, Ultralytics ignora `lr0`; así los hiperparámetros registrados son los usados |
| 2026-12-12 | RAG BM25 sobre el compendio normativo (24 fragmentos) | Embeddings + FAISS | Corpus pequeño; BM25 es la línea base del RAG y no requiere GPU |
| 2026-12-12 | No versionar las fotos de referencia | Subirlas a `data/` | Son fotos de medios, sin licencia de redistribución, y el repo es público |
| 2026-12-12 | Modo de respaldo con plantilla si no hay LLM | Fallar sin LLM | La demo y la CI funcionan sin servidor LLM |
