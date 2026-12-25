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
| 2026-12-13 | Incluir 31 fotos propias en `data/sample/fotos_prueba/` (≤ 1280 px) y excluir 5 con textos o logos de terceros | No versionar ninguna foto | Sirven como evidencia y prueba cualitativa; pesan 3.8 MB en total |
| 2026-12-12 | Modo de respaldo con plantilla si no hay LLM | Fallar sin LLM | La demo y la CI funcionan sin servidor LLM |
| 2026-12-16 | RAG híbrido: BM25 + embeddings `multilingual-e5-small` con fusión RRF | Solo BM25; solo embeddings | BM25 acierta en números de norma y los embeddings en paráfrasis; RRF no necesita calibrar puntajes |
| 2026-12-16 | Base vectorial en NumPy (búsqueda exacta) en vez de FAISS | FAISS, Chroma | 24 fragmentos: la búsqueda exacta tarda < 1 ms y no agrega dependencias |
| 2026-12-16 | Consulta descompuesta (contexto + manejo) | Consulta única | Con una sola consulta, los términos de gestión desplazaban al fragmento del escenario (caso muelle con botellas) |
| 2026-12-16 | Normalización de plurales en BM25 | Sin normalizar; *stemmer* completo (Snowball) | "muelle" no coincidía con "muelles"; la regla simple mejoró el MRR de 0.812 a 0.917 sin dependencias |
| 2026-12-16 | Base operativa en CSV local, sin imágenes ni datos personales | Base de datos SQL; guardar imágenes | Suficiente para el prototipo y respeta la privacidad |
| 2026-12-19 | Agregar 26 fotos propias más (total 57, 7.1 MB) y excluir 3 de la segunda tanda: 2 con logo o marca de agua de terceros y 1 con rótulos tipo evidencia | Subir las 29 | Evitar material con derechos de terceros o de casos en un repositorio público |
| 2026-12-25 | Hiperparámetros en un archivo único `configs/finetune.yaml` que lee `finetune.py` | Valores escritos en el código | La configuración de cada ejecución queda versionada y no puede diferir del código |
| 2026-12-25 | Elegir el checkpoint por validación y evaluar la prueba una sola vez | Revisar la prueba para ajustar | Evita sobreajustar a la prueba; es la condición de la guía para el CP3 |
| 2026-12-25 | Medir el costo de inferencia en CPU con la misma arquitectura (sin GPU) | Esperar a otra sesión de Colab | El tamaño y la latencia dependen de la arquitectura y del número de clases, no de los pesos |
