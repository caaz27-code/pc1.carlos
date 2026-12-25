# Costo computacional (ft-v1)

| Recurso | Valor | Cómo se obtuvo |
|---|---|---|
| Parámetros del modelo (8 clases) | **3,012,408** | Medido: `DetectionModel("yolov8n.yaml", nc=8)` con Ultralytics 8.4 |
| Operaciones por imagen | **8.2 GFLOPs** a 640 px | Medido con `ultralytics.utils.torch_utils.get_flops` |
| Tamaño del archivo de pesos | ≈ 6.5 MB (`best.pt`) | Medido en un archivo de la misma arquitectura y número de clases |
| Inferencia en CPU (2 núcleos) | **91 ms** mediana · 139 ms p95 por imagen (preprocesamiento + inferencia + NMS) | Medido sobre 40 fotos de `data/sample/fotos_prueba/`, imgsz=640, misma arquitectura |
| Inferencia en GPU T4 | ⏳ pendiente | El paso 6b del notebook la mide y la guarda en `run_info.json` |
| Tiempo de entrenamiento | ⏳ no registrado en la ejecución del 16/12 | El paso 5 del notebook ahora mide el tiempo total |
| Memoria de GPU (pico) | ⏳ no registrada | El paso 5 del notebook ahora registra `torch.cuda.max_memory_reserved()` |
| Costo económico | US$ 0 | Google Colab gratuito (T4); inferencia local |

El tamaño del modelo y la latencia en CPU no dependen de los pesos entrenados, sino de la arquitectura (YOLOv8n) y del número de clases (8). Por eso pudieron medirse fuera de Colab. Con 91 ms por foto, la app puede correr en una laptop sin GPU.
