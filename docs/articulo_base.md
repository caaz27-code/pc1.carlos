# Artículo científico base

**Referencia:** Rehman, F., Rehman, M., Anjum, M., & Hussain, A. (2025). *Optimized YOLOV8: An efficient underwater litter detection using deep learning.* Ain Shams Engineering Journal, 16(1), 103227. https://doi.org/10.1016/j.asej.2024.103227

**Estado:** pendiente de validación del profesor (CP1). Es el mismo artículo de la presentación del 20/12.

## Por qué este artículo

- Aplica **YOLOv8** a la detección de residuos en medio acuático, el mismo escenario "agua" de nuestro proyecto.
- Usa un modelo preentrenado con pesos públicos (Ultralytics), lo que permite reproducir el método con recursos de Colab.
- Mide el desempeño con métricas de detección estándar (precisión, exhaustividad, mAP), las mismas que usaremos para comparar la línea base con el modelo ajustado.

## Qué usaremos o adaptaremos

| Componente del artículo | Uso en el proyecto |
|---|---|
| Detector YOLOv8 preentrenado | YOLOv8n (versión *nano*) ajustado a 8 clases de residuos costeros |
| Ajuste fino sobre imágenes de residuos | Ajuste sobre TACO + SeaClear, con fotos locales como prueba de dominio |
| Evaluación con mAP@0.5 | Misma métrica, sobre una partición agrupada sin fuga |
| *(no incluido en el artículo)* | Capa RAG + LLM que convierte las detecciones en un reporte con citas normativas |

## Para completar tras la lectura (presentación del 20/12)

- [ ] Dataset, número de imágenes y clases que usan los autores.
- [ ] Modificaciones concretas que proponen sobre YOLOv8 ("optimized").
- [ ] Hiperparámetros, hardware y resultados reportados (mAP, precisión, recall, FPS).
- [ ] Limitaciones declaradas y condiciones para reproducirlo.
- [ ] Diferencias de escala y de datos respecto a nuestro proyecto.
