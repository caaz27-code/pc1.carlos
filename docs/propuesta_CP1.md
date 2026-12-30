# Propuesta del proyecto (CP1)

## 1. Problema y evidencia inicial

En zonas costeras vinculadas con la pesca se acumulan residuos sólidos visibles: envases, bolsas, botellas, fragmentos de plástico, redes y cabos en desuso, neumáticos y madera. El compendio del grupo distingue tres escenarios con dinámicas propias (ver `docs/references/catalogo_residuos_normativa.md`):

- **Litoral:** depósito en la franja intermareal y fragmentación hacia microplásticos.
- **Muelles:** retención en pilotes, espigones y esquinas con poca renovación de agua.
- **Agua:** plásticos flotantes en frentes de convergencia y en las desembocaduras de ríos.

Hoy el registro es manual: fotografías sin un formato común y reportes redactados caso por caso. Esto consume tiempo técnico y genera registros heterogéneos.

**Evidencia inicial:** observación de fotografías de prensa e instituciones sobre playas y muelles del Perú (referencia visual, no redistribuible) y el compendio normativo. *Pendiente:* entrevista breve con un responsable ambiental de un desembarcadero.

## 2. Cliente y usuarios

- **Cliente de diseño:** unidad o responsable de gestión ambiental de un desembarcadero pesquero (ficticio, salvo que se consiga un usuario real).
- **Usuarios:** inspectores ambientales, administradores de desembarcaderos y personal técnico que elabora reportes.

## 3. Solución y alcance

```
Foto + fecha + sector + escenario + observaciones
        │
        ▼
YOLOv8n ajustado ──► conteo por clase, confianza, cobertura
        │
        ▼
Agente: guardrails → RAG BM25 (corpus normativo) → LLM Qwen2.5-1.5B-Instruct
        │
        ▼
Imagen anotada + reporte preliminar con citas + alertas + validación humana
```

**Dentro del alcance:** detección y conteo de 8 clases, reporte preliminar con citas, demo en Gradio.
**Fuera del alcance:** análisis químicos, toxicidad, daño ecológico, determinación de infracciones o sanciones, valorización económica y sustitución del criterio profesional.

## 4. Modelo preentrenado y LLM

| Componente | Nombre / versión | Origen de los pesos | Licencia | Tarea original |
|---|---|---|---|---|
| Detector | YOLOv8n (~3.2 M parámetros) | Ultralytics (`yolov8n.pt`, COCO) | AGPL-3.0 | Detección de 80 clases COCO |
| LLM | Qwen2.5-1.5B-Instruct | Hugging Face / Ollama | Apache-2.0 | Generación de texto instruccional |

El artículo base usa YOLOv8, así que la correspondencia metodológica es directa; usamos la variante *nano* por los recursos disponibles.

## 5. Viabilidad técnica

| Aspecto | Estimación |
|---|---|
| Entorno | Google Colab (GPU T4, 16 GB) |
| Parámetros entrenados | Todos los de YOLOv8n (~3.2 M) |
| Memoria GPU | < 4 GB con `imgsz=640`, `batch=16` (estimado) |
| Tiempo | ~1–2 h para 50 épocas con unos miles de imágenes (estimado, a confirmar en CP2) |
| Plan alternativo | Reducir `imgsz` o `batch`, usar un subconjunto de datos o congelar el *backbone* (`freeze=10`) |
| LLM | Inferencia local con Ollama (CPU) o API gratuita; sin ajuste del LLM |

## 6. Plan de adaptación y evaluación

- **Línea base:** YOLOv8n COCO sin ajuste (zero-shot), evaluado en la misma partición de prueba.
- **Ajuste:** ajuste fino completo de YOLOv8n sobre las 8 clases.
- **Métricas:** mAP@0.5, mAP@0.5:0.95, precisión, exhaustividad y F1 por clase; para el RAG, acierto@k, MRR y fidelidad de citas.
- **Riesgos:** cambio de dominio (datasets extranjeros frente a muelles peruanos), clases desbalanceadas, oclusiones, alucinaciones del LLM e inyección de prompts.

## 7. Cronograma y responsabilidades

| Entrega | Fecha | Responsable |
|---|---|---|
| CP1 | 04/12 | Carlos Alfonso Arroyo Zuniga |
| CP2 | 11/12 | Carlos Alfonso Arroyo Zuniga |
| Presentación del artículo | 20/12 | todos |
| CP3 | 25/12 | _por completar_ |
| CP4 | 01/01 | _por completar_ |
| Final | 09/01 | todos |
