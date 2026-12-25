# Ficha de riesgos, limitaciones y uso responsable

**Sistema:** Costa Limpia AI, YOLOv8n ajustado + agente RAG con Qwen2.5-1.5B-Instruct.
**Uso previsto:** apoyar a personal técnico en el **primer registro** de residuos sólidos **visibles** en fotografías de zonas costeras de influencia pesquera, con un **reporte preliminar** que siempre revisa una persona.
**Usos no previstos:** determinar infracciones, sanciones o responsabilidades; medir toxicidad, peso o volumen; reemplazar una inspección de campo o un peritaje; usarse como prueba en un procedimiento administrativo o judicial sin revisión profesional.

## 1. Riesgos del modelo de visión

| Riesgo | Evidencia | Mitigación |
|---|---|---|
| No detecta redes, cabos ni neumáticos | AP@0.5 de `red_cabo_pesca` = 0; TACO no tiene neumáticos ni madera | Alerta en el reporte; sumar SeaClear y fotos locales anotadas |
| Bajo rendimiento en agua con residuos densos | `agua_31`: 0 detecciones (cambio de dominio) | Alerta "posible falso negativo" cuando no hay detecciones; validación humana |
| Confusión entre clases (botella ↔ bolsa) | `agua_32` | Reportar también el total de residuos (AP@0.5 sin clase = 0.433, más confiable que el tipo) |
| Subconteo en escenas densas u ocluidas | mAP@0.5 = 0.156 | Alerta cuando hay ≥ 30 objetos; el conteo se presenta como mínimo observado |
| Sesgo geográfico de los datos | TACO se tomó mayormente fuera del Perú | Prueba de dominio con fotos locales (E03) |

## 2. Riesgos de la capa generativa (RAG + LLM)

| Riesgo | Mitigación implementada | Cómo se mide |
|---|---|---|
| Normas inventadas (alucinación) | El LLM solo recibe fragmentos recuperados; regla "usa solo los fragmentos"; citas con identificador; temperatura 0.2 | Fidelidad de citas en `eval/app_eval.py` |
| Cambiar los conteos del detector | Regla "copia exactamente los conteos"; tabla de conteos fuera del LLM | Fidelidad de conteos |
| Inyección de prompts en las observaciones | Detección y neutralización (`rag_agent/security.py`), delimitadores `<untrusted_input>` | `eval/security_tests.py` (7/7 ataques, 0/3 falsos positivos) y casos de ataque en `app_eval` |
| Normativa desactualizada | Corpus con fecha; verificación en *El Peruano*/SPIJ antes del Final | Lista de verificación del Final |
| Sobreconfianza del usuario | Aviso obligatorio de validación humana en el 100 % de los reportes; tono "preliminar" | Aviso de validación (100 %) |

## 3. Privacidad y datos

- Las fotos pueden mostrar **rostros, placas o embarcaciones identificables**: difuminarlas antes de publicarlas.
- La base operativa (`data/operativa/inspecciones.csv`) guarda fecha, sector, conteos y citas; **no guarda la imagen ni datos personales**, y está excluida de git.
- El LLM corre **localmente** (Ollama): las fotos y las observaciones no se envían a servicios externos.

## 4. Costo de operación

| Componente | Costo | Nota |
|---|---|---|
| Inferencia YOLOv8n | 0 | CPU o GPU propia; también corre en Colab gratuito |
| LLM Qwen2.5-1.5B (Ollama) | 0 por consulta | Requiere unos 2 GB de RAM o VRAM |
| Embeddings multilingual-e5-small | 0 | Corre en CPU |
| Alojamiento | 0 en Colab o en una PC local | Un servidor permanente tendría costo (fuera del alcance) |

Las latencias medidas están en `results/app_eval_llm.json` (notebook CP4).

## 5. Cuidados de uso

1. Revisar siempre la imagen anotada antes de leer el reporte.
2. Tratar los conteos como **mínimos observados**, no como totales.
3. Verificar cada norma citada antes de usarla en un documento oficial.
4. No usar la herramienta en escenarios para los que no fue evaluada (ríos, rellenos sanitarios, interiores).
