"""Aplicación de demostración (CP4): foto → YOLOv8 → RAG → reporte preliminar.

Ejecutar desde la raíz del repositorio::

    python app/app.py
"""
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import gradio as gr  # noqa: E402

from project import config  # noqa: E402
from rag_agent.agent import run_agent  # noqa: E402
from rag_agent.schemas import DetectionSummary, InspectionInput  # noqa: E402
from vision_models.inference import (COCO_WASTE_LABELS, detect, filter_labels,  # noqa: E402
                                     summarize_detections)


OPERATIVE_DB = config.DATA_DIR / "operativa" / "inspecciones.csv"
DB_FIELDS = ["id", "registrado", "fecha", "sector", "escenario", "modelo", "total", "por_clase",
             "confianza_media", "cobertura_pct", "citas", "modo_llm", "recuperacion", "latencia_total_ms"]


def save_record(row: dict, path: Path = OPERATIVE_DB) -> str:
    """Guarda una inspección en la base operativa (CSV, ignorada por git).

    Parameters
    ----------
    row : dict
        Registro con las columnas de ``DB_FIELDS`` (sin ``id`` ni ``registrado``).
    path : pathlib.Path, optional
        Archivo CSV de la base operativa.

    Returns
    -------
    str
        Identificador asignado (``INS-AAAAMMDD-HHMMSS``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    record = {"id": now.strftime("INS-%Y%m%d-%H%M%S"), "registrado": now.isoformat(timespec="seconds"), **row}
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DB_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(record)
    return record["id"]


def process(image, fecha, sector, escenario, observaciones, conf, use_llm):
    """Ejecuta el flujo completo para una fotografía.

    Fases: (1) preprocesamiento e inferencia YOLOv8, (2) posprocesamiento y
    resumen, (3) agente RAG + LLM, (4) registro en la base operativa.

    Parameters
    ----------
    image : numpy.ndarray
        Fotografía cargada por el usuario.
    fecha, sector, escenario, observaciones : str
        Datos del inspector.
    conf : float
        Umbral de confianza del detector.
    use_llm : bool
        Usar el LLM si está disponible.

    Returns
    -------
    tuple
        Imagen anotada, resumen JSON, reporte Markdown y texto de modo, alertas y tiempos.
    """
    if image is None:
        return None, {}, "Cargue una fotografía.", ""
    # --- Fase 1: inferencia (Ultralytics redimensiona a 640 px y normaliza internamente) ---
    t0 = time.perf_counter()
    fine_tuned = config.YOLO_WEIGHTS.exists()
    detections, annotated, size = detect(image, weights=str(config.YOLO_WEIGHTS) if fine_tuned else "",
                                         conf=conf)
    # --- Fase 2: posprocesamiento (sin pesos ajustados se filtran clases COCO ajenas a residuos) ---
    detections = filter_labels(detections, None if fine_tuned else COCO_WASTE_LABELS)
    summary = DetectionSummary(**summarize_detections(detections, size))
    detect_ms = round((time.perf_counter() - t0) * 1000, 1)
    # --- Fase 3: agente (seguridad → RAG → LLM o plantilla) ---
    inspection = InspectionInput(fecha=fecha, sector=sector or "Sector no especificado",
                                 escenario=escenario, observaciones=observaciones)
    report = run_agent(summary, inspection, use_llm=use_llm)
    # --- Fase 4: registro en la base operativa ---
    total_ms = round(detect_ms + report.latencia_ms.get("total_agente", 0.0), 1)
    record_id = save_record({
        "fecha": inspection.fecha, "sector": inspection.sector, "escenario": inspection.escenario,
        "modelo": "ft-v1" if fine_tuned else "baseline-coco", "total": summary.total,
        "por_clase": summary.por_clase, "confianza_media": summary.confianza_media,
        "cobertura_pct": summary.cobertura_pct, "citas": " ".join(report.citas),
        "modo_llm": report.modo_llm, "recuperacion": report.recuperacion, "latencia_total_ms": total_ms})
    alerts = "\n".join(f"- {a}" for a in report.alertas) or "Sin alertas."
    timing = (f"Tiempos: detección {detect_ms} ms · recuperación {report.latencia_ms.get('recuperacion')} ms · "
              f"generación {report.latencia_ms.get('generacion')} ms · total {total_ms} ms")
    status = (f"Registro: {record_id} · Modelo: {'ajustado (ft-v1)' if fine_tuned else 'línea base COCO'} · "
              f"Modo: {report.modo_llm} · RAG: {report.recuperacion}\n{timing}\n{alerts}")
    return annotated, summary.model_dump(), report.markdown, status


with gr.Blocks(title="Costa Limpia AI") as demo:
    gr.Markdown("# Costa Limpia AI\nDetección de residuos sólidos en zonas costeras pesqueras con YOLOv8 + RAG.\n"
                "Prototipo académico (UPeU). El reporte es preliminar y requiere validación humana.")
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(label="Fotografía (JPG/PNG)", type="numpy")
            fecha_in = gr.Textbox(label="Fecha (AAAA-MM-DD)")
            sector_in = gr.Textbox(label="Sector / ubicación")
            escenario_in = gr.Radio(["litoral", "muelle", "agua"], value="muelle", label="Escenario")
            obs_in = gr.Textbox(label="Observaciones", lines=3)
            conf_in = gr.Slider(0.05, 0.9, value=config.YOLO_CONF, step=0.05, label="Umbral de confianza")
            llm_in = gr.Checkbox(value=True, label="Usar LLM (si está configurado en .env)")
            run_btn = gr.Button("Analizar", variant="primary")
        with gr.Column():
            image_out = gr.Image(label="Detecciones")
            summary_out = gr.JSON(label="Resumen")
            alerts_out = gr.Textbox(label="Registro, modo, tiempos y alertas", lines=6)
    report_out = gr.Markdown()
    run_btn.click(process, [image_in, fecha_in, sector_in, escenario_in, obs_in, conf_in, llm_in],
                  [image_out, summary_out, report_out, alerts_out])

if __name__ == "__main__":
    # En Colab: GRADIO_SHARE=1 crea un enlace público temporal.
    demo.launch(share=os.getenv("GRADIO_SHARE") == "1")
