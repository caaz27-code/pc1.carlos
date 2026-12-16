"""Aplicación de demostración (CP4): foto → YOLOv8 → RAG → reporte preliminar.

Ejecutar desde la raíz del repositorio::

    python app/app.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import gradio as gr  # noqa: E402

from project import config  # noqa: E402
from rag_agent.agent import run_agent  # noqa: E402
from rag_agent.schemas import DetectionSummary, InspectionInput  # noqa: E402
from vision_models.inference import (COCO_WASTE_LABELS, detect, filter_labels,  # noqa: E402
                                     summarize_detections)


def process(image, fecha, sector, escenario, observaciones, conf, use_llm):
    """Ejecuta el flujo completo para una fotografía.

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
        Imagen anotada, resumen JSON, reporte Markdown y alertas.
    """
    if image is None:
        return None, {}, "Cargue una fotografía.", ""
    fine_tuned = config.YOLO_WEIGHTS.exists()
    detections, annotated, size = detect(image, weights=str(config.YOLO_WEIGHTS) if fine_tuned else "",
                                         conf=conf)
    # Sin pesos ajustados se usa la línea base COCO: se descartan personas, botes, aves, etc.
    detections = filter_labels(detections, None if fine_tuned else COCO_WASTE_LABELS)
    summary = DetectionSummary(**summarize_detections(detections, size))
    inspection = InspectionInput(fecha=fecha, sector=sector or "Sector no especificado",
                                 escenario=escenario, observaciones=observaciones)
    report = run_agent(summary, inspection, use_llm=use_llm)
    alerts = "\n".join(f"- {a}" for a in report.alertas) or "Sin alertas."
    return annotated, summary.model_dump(), report.markdown, f"Modo: {report.modo_llm}\n{alerts}"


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
            alerts_out = gr.Textbox(label="Modo y alertas", lines=4)
    report_out = gr.Markdown()
    run_btn.click(process, [image_in, fecha_in, sector_in, escenario_in, obs_in, conf_in, llm_in],
                  [image_out, summary_out, report_out, alerts_out])

if __name__ == "__main__":
    # En Colab: GRADIO_SHARE=1 crea un enlace público temporal.
    demo.launch(share=os.getenv("GRADIO_SHARE") == "1")
