"""Agente que convierte detecciones YOLOv8 en un reporte ambiental preliminar.

Flujo
-----
1. Validar y sanear las entradas del inspector (seguridad).
2. Construir la consulta y recuperar normativa (RAG).
3. Redactar el reporte con el LLM, o con una plantilla si no hay LLM.
4. Adjuntar citas, alertas y la marca de validación humana obligatoria.
"""
import time
from datetime import date

from . import llm_client
from .schemas import DetectionSummary, InspectionInput, InspectionReport
from .security import scan_for_prompt_injection, wrap_untrusted
from .tools import ABSTENTION_MESSAGE, quality_alerts, retrieve_context, retriever_mode

DISCLAIMER = ("Reporte PRELIMINAR generado con apoyo de IA. No determina infracciones, sanciones "
              "ni daño ambiental y requiere validación de un profesional responsable.")


def _format_counts(summary: DetectionSummary) -> str:
    if not summary.total:
        return "- Sin detecciones."
    return "\n".join(f"- {c.replace('_', ' ')}: {n}" for c, n in summary.por_clase.items())


def build_prompt(summary: DetectionSummary, inspection: InspectionInput, chunks) -> str:
    """Arma el prompt del LLM con datos delimitados y contexto citado.

    Parameters
    ----------
    summary : DetectionSummary
        Conteos del detector.
    inspection : InspectionInput
        Datos del inspector.
    chunks : list of NormativeChunk
        Fragmentos recuperados.

    Returns
    -------
    str
        Prompt de usuario.
    """
    context = "\n".join(f"{c.citation} {c.section}: {c.text}" for c in chunks)
    return (
        f"Detecciones (total {summary.total}, confianza media {summary.confianza_media}, "
        f"cobertura {summary.cobertura_pct}% de la imagen):\n{_format_counts(summary)}\n\n"
        f"Escenario: {inspection.escenario}. Fecha: {inspection.fecha or 'no indicada'}.\n"
        f"{wrap_untrusted('sector', inspection.sector)}\n"
        f"{wrap_untrusted('observaciones', inspection.observaciones)}\n\n"
        f"Fragmentos normativos:\n{context}\n\n"
        "Redacta en Markdown: 1) Resumen de lo observado, 2) Composición por tipo de residuo, "
        "3) Marco normativo aplicable con citas, 4) Recomendaciones de manejo (segregación, "
        "recolección por EO-RS, disposición autorizada), 5) Limitaciones."
    )


def template_report(summary: DetectionSummary, inspection: InspectionInput, chunks) -> str:
    """Reporte determinista usado cuando no hay LLM disponible.

    Parameters
    ----------
    summary : DetectionSummary
        Conteos del detector.
    inspection : InspectionInput
        Datos del inspector.
    chunks : list of NormativeChunk
        Fragmentos recuperados.

    Returns
    -------
    str
        Reporte en Markdown.
    """
    sector = scan_for_prompt_injection(inspection.sector).sanitized_text
    normas = "\n".join(f"- {c.citation} **{c.section}.** {c.text}" for c in chunks) or f"- {ABSTENTION_MESSAGE}"
    return (
        f"## Reporte preliminar de residuos sólidos visibles\n\n"
        f"**Sector:** {sector} · **Escenario:** {inspection.escenario} · "
        f"**Fecha:** {inspection.fecha or date.today().isoformat()}\n\n"
        f"### 1. Resumen\nSe detectaron **{summary.total}** objetos (confianza media "
        f"{summary.confianza_media}; cajas sobre ~{summary.cobertura_pct}% de la imagen).\n\n"
        f"### 2. Composición por tipo\n{_format_counts(summary)}\n\n"
        f"### 3. Marco normativo recuperado\n{normas}\n\n"
        f"### 4. Limitaciones\nConteo basado en una sola fotografía; objetos ocultos, superpuestos o "
        f"muy pequeños pueden no detectarse.\n\n> {DISCLAIMER}"
    )


def run_agent(summary: DetectionSummary, inspection: InspectionInput, use_llm: bool = True,
              k: int = 5) -> InspectionReport:
    """Ejecuta el flujo completo y devuelve el reporte validado.

    Parameters
    ----------
    summary : DetectionSummary
        Conteos del detector.
    inspection : InspectionInput
        Datos del inspector.
    use_llm : bool, optional
        Si es ``False`` o no hay servidor LLM, usa la plantilla determinista.
    k : int, optional
        Número de fragmentos a recuperar.

    Returns
    -------
    InspectionReport
        Reporte con citas, alertas y traza de herramientas.
    """
    trace, latency = [], {}
    t0 = time.perf_counter()
    alerts = quality_alerts(summary)
    for field in ("sector", "observaciones"):
        scan = scan_for_prompt_injection(getattr(inspection, field))
        if not scan.is_safe:
            alerts.append(f"Posible inyección de prompt neutralizada en '{field}': "
                          f"{', '.join(scan.detected_patterns)}.")
    trace.append({"tool": "security_scan", "status": "ok"})
    latency["seguridad"] = round((time.perf_counter() - t0) * 1000, 1)

    t0 = time.perf_counter()
    chunks = retrieve_context(summary, inspection, k=k)
    trace.append({"tool": "query_normativa", "status": f"{len(chunks)} fragmentos ({retriever_mode()})"})
    latency["recuperacion"] = round((time.perf_counter() - t0) * 1000, 1)

    t0 = time.perf_counter()
    mode, error = "offline (plantilla)", None
    markdown = template_report(summary, inspection, chunks)
    if not chunks:
        alerts.append(ABSTENTION_MESSAGE)
        mode = "abstencion (sin normativa pertinente)"
    elif use_llm and llm_client.llm_available():
        try:
            text = llm_client.chat(build_prompt(summary, inspection, chunks))
            markdown = text if DISCLAIMER in text else f"{text}\n\n> {DISCLAIMER}"
            mode = f"llm ({llm_client.config.LLM_MODEL})"
        except Exception as exc:  # noqa: BLE001 - se informa y se usa la plantilla
            error = f"LLM no disponible: {exc}"
    trace.append({"tool": "build_report", "status": mode})
    latency["generacion"] = round((time.perf_counter() - t0) * 1000, 1)
    latency["total_agente"] = round(sum(latency.values()), 1)

    cited = [c.citation for c in chunks if c.citation in markdown]
    return InspectionReport(markdown=markdown, citas=cited, alertas=alerts, modo_llm=mode,
                            traza=trace, latencia_ms=latency, recuperacion=retriever_mode(), error=error)
