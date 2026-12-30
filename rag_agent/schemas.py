"""Esquemas Pydantic v2 para validar entradas, herramientas y salidas del agente."""
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class InspectionInput(BaseModel):
    """Datos que el inspector ingresa junto con la fotografía."""

    fecha: str = Field(default="", description="Fecha de la toma (AAAA-MM-DD)")
    sector: str = Field(default="Sector no especificado", max_length=120,
                        description="Ubicación o sector del desembarcadero")
    escenario: str = Field(default="muelle", description="litoral, muelle o agua")
    observaciones: str = Field(default="", max_length=1000, description="Notas libres del inspector")

    @field_validator("escenario", mode="before")
    @classmethod
    def normalize_scenario(cls, value) -> str:
        """Normaliza el escenario a ``litoral``, ``muelle`` o ``agua``."""
        text = str(value or "muelle").strip().lower()
        if text.startswith(("playa", "litoral", "orilla")):
            return "litoral"
        if text.startswith(("agua", "mar", "superficie")):
            return "agua"
        return "muelle"


class DetectionSummary(BaseModel):
    """Resumen de las detecciones de YOLOv8 (ver ``vision_models.inference``)."""

    total: int = Field(ge=0)
    por_clase: Dict[str, int] = Field(default_factory=dict)
    confianza_media: float = Field(default=0.0, ge=0.0, le=1.0)
    cobertura_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    baja_confianza: int = Field(default=0, ge=0)


class NormativeChunk(BaseModel):
    """Fragmento del corpus normativo recuperado por el RAG.

    Los metadatos (``tipo``, ``fuente``, ``fecha_version``, ``vigencia``) son
    opcionales para que un corpus antiguo siga cargando; ``n_palabras`` y otros
    campos extra del JSONL se ignoran.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    document: str
    section: str
    text: str
    tipo: str = ""
    fuente: str = ""
    fecha_version: str = ""
    vigencia: str = ""
    score: float = 0.0

    @property
    def citation(self) -> str:
        """Cita corta para el reporte, p. ej. ``[II-2.1-dl1278]``."""
        return f"[{self.id}]"


class SecurityScanResult(BaseModel):
    """Resultado del análisis de inyección de prompts."""

    is_safe: bool
    risk_level: str
    detected_patterns: List[str] = Field(default_factory=list)
    sanitized_text: str


class InspectionReport(BaseModel):
    """Reporte preliminar que se entrega al usuario."""

    markdown: str
    citas: List[str] = Field(default_factory=list)
    alertas: List[str] = Field(default_factory=list)
    modo_llm: str
    requiere_validacion_humana: bool = True
    traza: List[Dict[str, str]] = Field(default_factory=list)
    latencia_ms: Dict[str, float] = Field(default_factory=dict)
    recuperacion: str = "bm25"
    error: Optional[str] = None
