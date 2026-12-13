"""Configuración central leída de variables de entorno (archivo ``.env``).

Fase 0 del pipeline: todas las rutas y parámetros compartidos viven aquí para
que los demás módulos no dependan de valores escritos a mano.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_env(path: Path = ROOT / ".env") -> None:
    """Carga un archivo ``.env`` simple sin dependencias externas.

    Parameters
    ----------
    path : pathlib.Path, optional
        Ruta al archivo ``.env``. Si no existe, no hace nada.

    Notes
    -----
    Las variables ya definidas en el entorno tienen prioridad sobre el archivo.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_env()

# --- Capa generativa (LLM) ---------------------------------------------------
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b-instruct")

# --- Visión computacional ----------------------------------------------------
YOLO_WEIGHTS = Path(os.getenv("YOLO_WEIGHTS", str(ROOT / "models" / "yolov8n_residuos_best.pt")))
YOLO_BASE_WEIGHTS = os.getenv("YOLO_BASE_WEIGHTS", "yolov8n.pt")
YOLO_CONF = float(os.getenv("YOLO_CONF", "0.25"))

# --- Datos -------------------------------------------------------------------
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CORPUS_PATH = DATA_DIR / "corpus" / "normativa_residuos.jsonl"
SAMPLE_DIR = DATA_DIR / "sample"
SEED = 42
