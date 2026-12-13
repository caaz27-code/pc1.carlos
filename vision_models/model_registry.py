"""Registro de modelos de visión: lee ``models/models_registry.json``.

Los pesos no se versionan; el registro guarda el origen, la licencia, el
SHA-256 y las métricas de cada versión para poder reproducirla.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project import config  # noqa: E402

REGISTRY_PATH = config.ROOT / "models" / "models_registry.json"


def load_registry(path: Path = REGISTRY_PATH) -> list:
    """Carga la lista de modelos registrados.

    Parameters
    ----------
    path : pathlib.Path, optional
        Ruta del JSON de registro.

    Returns
    -------
    list of dict
        Entradas del registro.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))["models"]


def default_model(path: Path = REGISTRY_PATH) -> dict:
    """Devuelve el modelo marcado como ``is_default``.

    Parameters
    ----------
    path : pathlib.Path, optional
        Ruta del JSON de registro.

    Returns
    -------
    dict
        Entrada por defecto, o la primera si ninguna está marcada.
    """
    models = load_registry(path)
    return next((m for m in models if m.get("is_default")), models[0])


def resolve_weights(entry: dict) -> str:
    """Obtiene la ruta local de los pesos o el nombre descargable por Ultralytics.

    Parameters
    ----------
    entry : dict
        Entrada del registro.

    Returns
    -------
    str
        Ruta absoluta si el archivo existe localmente; si no, el ``filename``
        (Ultralytics descarga automáticamente los pesos oficiales como ``yolov8n.pt``).
    """
    local = config.ROOT / entry.get("rel_path", "")
    return str(local) if entry.get("rel_path") and local.exists() else entry["filename"]
