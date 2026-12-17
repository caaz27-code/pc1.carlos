"""Inferencia YOLOv8 y resumen de detecciones para la capa RAG.

Fases
-----
1. Carga del modelo (pesos ajustados si existen; si no, la línea base).
2. Predicción sobre la fotografía.
3. Resumen estructurado: conteo por clase, confianza media y cobertura de la imagen.
"""
from collections import Counter
from functools import lru_cache

from .model_registry import default_model, resolve_weights

# Clases COCO que pueden corresponder a residuos (solo para la línea base sin ajuste).
COCO_WASTE_LABELS = {"bottle", "cup", "bowl", "handbag", "backpack", "suitcase", "wine glass"}


def filter_labels(detections, allowed):
    """Conserva solo las detecciones cuyas etiquetas están en ``allowed``.

    Parameters
    ----------
    detections : list of dict
        Salida de :func:`detect`.
    allowed : set of str or None
        Etiquetas permitidas; ``None`` no filtra.

    Returns
    -------
    list of dict
        Detecciones filtradas.
    """
    return list(detections) if allowed is None else [d for d in detections if d["label"] in allowed]


# --- Fase 1: carga ------------------------------------------------------------
@lru_cache(maxsize=2)
def load_model(weights: str = ""):
    """Carga (y guarda en caché) un modelo YOLOv8.

    Parameters
    ----------
    weights : str, optional
        Ruta o nombre de los pesos. Vacío usa el modelo por defecto del registro.

    Returns
    -------
    ultralytics.YOLO
        Modelo listo para predecir.
    """
    from ultralytics import YOLO

    return YOLO(weights or resolve_weights(default_model()))


# --- Fase 2: predicción -----------------------------------------------------
def detect(image, weights: str = "", conf: float = 0.25):
    """Detecta residuos en una imagen.

    Parameters
    ----------
    image : str or PIL.Image.Image or numpy.ndarray
        Fotografía de entrada.
    weights : str, optional
        Pesos a usar (vacío = modelo por defecto).
    conf : float, optional
        Umbral de confianza.

    Returns
    -------
    detections : list of dict
        Cada detección con ``label``, ``confidence`` y ``box`` (x1, y1, x2, y2).
    annotated : numpy.ndarray
        Imagen anotada en RGB.
    size : tuple of int
        ``(ancho, alto)`` de la imagen.
    """
    result = load_model(weights).predict(image, conf=conf, verbose=False)[0]
    names = result.names
    detections = [
        {"label": names[int(c)], "confidence": round(float(p), 3),
         "box": [round(float(v), 1) for v in xyxy]}
        for xyxy, c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                              result.boxes.conf.tolist())
    ]
    height, width = result.orig_shape
    return detections, result.plot()[:, :, ::-1], (width, height)


# --- Fase 3: resumen --------------------------------------------------------
def summarize_detections(detections, image_size) -> dict:
    """Resume las detecciones para que el agente redacte el reporte.

    Parameters
    ----------
    detections : list of dict
        Salida de :func:`detect`.
    image_size : tuple of int
        ``(ancho, alto)`` de la imagen.

    Returns
    -------
    dict
        ``total``, ``por_clase``, ``confianza_media``, ``cobertura_pct`` (suma de
        áreas de cajas sobre el área de la imagen, recortada a 100) y
        ``baja_confianza`` (detecciones con confianza < 0.5).
    """
    width, height = image_size
    counts = Counter(d["label"] for d in detections)
    area = sum((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in detections)
    total = len(detections)
    return {
        "total": total,
        "por_clase": dict(counts.most_common()),
        "confianza_media": round(sum(d["confidence"] for d in detections) / total, 3) if total else 0.0,
        "cobertura_pct": round(min(100.0, 100 * area / (width * height)), 1) if width * height else 0.0,
        "baja_confianza": sum(d["confidence"] < 0.5 for d in detections),
    }
