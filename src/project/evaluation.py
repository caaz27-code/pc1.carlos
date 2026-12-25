"""Evaluación de la línea base y del modelo ajustado (CP2/CP3).

Ambos modelos se evalúan con el mismo ``data.yaml`` y la misma partición de
prueba, para que la comparación sea justa.
"""
from . import config


def evaluate_detector(weights: str, data_yaml: str, split: str = "test", imgsz: int = 640) -> dict:
    """Evalúa un detector YOLOv8 y devuelve las métricas principales.

    Parameters
    ----------
    weights : str
        Ruta o nombre de los pesos (p. ej., ``"yolov8n.pt"`` para la línea base COCO).
    data_yaml : str
        Archivo ``data.yaml`` generado por :mod:`project.data`.
    split : {'val', 'test'}, optional
        Partición a evaluar.
    imgsz : int, optional
        Tamaño de imagen.

    Returns
    -------
    dict
        ``precision``, ``recall``, ``map50`` y ``map50_95`` (promedios por clase).
    """
    from ultralytics import YOLO  # import diferido: las pruebas no necesitan ultralytics

    metrics = YOLO(weights).val(data=data_yaml, split=split, imgsz=imgsz, seed=config.SEED)
    box = metrics.box
    return {"precision": float(box.mp), "recall": float(box.mr),
            "map50": float(box.map50), "map50_95": float(box.map)}


def f1_score(precision: float, recall: float) -> float:
    """Calcula el F1 a partir de precisión y exhaustividad.

    Parameters
    ----------
    precision, recall : float
        Valores entre 0 y 1.

    Returns
    -------
    float
        Media armónica; 0 si ambos son 0.
    """
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def iou(box_a, box_b) -> float:
    """Intersección sobre unión de dos cajas ``(x1, y1, x2, y2)``.

    Parameters
    ----------
    box_a, box_b : sequence of float
        Cajas en coordenadas absolutas.

    Returns
    -------
    float
        Valor entre 0 y 1.
    """
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# --- Evaluación con mapeo de clases (línea base COCO y modelo ajustado) ----------
# Clases COCO que tienen equivalente en la taxonomía del proyecto. El resto de
# predicciones COCO (persona, bote, ave...) se descarta en la línea base.
COCO_TO_PROJECT = {
    "bottle": "botella_plastico",
    "cup": "envase_rigido",
    "bowl": "envase_rigido",
    "wine glass": "envase_rigido",
    "handbag": "bolsa_plastico",
    "backpack": "bolsa_plastico",
    "suitcase": "bolsa_plastico",
}


def average_precision(scored_hits, n_ground_truth: int) -> float:
    """AP por interpolación de todos los puntos (estilo VOC 2010+/COCO).

    Parameters
    ----------
    scored_hits : list of tuple of (float, bool)
        ``(confianza, es_verdadero_positivo)`` de cada predicción.
    n_ground_truth : int
        Número de objetos reales de la clase.

    Returns
    -------
    float
        Área bajo la curva precisión-exhaustividad; 0 si no hay objetos reales.
    """
    if n_ground_truth == 0:
        return 0.0
    tp = fp = 0
    precisions, recalls = [], []
    for _, hit in sorted(scored_hits, key=lambda x: -x[0]):
        tp, fp = tp + hit, fp + (not hit)
        precisions.append(tp / (tp + fp))
        recalls.append(tp / n_ground_truth)
    for i in range(len(precisions) - 2, -1, -1):  # envolvente de precisión
        precisions[i] = max(precisions[i], precisions[i + 1])
    ap, prev_recall = 0.0, 0.0
    for p, r in zip(precisions, recalls):
        ap += p * (r - prev_recall)
        prev_recall = r
    return ap


def match_image(predictions, ground_truth, iou_threshold: float = 0.5):
    """Empareja predicciones con objetos reales de una imagen (codicioso por confianza).

    Parameters
    ----------
    predictions : list of tuple of (str, float, list)
        ``(clase, confianza, caja_xyxy)``.
    ground_truth : list of tuple of (str, list)
        ``(clase, caja_xyxy)``.
    iou_threshold : float, optional
        IoU mínimo para contar un acierto.

    Returns
    -------
    list of tuple of (str, float, bool)
        ``(clase, confianza, es_verdadero_positivo)`` por predicción.
    """
    used, results = set(), []
    for cls, conf, box in sorted(predictions, key=lambda p: -p[1]):
        best, best_j = 0.0, None
        for j, (gt_cls, gt_box) in enumerate(ground_truth):
            if j in used or gt_cls != cls:
                continue
            value = iou(box, gt_box)
            if value > best:
                best, best_j = value, j
        hit = best_j is not None and best >= iou_threshold
        if hit:
            used.add(best_j)
        results.append((cls, conf, hit))
    return results


def detection_map50(per_image) -> dict:
    """Calcula AP@0.5 por clase, mAP@0.5 y AP@0.5 sin distinguir clase.

    Parameters
    ----------
    per_image : list of tuple of (list, list)
        Para cada imagen, ``(predicciones, objetos_reales)`` como en :func:`match_image`.

    Returns
    -------
    dict
        ``ap50_per_class`` (solo clases con objetos reales), ``map50`` (su promedio),
        ``ap50_class_agnostic`` (cualquier residuo) y ``n_ground_truth``.
    """
    from collections import Counter, defaultdict

    hits, agnostic, gt_counts = defaultdict(list), [], Counter()
    n_total = 0
    for preds, gts in per_image:
        gt_counts.update(c for c, _ in gts)
        n_total += len(gts)
        for cls, conf, hit in match_image(preds, gts):
            hits[cls].append((conf, hit))
        agn_preds = [("residuo", c, b) for _, c, b in preds]
        agn_gts = [("residuo", b) for _, b in gts]
        agnostic += [(conf, hit) for _, conf, hit in match_image(agn_preds, agn_gts)]
    ap = {c: round(average_precision(hits[c], n), 4) for c, n in sorted(gt_counts.items())}
    return {"ap50_per_class": ap,
            "map50": round(sum(ap.values()) / len(ap), 4) if ap else 0.0,
            "ap50_class_agnostic": round(average_precision(agnostic, n_total), 4),
            "n_ground_truth": dict(gt_counts)}


def read_yolo_labels(image_path, width: int, height: int, class_names):
    """Lee la etiqueta YOLO de una imagen y la devuelve en píxeles ``xyxy``.

    Parameters
    ----------
    image_path : str or pathlib.Path
        Imagen; la etiqueta ``.txt`` está al lado.
    width, height : int
        Tamaño de la imagen.
    class_names : sequence of str
        Nombres de clase por índice.

    Returns
    -------
    list of tuple of (str, list)
        ``(clase, caja_xyxy)``.
    """
    from pathlib import Path

    label = Path(image_path).with_suffix(".txt")
    boxes = []
    if label.exists():
        for line in label.read_text().splitlines():
            if line.strip():
                c, xc, yc, w, h = line.split()
                xc, yc, w, h = float(xc) * width, float(yc) * height, float(w) * width, float(h) * height
                boxes.append((class_names[int(c)], [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]))
    return boxes


def evaluate_on_split(weights: str, split_file: str, label_map=None, conf: float = 0.001,
                      imgsz: int = 640) -> dict:
    """Evalúa un detector sobre una partición con las clases del proyecto.

    Sirve para la línea base COCO (con ``label_map=COCO_TO_PROJECT``) y para el
    modelo ajustado (``label_map=None``), con exactamente las mismas imágenes,
    etiquetas y métrica.

    Parameters
    ----------
    weights : str
        Pesos YOLOv8 (p. ej., ``"yolov8n.pt"``).
    split_file : str
        Archivo ``test.txt`` generado por :mod:`project.data`.
    label_map : dict of str to str, optional
        Traducción de etiquetas del modelo a clases del proyecto; las no mapeadas se descartan.
    conf : float, optional
        Umbral bajo para trazar toda la curva precisión-exhaustividad.
    imgsz : int, optional
        Tamaño de inferencia.

    Returns
    -------
    dict
        Salida de :func:`detection_map50` más ``n_images`` y ``weights``.
    """
    from pathlib import Path

    from ultralytics import YOLO

    from .classes import CLASSES

    model = YOLO(weights)
    images = [line.strip() for line in Path(split_file).read_text().splitlines() if line.strip()]
    per_image = []
    for path in images:
        result = model.predict(path, conf=conf, imgsz=imgsz, verbose=False)[0]
        height, width = result.orig_shape
        preds = []
        for box, c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            name = result.names[int(c)]
            name = label_map.get(name) if label_map is not None else name
            if name:
                preds.append((name, float(p), box))
        per_image.append((preds, read_yolo_labels(path, width, height, CLASSES)))
    return {**detection_map50(per_image), "n_images": len(images), "weights": str(weights)}
