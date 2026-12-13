"""Conversión de TACO (formato COCO) a etiquetas YOLO con las 8 clases del proyecto (CP2).

Fases
-----
1. Leer ``annotations.json`` de TACO y mapear sus 60 categorías a las 8 clases.
2. Copiar cada imagen a ``data/raw/taco/<batch>/`` corrigiendo la orientación EXIF
   para que coincida con las coordenadas de la anotación.
3. Escribir una etiqueta YOLO (``.txt``) junto a cada imagen y un resumen JSON.

Uso
---
>>> PYTHONPATH=src python -m project.prepare_taco --taco-dir TACO/data
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from . import config
from .classes import CLASS_TO_ID, CLASSES, map_taco_category


# --- Fase 1: lectura y mapeo -------------------------------------------------
def load_taco(annotations_path: Path):
    """Carga TACO y devuelve imágenes, anotaciones agrupadas y mapeo de categorías.

    Parameters
    ----------
    annotations_path : pathlib.Path
        Ruta de ``annotations.json``.

    Returns
    -------
    images : list of dict
        Registros de imagen (``id``, ``file_name``, ``width``, ``height``).
    anns_by_image : dict of int to list of dict
        Anotaciones COCO por id de imagen.
    cat_to_class : dict of int to str
        Id de categoría TACO → clase del proyecto.
    """
    data = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    cat_to_class = {c["id"]: map_taco_category(c["supercategory"], c["name"]) for c in data["categories"]}
    anns_by_image = {}
    for ann in data["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    return data["images"], anns_by_image, cat_to_class


def coco_to_yolo(bbox, width: int, height: int):
    """Convierte una caja COCO ``[x, y, w, h]`` a YOLO normalizado ``[xc, yc, w, h]``.

    Parameters
    ----------
    bbox : sequence of float
        Caja en píxeles (esquina superior izquierda, ancho, alto).
    width, height : int
        Tamaño de la imagen.

    Returns
    -------
    list of float
        Centro y tamaño normalizados entre 0 y 1.
    """
    x, y, w, h = bbox
    xc = min(max((x + w / 2) / width, 0.0), 1.0)
    yc = min(max((y + h / 2) / height, 0.0), 1.0)
    return [round(xc, 6), round(yc, 6), round(min(w / width, 1.0), 6), round(min(h / height, 1.0), 6)]


def yolo_lines(anns, cat_to_class, width: int, height: int):
    """Genera las líneas del archivo de etiqueta YOLO de una imagen.

    Parameters
    ----------
    anns : list of dict
        Anotaciones COCO de la imagen.
    cat_to_class : dict of int to str
        Mapeo de categorías.
    width, height : int
        Tamaño de la imagen según la anotación.

    Returns
    -------
    list of str
        Una línea ``"<clase> xc yc w h"`` por objeto con área positiva.
    """
    lines = []
    for ann in anns:
        if ann["bbox"][2] <= 0 or ann["bbox"][3] <= 0:
            continue
        cls = CLASS_TO_ID[cat_to_class[ann["category_id"]]]
        lines.append(" ".join([str(cls)] + [f"{v:.6f}" for v in coco_to_yolo(ann["bbox"], width, height)]))
    return lines


def class_statistics(images, anns_by_image, cat_to_class) -> dict:
    """Cuenta imágenes y objetos por clase y por lote (sin necesitar las imágenes).

    Parameters
    ----------
    images : list of dict
        Registros de imagen.
    anns_by_image : dict of int to list of dict
        Anotaciones por imagen.
    cat_to_class : dict of int to str
        Mapeo de categorías.

    Returns
    -------
    dict
        ``n_images``, ``n_objects``, ``objects_per_class`` e ``images_per_batch``.
    """
    per_class = Counter(cat_to_class[a["category_id"]] for anns in anns_by_image.values() for a in anns)
    return {
        "n_images": len(images),
        "n_objects": sum(per_class.values()),
        "objects_per_class": {c: per_class.get(c, 0) for c in CLASSES},
        "images_per_batch": dict(sorted(Counter(i["file_name"].split("/")[0] for i in images).items())),
    }


# --- Fase 2 y 3: imágenes y etiquetas ----------------------------------------
def save_aligned_image(src: Path, dst: Path, width: int, height: int) -> None:
    """Copia la imagen dejando sus píxeles alineados con la anotación.

    Si el tamaño guardado coincide con la anotación, se elimina la etiqueta EXIF de
    orientación (para que Ultralytics no la rote); si coincide con el tamaño
    transpuesto, se aplica la rotación EXIF.

    Parameters
    ----------
    src, dst : pathlib.Path
        Imagen de origen y destino.
    width, height : int
        Tamaño según la anotación.
    """
    from PIL import Image, ImageOps

    with Image.open(src) as img:
        if img.size != (width, height) and img.size[::-1] == (width, height):
            img = ImageOps.exif_transpose(img)
        img.convert("RGB").save(dst, quality=95)  # se guarda sin EXIF


def convert(taco_dir: Path, out_dir: Path = config.RAW_DIR / "taco") -> dict:
    """Convierte TACO completo a la estructura ``data/raw/taco/<batch>/``.

    Parameters
    ----------
    taco_dir : pathlib.Path
        Carpeta ``data`` del repositorio TACO (con ``annotations.json`` e imágenes).
    out_dir : pathlib.Path, optional
        Carpeta de salida.

    Returns
    -------
    dict
        Estadísticas de :func:`class_statistics` más ``missing_images``.
    """
    taco_dir, out_dir = Path(taco_dir), Path(out_dir)
    images, anns_by_image, cat_to_class = load_taco(taco_dir / "annotations.json")
    missing = 0
    for img in images:
        src = taco_dir / img["file_name"]
        if not src.exists():
            missing += 1
            continue
        dst = out_dir / img["file_name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        save_aligned_image(src, dst.with_suffix(".jpg"), img["width"], img["height"])
        lines = yolo_lines(anns_by_image.get(img["id"], []), cat_to_class, img["width"], img["height"])
        dst.with_suffix(".txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    stats = {**class_statistics(images, anns_by_image, cat_to_class), "missing_images": missing}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main() -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taco-dir", required=True, help="Carpeta data/ del repositorio TACO")
    parser.add_argument("--stats-only", action="store_true", help="Solo contar, sin imágenes")
    args = parser.parse_args()
    if args.stats_only:
        stats = class_statistics(*load_taco(Path(args.taco_dir) / "annotations.json"))
    else:
        stats = convert(Path(args.taco_dir))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
