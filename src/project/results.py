"""Comparación de resultados: línea base COCO vs. modelo ajustado (CP2/CP3).

Lee los JSON que genera :func:`project.evaluation.evaluate_on_split` y produce
una tabla en Markdown lista para pegar en el README y en ``docs/experiments.md``.
"""
import json
from pathlib import Path

from .classes import CLASSES


def load(path) -> dict:
    """Carga un archivo de resultados.

    Parameters
    ----------
    path : str or pathlib.Path
        Ruta del JSON.

    Returns
    -------
    dict
        Resultados de la evaluación.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def comparison_table(baseline: dict, finetuned: dict) -> str:
    """Construye la tabla comparativa por clase y global.

    Parameters
    ----------
    baseline, finetuned : dict
        Salidas de ``evaluate_on_split`` (mismas imágenes de prueba).

    Returns
    -------
    str
        Tabla en Markdown con AP@0.5 por clase, mAP@0.5, AP@0.5 sin clase y Δ.
    """
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    rows = ["| Clase | Objetos reales | Línea base (COCO) | YOLOv8n ajustado | Δ |", "|---|---|---|---|---|"]
    gt = finetuned.get("n_ground_truth", baseline.get("n_ground_truth", {}))
    for cls in CLASSES:
        if cls not in gt:
            continue
        b = baseline["ap50_per_class"].get(cls, 0.0)
        f = finetuned["ap50_per_class"].get(cls, 0.0)
        rows.append(f"| `{cls}` | {gt[cls]} | {fmt(b)} | {fmt(f)} | {f - b:+.3f} |")
    for label, key in (("**mAP@0.5**", "map50"), ("**AP@0.5 sin distinguir clase**", "ap50_class_agnostic")):
        b, f = baseline[key], finetuned[key]
        rows.append(f"| {label} | {sum(gt.values())} | {fmt(b)} | {fmt(f)} | {f - b:+.3f} |")
    return "\n".join(rows)


def main() -> None:
    """Imprime la tabla con ``results/baseline_coco_test.json`` y ``results/finetuned_test.json``."""
    table = comparison_table(load("results/baseline_coco_test.json"), load("results/finetuned_test.json"))
    Path("results/comparison.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
