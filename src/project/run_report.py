"""Evidencias de una ejecución de ajuste fino → ``eval/<run_id>/`` (CP3).

Fases
-----
1. Copiar las curvas y gráficas que Ultralytics deja en ``runs/`` (pequeñas, sí van al repo).
2. Resumir ``results.csv``: mejor época según validación, métricas de validación y tiempo.
3. Guardar ``run_info.json`` con versiones, hardware, memoria y latencia de inferencia.

Uso (en Colab, después del entrenamiento)::

    from project.run_report import collect_run
    collect_run("runs/residuos/yolov8n_ft", train_seconds=..., gpu_mem_gb=..., infer_ms=...)
"""
import csv
import json
import platform
import shutil
from pathlib import Path

from . import config

PLOTS = ["results.png", "results.csv", "confusion_matrix.png", "confusion_matrix_normalized.png",
         "BoxPR_curve.png", "PR_curve.png", "BoxF1_curve.png", "F1_curve.png", "labels.jpg", "args.yaml"]


# --- Fase 2: resumen de results.csv -----------------------------------------
def summarize_results_csv(path) -> dict:
    """Resume el ``results.csv`` de Ultralytics.

    Parameters
    ----------
    path : str or pathlib.Path
        Ruta de ``results.csv``.

    Returns
    -------
    dict
        ``epochs_run``, ``best_epoch`` (máximo mAP50-95 de validación, como el
        *fitness* de Ultralytics), métricas de validación de esa época y
        ``train_seconds`` si el archivo trae la columna ``time``.
    """
    with open(path, encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return {"epochs_run": 0}

    def num(row, key):
        try:
            return float(row[key])
        except (KeyError, ValueError):
            return None

    key95, key50 = "metrics/mAP50-95(B)", "metrics/mAP50(B)"
    best = max(rows, key=lambda r: (0.9 * (num(r, key95) or 0)) + 0.1 * (num(r, key50) or 0))
    out = {
        "epochs_run": len(rows),
        "best_epoch": int(float(best["epoch"])),
        "val_at_best": {"precision": num(best, "metrics/precision(B)"), "recall": num(best, "metrics/recall(B)"),
                        "map50": num(best, key50), "map50_95": num(best, key95)},
    }
    if "time" in rows[-1]:
        out["train_seconds"] = num(rows[-1], "time")
    return out


# --- Fases 1 y 3: copia de evidencias y run_info --------------------------------
def collect_run(run_dir, run_id: str = "ft-v1", out_root=config.ROOT / "eval", **measured) -> dict:
    """Copia las evidencias de ``run_dir`` a ``eval/<run_id>/`` y escribe ``run_info.json``.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        Carpeta de la ejecución de Ultralytics (contiene ``results.csv`` y ``weights/``).
    run_id : str, optional
        Identificador de la ejecución (el mismo de ``configs/finetune.yaml``).
    out_root : pathlib.Path, optional
        Carpeta ``eval/`` del repositorio.
    **measured
        Mediciones tomadas en el notebook, p. ej. ``train_seconds``, ``gpu_mem_gb``,
        ``infer_ms`` (dict con mediana y p95) y ``gpu_name``.

    Returns
    -------
    dict
        Contenido de ``run_info.json``.
    """
    run_dir, out = Path(run_dir), Path(out_root) / run_id
    (out / "curvas").mkdir(parents=True, exist_ok=True)
    copied = []
    for name in PLOTS:
        src = run_dir / name
        if src.exists():
            shutil.copy(src, out / "curvas" / name)
            copied.append(name)
    info = {"run_id": run_id, "copied": copied, "python": platform.python_version()}
    try:
        import torch
        import ultralytics

        info.update(ultralytics=ultralytics.__version__, torch=torch.__version__)
    except ImportError:
        pass
    if (run_dir / "results.csv").exists():
        info.update(summarize_results_csv(run_dir / "results.csv"))
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        info["weights_mb"] = round(best.stat().st_size / 1e6, 2)
    info.update({k: v for k, v in measured.items() if v is not None})
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info
