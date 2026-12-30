"""Ajuste fino de YOLOv8n sobre residuos costeros (CP3).

Ejecutar en Google Colab (GPU T4) o GPU local. Los pesos resultantes NO se
suben al repositorio: se publican en Drive/Hugging Face y se registran en
``models/models_registry.json``.

Uso
---
>>> python -m project.finetune --data data/processed/data.yaml --epochs 50
"""
import argparse

from . import config

CONFIG_PATH = config.ROOT / "configs" / "finetune.yaml"
# Respaldo si no hay PyYAML: mismos valores que configs/finetune.yaml (sección train).
_FALLBACK = {"epochs": 50, "imgsz": 640, "batch": 16, "optimizer": "SGD", "lr0": 0.01, "patience": 15}


def load_config(path=CONFIG_PATH) -> dict:
    """Lee ``configs/finetune.yaml``, la fuente única de los hiperparámetros.

    Parameters
    ----------
    path : pathlib.Path, optional
        Ruta del archivo de configuración.

    Returns
    -------
    dict
        Configuración completa; si PyYAML o el archivo no están disponibles,
        devuelve solo la sección ``train`` de respaldo y la semilla.
    """
    try:
        import yaml

        return yaml.safe_load(open(path, encoding="utf-8"))
    except (ImportError, OSError):
        return {"train": dict(_FALLBACK), "seed": config.SEED}


DEFAULTS = load_config()["train"]


def train(data_yaml: str, base_weights: str = config.YOLO_BASE_WEIGHTS, project: str = "runs/residuos",
          name: str = "yolov8n_ft", **overrides) -> str:
    """Ajusta YOLOv8 partiendo de pesos preentrenados en COCO.

    Parameters
    ----------
    data_yaml : str
        Archivo ``data.yaml`` con las particiones sin fuga.
    base_weights : str, optional
        Pesos de partida (por defecto ``yolov8n.pt``, AGPL-3.0).
    project, name : str, optional
        Carpeta de salida de Ultralytics (ignorada por git).
    **overrides
        Hiperparámetros que reemplazan a ``DEFAULTS``.

    Returns
    -------
    str
        Ruta de los mejores pesos (``best.pt``).
    """
    from ultralytics import YOLO

    params = {**DEFAULTS, **overrides}
    model = YOLO(base_weights)
    model.train(data=data_yaml, project=project, name=name, seed=load_config().get("seed", config.SEED),
                exist_ok=True, **params)
    return str(model.trainer.best)


def main() -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", default=config.YOLO_BASE_WEIGHTS)
    for key, value in DEFAULTS.items():
        parser.add_argument(f"--{key}", type=type(value), default=value)
    args = vars(parser.parse_args())
    print(train(args.pop("data"), args.pop("weights"), **args))


if __name__ == "__main__":
    main()
