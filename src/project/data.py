"""Pipeline de datos (CP2): partición sin fuga y archivo ``data.yaml`` para YOLOv8.

Fases
-----
1. Inventario: listar imágenes y su grupo (fuente + escena / sesión de captura).
2. Partición agrupada: todas las imágenes de un mismo grupo caen en la misma
   partición, para que fotos casi idénticas no queden en entrenamiento y prueba.
3. Exportación: escribir las listas de archivos y el ``data.yaml`` de Ultralytics.
"""
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from . import config
from .classes import CLASSES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# --- Fase 1: inventario --------------------------------------------------------
def list_images(root: Path):
    """Lista las imágenes de una carpeta de forma recursiva y ordenada.

    Parameters
    ----------
    root : pathlib.Path
        Carpeta raíz del dataset.

    Returns
    -------
    list of pathlib.Path
        Rutas de imágenes con extensión soportada.
    """
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def group_key(path: Path, root: Path) -> str:
    """Obtiene el grupo de una imagen a partir de su carpeta.

    Se asume la estructura ``raw/<fuente>/<escena_o_sesion>/imagen.jpg``. Las
    imágenes sueltas en ``raw/<fuente>/`` forman cada una su propio grupo.

    Parameters
    ----------
    path : pathlib.Path
        Ruta de la imagen.
    root : pathlib.Path
        Carpeta raíz del dataset.

    Returns
    -------
    str
        Clave del grupo, p. ej. ``"seaclear/dive_03"``.
    """
    parts = Path(path).relative_to(root).parts
    return "/".join(parts[:2]) if len(parts) > 2 else "/".join(parts)


# --- Fase 2: partición agrupada ----------------------------------------------
def assign_groups(group_sizes, val: float = 0.1, test: float = 0.1, seed: int = config.SEED) -> dict:
    """Asigna grupos completos a particiones hasta alcanzar las fracciones pedidas.

    Los grupos se ordenan con un hash de la semilla (orden pseudoaleatorio y
    reproducible) y se llenan primero prueba, luego validación y el resto va a
    entrenamiento. Funciona aunque haya pocos grupos (p. ej., los 15 lotes de TACO).

    Parameters
    ----------
    group_sizes : dict of str to int
        Número de imágenes por grupo.
    val, test : float, optional
        Fracciones objetivo de validación y prueba.
    seed : int, optional
        Semilla que cambia la asignación de forma reproducible.

    Returns
    -------
    dict of str to str
        Grupo → ``'train'``, ``'val'`` o ``'test'``.
    """
    total = sum(group_sizes.values())
    order = sorted(group_sizes, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())
    assignment, filled = {}, {"test": 0, "val": 0}
    for key in order:
        if filled["test"] < test * total:
            target = "test"
        elif filled["val"] < val * total:
            target = "val"
        else:
            target = "train"
        assignment[key] = target
        if target in filled:
            filled[target] += group_sizes[key]
    return assignment


def grouped_split(paths, root: Path, val: float = 0.1, test: float = 0.1, seed: int = config.SEED):
    """Divide imágenes en train/val/test sin repartir un grupo entre particiones.

    Parameters
    ----------
    paths : iterable of pathlib.Path
        Imágenes a dividir.
    root : pathlib.Path
        Carpeta raíz usada para calcular los grupos.
    val, test : float, optional
        Fracciones aproximadas de validación y prueba.
    seed : int, optional
        Semilla de la partición.

    Returns
    -------
    dict of str to list of pathlib.Path
        Diccionario con las claves ``train``, ``val`` y ``test``.
    """
    paths = list(paths)
    keys = [group_key(p, root) for p in paths]
    assignment = assign_groups(Counter(keys), val, test, seed)
    splits = defaultdict(list)
    for p, k in zip(paths, keys):
        splits[assignment[k]].append(p)
    return {k: sorted(splits.get(k, [])) for k in ("train", "val", "test")}


def check_no_leakage(splits, root: Path) -> bool:
    """Verifica que ningún grupo aparezca en más de una partición.

    Parameters
    ----------
    splits : dict of str to list of pathlib.Path
        Salida de :func:`grouped_split`.
    root : pathlib.Path
        Carpeta raíz usada para calcular los grupos.

    Returns
    -------
    bool
        ``True`` si no hay fuga entre particiones.
    """
    groups = {name: {group_key(p, root) for p in items} for name, items in splits.items()}
    return not (groups["train"] & groups["val"] or groups["train"] & groups["test"]
                or groups["val"] & groups["test"])


# --- Fase 3: exportación ------------------------------------------------------
def write_yolo_dataset(splits, out_dir: Path = config.PROCESSED_DIR) -> Path:
    """Escribe las listas de imágenes y el ``data.yaml`` que usa Ultralytics.

    Parameters
    ----------
    splits : dict of str to list of pathlib.Path
        Salida de :func:`grouped_split`.
    out_dir : pathlib.Path, optional
        Carpeta de salida (ignorada por git).

    Returns
    -------
    pathlib.Path
        Ruta del ``data.yaml`` generado.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        (out_dir / f"{name}.txt").write_text("\n".join(str(p.resolve()) for p in items) + "\n",
                                            encoding="utf-8")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    yaml_text = (f"path: {out_dir.resolve()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
                 f"names:\n{names}\n")
    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(yaml_text, encoding="utf-8")
    return data_yaml


def split_statistics(splits, root: Path) -> dict:
    """Cuenta imágenes, grupos y objetos por clase en cada partición.

    Parameters
    ----------
    splits : dict of str to list of pathlib.Path
        Salida de :func:`grouped_split`; las etiquetas ``.txt`` están junto a cada imagen.
    root : pathlib.Path
        Carpeta raíz usada para calcular los grupos.

    Returns
    -------
    dict
        Por partición: ``images``, ``groups`` y ``objects_per_class``.
    """
    summary = {}
    for name, items in splits.items():
        counts = Counter()
        for p in items:
            label = Path(p).with_suffix(".txt")
            if label.exists():
                counts.update(int(line.split()[0]) for line in label.read_text().splitlines() if line.strip())
        summary[name] = {"images": len(items),
                         "groups": sorted({group_key(p, root) for p in items}),
                         "objects_per_class": {c: counts.get(i, 0) for i, c in enumerate(CLASSES)}}
    return summary


def main() -> None:
    """Ejecuta las tres fases sobre ``data/raw`` y guarda el resumen de la partición."""
    import json

    images = [p for p in list_images(config.RAW_DIR) if p.with_suffix(".txt").exists()]
    splits = grouped_split(images, config.RAW_DIR)
    assert check_no_leakage(splits, config.RAW_DIR), "Fuga entre particiones"
    path = write_yolo_dataset(splits)
    summary = split_statistics(splits, config.RAW_DIR)
    (config.PROCESSED_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), "\n->", path)


if __name__ == "__main__":
    main()
