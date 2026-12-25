"""Descarga en paralelo de las imágenes de TACO (Fase 0 del pipeline de datos).

Reemplaza al ``download.py`` oficial, que descarga una imagen a la vez. Usa las
mismas URL del ``annotations.json`` y omite los archivos ya descargados, así que
se puede volver a ejecutar si la conexión se corta.

Uso
---
>>> PYTHONPATH=src python -m project.download_taco --taco-dir TACO/data --workers 16
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _download_one(url: str, dest: Path, retries: int = 3, timeout: int = 60) -> bool:
    """Descarga un archivo con reintentos y escritura atómica.

    Parameters
    ----------
    url : str
        URL de la imagen.
    dest : pathlib.Path
        Ruta de destino.
    retries : int, optional
        Número de intentos.
    timeout : int, optional
        Tiempo máximo por intento, en segundos.

    Returns
    -------
    bool
        ``True`` si el archivo quedó descargado.
    """
    import requests

    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            if response.status_code == 200 and response.content:
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(response.content)
                tmp.replace(dest)
                return True
        except requests.RequestException:
            pass
    return False


def download_taco(taco_dir: Path, workers: int = 16) -> dict:
    """Descarga todas las imágenes listadas en ``annotations.json``.

    Parameters
    ----------
    taco_dir : pathlib.Path
        Carpeta ``data`` del repositorio TACO.
    workers : int, optional
        Descargas simultáneas.

    Returns
    -------
    dict
        ``total``, ``ok`` y ``failed`` (lista de archivos que fallaron).
    """
    taco_dir = Path(taco_dir)
    images = json.loads((taco_dir / "annotations.json").read_text(encoding="utf-8"))["images"]
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_one, img["flickr_url"], taco_dir / img["file_name"]): img["file_name"]
                   for img in images}
        for i, future in enumerate(as_completed(futures), 1):
            if not future.result():
                failed.append(futures[future])
            if i % 100 == 0 or i == len(images):
                print(f"{i}/{len(images)} imágenes procesadas", flush=True)
    return {"total": len(images), "ok": len(images) - len(failed), "failed": failed}


def main() -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taco-dir", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    result = download_taco(Path(args.taco_dir), args.workers)
    print(f"Descargadas: {result['ok']}/{result['total']} · fallidas: {len(result['failed'])}")


if __name__ == "__main__":
    main()
