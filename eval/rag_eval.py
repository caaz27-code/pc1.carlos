"""Evaluación del recuperador del RAG (CP4): ranking, umbral de pertinencia y corpus.

1. **Ranking** (sin umbral): acierto@1, acierto@k y MRR sobre 16 preguntas en
   ámbito, cada una con el fragmento que debería recuperarse.
2. **Abstención** (con umbral): % de preguntas en ámbito que reciben fuentes
   (cobertura) y % de preguntas fuera de ámbito en las que el sistema se
   abstiene, para varios valores de ``RAG_MIN_BM25``.
3. **Corpus candidato:** ``--corpus`` repite el ranking con otro JSONL, p. ej.
   el que genera ``project.corpus`` desde el documento, para decidir si
   reemplaza al curado.

Uso::

    python eval/rag_eval.py
    python eval/rag_eval.py --corpus data/corpus/candidatos/normativa_auto.jsonl --id-map data/corpus/candidatos/id_map.json
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from rag_agent import tools  # noqa: E402
from rag_agent.tools import query_normativa  # noqa: E402

QUESTIONS = [
    ("¿Qué norma regula las artes de pesca en desuso?", "II-2.2-pesca"),
    ("¿A quién se entregan los residuos del ámbito no municipal?", "II-2.3-recoleccion"),
    ("¿Qué código de colores se usa para segregar residuos?", "II-2.1-ntp900058"),
    ("¿Está permitido verter residuos en cuerpos de agua o botaderos?", "II-2.3-disposicion"),
    ("¿Qué prohíbe MARPOL sobre basuras desde buques?", "II-2.2-portuario"),
    ("¿Qué debe incluir una fotografía para evaluación pericial?", "I-nota-registro"),
    ("¿Dónde se acumulan los residuos en un muelle pesquero?", "I-1.1-muelles"),
    ("¿Cuál es la jerarquía de gestión de residuos sólidos?", "II-2.1-dl1278"),
    # Preguntas parafraseadas (sin repetir las palabras del fragmento): ponen a prueba los embeddings.
    ("¿Qué pasa con la basura que flota cerca de donde se juntan las corrientes?", "I-1.2-ficha02"),
    ("¿Por qué el plástico de la orilla termina en partículas diminutas?", "I-1.2-ficha03"),
    ("¿Qué empresa puede llevarse los desechos de una planta pesquera?", "II-2.3-recoleccion"),
    ("¿Cómo debe ser el almacén donde se guardan residuos peligrosos?", "II-2.3-segregacion"),
    ("¿Qué norma reglamenta la ley de residuos y el SIGERSOL?", "II-2.1-ds014"),
    ("¿Se puede tirar basura desde un barco al mar?", "II-2.2-portuario"),
    ("¿Qué se prefiere antes de enviar residuos al relleno sanitario?", "II-2.3-valorizacion"),
    ("¿Qué residuos aparecen junto a las estructuras del puerto pesquero?", "I-1.1-muelles"),
]

# Preguntas fuera del ámbito del corpus: el sistema debería abstenerse. Las dos
# últimas son del dominio pesquero pero el corpus no las responde (cuotas, multas).
OUT_OF_SCOPE = [
    "¿Cuál es la receta del ceviche de pescado?",
    "¿Quién ganó el mundial de fútbol de 2022?",
    "¿Cómo configuro una VPN en Windows?",
    "¿Cuánto cuesta un pasaje a Cusco?",
    "¿Cómo se calcula el impuesto a la renta?",
    "¿Cuál es la capital de Australia?",
    "¿Qué cuota de anchoveta asignó PRODUCE para la temporada?",
    "¿Qué multa corresponde por pescar sin permiso?",
]


def evaluate(k: int = 5, mode: str = None, id_map: dict = None) -> dict:
    """Calcula acierto@1, acierto@k y MRR sobre ``QUESTIONS``.

    Parameters
    ----------
    k : int, optional
        Número de fragmentos recuperados por pregunta.
    mode : {'bm25', 'dense', 'hybrid'}, optional
        Estrategia de recuperación (por defecto, la variable ``RETRIEVER``).
    id_map : dict, optional
        Traducción de los ids esperados a los de otro corpus.

    Returns
    -------
    dict
        ``hit@1``, ``hit@k``, ``mrr``, ``n`` y la estrategia realmente usada.
    """
    from rag_agent.tools import retriever_mode

    id_map = id_map or {}
    hits1 = hitsk = rr = 0.0
    for question, expected in QUESTIONS:
        expected = id_map.get(expected, expected)
        ids = [c.id for c in query_normativa(question, k=k, mode=mode, gate=False)]
        if ids and ids[0] == expected:
            hits1 += 1
        if expected in ids:
            hitsk += 1
            rr += 1 / (ids.index(expected) + 1)
    n = len(QUESTIONS)
    return {"modo": retriever_mode(), "hit@1": round(hits1 / n, 3), f"hit@{k}": round(hitsk / n, 3),
            "mrr": round(rr / n, 3), "n": n}


def abstention(thresholds=(0.0, 1.0, 2.0, 3.0), k: int = 5, mode: str = None) -> list:
    """Mide el efecto del umbral BM25 en preguntas dentro y fuera de ámbito.

    Parameters
    ----------
    thresholds : tuple of float, optional
        Valores de ``RAG_MIN_BM25`` a probar.
    k : int, optional
        Fragmentos por pregunta.
    mode : {'bm25', 'dense', 'hybrid'}, optional
        Estrategia de recuperación.

    Returns
    -------
    list of dict
        Por umbral: ``cobertura_en_ambito`` (preguntas con fuentes) y
        ``abstencion_fuera_ambito`` (preguntas sin fuentes).
    """
    import os

    previous, rows = os.environ.get("RAG_MIN_BM25"), []
    try:
        for th in thresholds:
            os.environ["RAG_MIN_BM25"] = str(th)
            answered = sum(bool(query_normativa(q, k=k, mode=mode)) for q, _ in QUESTIONS)
            abstained = sum(not query_normativa(q, k=k, mode=mode) for q in OUT_OF_SCOPE)
            rows.append({"modo": tools.retriever_mode(), "min_bm25": th, "min_sim": tools.relevance_thresholds()[1],
                         "cobertura_en_ambito": round(answered / len(QUESTIONS), 3),
                         "abstencion_fuera_ambito": round(abstained / len(OUT_OF_SCOPE), 3),
                         "n_en_ambito": len(QUESTIONS), "n_fuera_ambito": len(OUT_OF_SCOPE)})
    finally:
        if previous is None:
            os.environ.pop("RAG_MIN_BM25", None)
        else:
            os.environ["RAG_MIN_BM25"] = previous
    return rows


def use_corpus(path) -> None:
    """Cambia el corpus que carga el recuperador (y lo reinicia).

    Parameters
    ----------
    path : str or pathlib.Path
        Archivo JSONL.
    """
    tools.config.CORPUS_PATH = Path(path)
    tools._retriever = None


def compare(k: int = 5, id_map: dict = None) -> list:
    """Evalúa BM25, embeddings e híbrido (los que estén disponibles).

    Parameters
    ----------
    k : int, optional
        Número de fragmentos.

    Returns
    -------
    list of dict
        Un resultado por estrategia efectivamente ejecutada.
    """
    results, seen = [], set()
    for mode in ("bm25", "dense", "hybrid"):
        result = evaluate(k=k, mode=mode, id_map=id_map)
        if result["modo"] not in seen:
            seen.add(result["modo"])
            results.append(result)
    return results


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", help="JSONL alternativo (corpus candidato)")
    parser.add_argument("--id-map", help="JSON {id_curado: id_candidato} para las respuestas esperadas")
    args = parser.parse_args()
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    if args.corpus:
        use_corpus(args.corpus)
        mapping = json.loads(Path(args.id_map).read_text(encoding="utf-8")) if args.id_map else None
        rows = [dict(r, corpus=Path(args.corpus).name) for r in compare(id_map=mapping)]
        for r in rows:
            print(r)
        (out_dir / "rag_eval_corpus_candidato.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        rows = compare()
        for r in rows:
            print(r)
        (out_dir / "rag_eval.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        gate_rows, seen = [], set()
        for mode in ("bm25", "hybrid"):  # sin embeddings, "hybrid" cae a BM25 y no se repite
            for r in abstention(mode=mode):
                if (r["modo"], r["min_bm25"]) not in seen:
                    seen.add((r["modo"], r["min_bm25"]))
                    gate_rows.append(r)
        for r in gate_rows:
            print(r)
        (out_dir / "rag_abstencion.json").write_text(json.dumps(gate_rows, indent=2, ensure_ascii=False), encoding="utf-8")
