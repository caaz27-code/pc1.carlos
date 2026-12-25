"""Evaluación del recuperador del RAG (CP4): acierto@k y MRR.

Cada pregunta tiene el identificador del fragmento que debería recuperarse.
El conjunto es pequeño y se ampliará con preguntas del usuario objetivo.

Uso::

    python eval/rag_eval.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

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


def evaluate(k: int = 5, mode: str = None) -> dict:
    """Calcula acierto@1, acierto@k y MRR sobre ``QUESTIONS``.

    Parameters
    ----------
    k : int, optional
        Número de fragmentos recuperados por pregunta.
    mode : {'bm25', 'dense', 'hybrid'}, optional
        Estrategia de recuperación (por defecto, la variable ``RETRIEVER``).

    Returns
    -------
    dict
        ``hit@1``, ``hit@k``, ``mrr``, ``n`` y la estrategia realmente usada.
    """
    from rag_agent.tools import retriever_mode

    hits1 = hitsk = rr = 0.0
    for question, expected in QUESTIONS:
        ids = [c.id for c in query_normativa(question, k=k, mode=mode)]
        if ids and ids[0] == expected:
            hits1 += 1
        if expected in ids:
            hitsk += 1
            rr += 1 / (ids.index(expected) + 1)
    n = len(QUESTIONS)
    return {"modo": retriever_mode(), "hit@1": round(hits1 / n, 3), f"hit@{k}": round(hitsk / n, 3),
            "mrr": round(rr / n, 3), "n": n}


def compare(k: int = 5) -> list:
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
        result = evaluate(k=k, mode=mode)
        if result["modo"] not in seen:
            seen.add(result["modo"])
            results.append(result)
    return results


if __name__ == "__main__":
    import json

    rows = compare()
    for r in rows:
        print(r)
    out = ROOT / "results" / "rag_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
