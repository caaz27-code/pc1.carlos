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
]


def evaluate(k: int = 5) -> dict:
    """Calcula acierto@1, acierto@k y MRR sobre ``QUESTIONS``.

    Parameters
    ----------
    k : int, optional
        Número de fragmentos recuperados por pregunta.

    Returns
    -------
    dict
        ``hit@1``, ``hit@k``, ``mrr`` y ``n``.
    """
    hits1 = hitsk = rr = 0.0
    for question, expected in QUESTIONS:
        ids = [c.id for c in query_normativa(question, k=k)]
        if ids and ids[0] == expected:
            hits1 += 1
        if expected in ids:
            hitsk += 1
            rr += 1 / (ids.index(expected) + 1)
    n = len(QUESTIONS)
    return {"hit@1": round(hits1 / n, 3), f"hit@{k}": round(hitsk / n, 3), "mrr": round(rr / n, 3), "n": n}


if __name__ == "__main__":
    print(evaluate())
