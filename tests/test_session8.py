"""Pruebas de la arquitectura de la Sesión 8: corpus, índice, umbral y punto de entrada."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]

from project import corpus  # noqa: E402
from rag_agent import tools  # noqa: E402
from rag_agent.embeddings import EmbeddingRetriever  # noqa: E402
from rag_agent.schemas import DetectionSummary, InspectionInput, NormativeChunk  # noqa: E402

from test_cp4 import CHUNKS, FakeEncoder  # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "normativa_residuos.jsonl"
DOCX = ROOT / "docs" / "references" / "compendio_normativo_residuos.docx"


def test_clean_text_removes_invisible_characters_and_bullets():
    assert corpus.clean_text("•  Envases\u00adPET\n\n  y\u00a0 bolsas ") == "EnvasesPET y bolsas"


def test_window_split_overlaps_long_texts():
    words = [f"w{i}" for i in range(250)]
    parts = corpus.window_split(" ".join(words), max_words=100, overlap=20)
    assert all(len(p.split()) <= 100 for p in parts)
    assert parts[1].split()[0] == "w80"            # 20 palabras repetidas entre fragmentos
    assert parts[-1].split()[-1] == "w249"         # no se pierde el final
    assert corpus.window_split("texto corto") == ["texto corto"]


def test_curated_corpus_has_metadata_and_unique_ids():
    rows = [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 24
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["tipo"] in {"escenario", "ficha", "nota", "norma", "regla"}
        assert r["fecha_version"] and r["fuente"] and r["vigencia"]
        NormativeChunk(**r)                         # los campos extra (n_palabras) se ignoran


def test_build_corpus_from_docx(tmp_path):
    pytest.importorskip("docx")
    stats = corpus.build_corpus(DOCX, tmp_path / "auto.jsonl", fecha="2026-12-11")
    rows = [json.loads(line) for line in (tmp_path / "auto.jsonl").read_text(encoding="utf-8").splitlines()]
    assert stats["fragmentos"] == len(rows) > 20
    assert stats["por_tipo"]["norma"] == 13 and stats["por_tipo"]["regla"] == 4
    assert all(r["n_palabras"] <= 120 and r["fecha_version"] == "2026-12-11" for r in rows)
    assert not any("  " in r["text"] for r in rows)


def test_faiss_and_numpy_give_the_same_ranking(tmp_path):
    pytest.importorskip("faiss")
    with_faiss = EmbeddingRetriever(CHUNKS, FakeEncoder(), cache_dir=tmp_path)
    assert with_faiss.backend == "faiss" and list(tmp_path.glob("*.faiss"))
    plain = EmbeddingRetriever(CHUNKS, FakeEncoder())
    plain.index, plain.backend = None, "numpy"
    for query in ("redes en el muelle", "botellas en la playa"):
        a, b = with_faiss.rank(query), plain.rank(query)
        assert [i for i, _ in a] == [i for i, _ in b]
        assert np.allclose([s for _, s in a], [s for _, s in b], atol=1e-5)


def test_relevance_gate_abstains_out_of_scope(monkeypatch):
    monkeypatch.setenv("RAG_MIN_BM25", "2.0")
    assert tools.query_normativa("¿Cuál es la receta del ceviche?", mode="bm25") == []
    assert tools.query_normativa("¿Qué prohíbe MARPOL sobre basuras desde buques?", mode="bm25")[0].id == "II-2.2-portuario"
    ungated = tools.query_normativa("¿Quién ganó el mundial de fútbol de 2022?", mode="bm25", gate=False)
    gated = tools.query_normativa("¿Quién ganó el mundial de fútbol de 2022?", mode="bm25")
    assert ungated and not gated                    # coincidencia léxica débil: se descarta


def test_rag_entry_point_cites_sources_or_abstains():
    from project.rag import answer

    ok = answer("¿Qué código de colores se usa para segregar residuos?", use_llm=False, mode="bm25")
    assert not ok["abstencion"] and ok["fuentes"][0]["id"] == "II-2.1-ntp900058"
    assert ok["fuentes"][0]["fecha_version"] and f"[{ok['fuentes'][0]['id']}]" in ok["respuesta"]
    no = answer("¿Cómo configuro una VPN en Windows?", use_llm=False, mode="bm25")
    assert no["abstencion"] and no["fuentes"] == [] and "No se recuperó normativa" in no["respuesta"]


def test_agent_abstains_when_nothing_is_relevant(monkeypatch):
    from rag_agent import agent

    monkeypatch.setattr(agent, "retrieve_context", lambda *a, **k: [])
    report = agent.run_agent(DetectionSummary(total=1, por_clase={"botella_plastico": 1}),
                             InspectionInput(escenario="muelle"), use_llm=False)
    assert report.modo_llm.startswith("abstencion") and report.citas == []
    assert tools.ABSTENTION_MESSAGE in report.markdown
