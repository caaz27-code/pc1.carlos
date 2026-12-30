import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_agent.embeddings import EmbeddingRetriever, HybridRetriever  # noqa: E402
from rag_agent.retriever import BM25Retriever, tokenize  # noqa: E402
from rag_agent.schemas import DetectionSummary, InspectionInput  # noqa: E402
from rag_agent.tools import build_queries, retrieve_context  # noqa: E402

CHUNKS = [
    {"id": "A", "document": "d", "section": "Muelles", "text": "redes y cabos en muelles pesqueros"},
    {"id": "B", "document": "d", "section": "Playas", "text": "botellas en la orilla de la playa"},
    {"id": "C", "document": "d", "section": "Agua", "text": "plásticos flotantes en el mar"},
]


class FakeEncoder:
    """Codificador determinista: bolsa de palabras normalizada sobre un vocabulario fijo."""

    model_name = "fake"
    vocab = ["muell", "red", "botella", "playa", "orilla", "flotant", "mar", "agua", "barco"]

    def encode(self, texts, kind="passage"):
        rows = []
        for text in texts:
            toks = tokenize(text)
            v = np.array([sum(t.startswith(w) for t in toks) for w in self.vocab], dtype=np.float32) + 1e-3
            rows.append(v / np.linalg.norm(v))
        return np.vstack(rows)


def test_stemming_matches_singular_and_plural():
    assert tokenize("muelles redes pesqueros") == tokenize("muelle red pesquero")
    assert tokenize("1278 EO PET") == ["1278", "eo", "pet"]


def test_dense_and_hybrid_retrieval(tmp_path):
    dense = EmbeddingRetriever(CHUNKS, FakeEncoder(), cache_dir=tmp_path)
    assert dense.search("plásticos flotantes en el mar", k=1)[0].id == "C"
    assert list(tmp_path.glob("embeddings_fake_*.npy"))  # base vectorial en caché
    hybrid = HybridRetriever(BM25Retriever(CHUNKS), dense)
    top = hybrid.search("redes en el muelle", k=2)
    assert top[0].id == "A" and len(top) == 2


def test_query_decomposition_keeps_scenario_context():
    summary = DetectionSummary(total=5, por_clase={"botella_plastico": 5})
    context_q, management_q = build_queries(summary, InspectionInput(escenario="muelle"))
    assert "muelle" in context_q and "disposición" in management_q
    ids = [c.id for c in retrieve_context(summary, InspectionInput(escenario="muelle"), k=5, mode="bm25")]
    assert "I-1.1-muelles" in ids[:3] and len(ids) == len(set(ids)) == 5


def test_operative_record(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gradio", type(sys)("gradio"))  # la app no se lanza en la prueba
    import importlib.util

    spec = importlib.util.spec_from_file_location("app_module", Path(__file__).resolve().parents[1] / "app" / "app.py")
    source = spec.loader.get_source("app_module")
    code = source[:source.index("with gr.Blocks(")]  # solo funciones, sin construir la interfaz
    namespace = {"__file__": str(Path(__file__).resolve().parents[1] / "app" / "app.py")}
    exec(compile(code.replace("import gradio as gr  # noqa: E402\n", ""), "app.py", "exec"), namespace)
    path = tmp_path / "inspecciones.csv"
    rid = namespace["save_record"]({"fecha": "2026-12-20", "sector": "Muelle", "escenario": "muelle",
                                    "modelo": "ft-v1", "total": 3, "por_clase": {"botella_plastico": 3},
                                    "confianza_media": 0.7, "cobertura_pct": 4.0, "citas": "[I-1.1-muelles]",
                                    "modo_llm": "offline", "recuperacion": "bm25", "latencia_total_ms": 120.0},
                                   path=path)
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert rid.startswith("INS-") and rows[0]["total"] == "3"
