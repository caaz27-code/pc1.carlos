"""Pipeline del corpus del RAG: documento → limpieza → fragmentación → JSONL con metadatos.

Fases
-----
1. Extracción: recorre el ``.docx`` en orden (párrafos y tablas intercalados).
2. Limpieza: normaliza Unicode, espacios, viñetas y caracteres invisibles.
3. Fragmentación por unidad semántica: una fila de tabla (un escenario o una
   norma), una ficha o una regla numerada por fragmento. Si una unidad supera
   ``max_words``, se parte con una ventana deslizante con ``overlap`` palabras.
4. Metadatos: ``id``, ``document``, ``section``, ``tipo``, ``fuente``,
   ``fecha_version``, ``vigencia`` y ``n_palabras``.

Uso
---
Generar un corpus nuevo desde el documento::

    PYTHONPATH=src python -m project.corpus --docx docs/references/compendio_normativo_residuos.docx \\
        --fecha 2026-12-11 --out data/corpus/candidatos/normativa_auto.jsonl

Añadir metadatos al corpus curado (sin cambiar ids ni textos)::

    PYTHONPATH=src python -m project.corpus --enrich data/corpus/normativa_residuos.jsonl \\
        --fecha 2026-12-11 --out data/corpus/normativa_residuos.jsonl

El corpus que usa la app (``data/corpus/normativa_residuos.jsonl``) se curó a
mano a partir del mismo documento: textos condensados, un fragmento por idea.
La versión automática se guarda como candidata y solo reemplaza a la curada si
``eval/rag_eval.py --corpus`` no empeora acierto@1 ni MRR (ver
``docs/decisions.md``).
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

SECTION_RE = re.compile(r"^(PARTE\s+[IVX]+)\.?\s*(.*)$|^(\d+\.\d+)\.?\s+(.*)$")
RULE_RE = re.compile(r"^(\d+)\.\s+([^:]{3,80}):\s*(.+)$")
FICHA_RE = re.compile(r"^(Ficha\s+\d+)\s*[—–-]\s*(.+)$", re.IGNORECASE)


# --- Fase 2: limpieza -----------------------------------------------------------
def clean_text(text: str) -> str:
    """Normaliza un texto extraído de Word.

    Parameters
    ----------
    text : str
        Texto crudo.

    Returns
    -------
    str
        Texto en NFC, sin caracteres invisibles ni viñetas, con espacios simples.

    Examples
    --------
    >>> clean_text("•  Envases\\u00adPET\\n\\n  y   bolsas ")
    'EnvasesPET y bolsas'
    """
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[\u00ad\u200b\u200c\u200d\ufeff]", "", text)
    text = text.replace("\u00a0", " ").replace("•", " ").replace("\uf0b7", " ")  # viñetas de Word
    return re.sub(r"\s+", " ", text).strip()


# --- Fase 3: fragmentación --------------------------------------------------------
def window_split(text: str, max_words: int = 120, overlap: int = 20):
    """Parte un texto largo en ventanas de palabras con solapamiento.

    Parameters
    ----------
    text : str
        Texto limpio.
    max_words : int, optional
        Tamaño máximo de cada fragmento, en palabras.
    overlap : int, optional
        Palabras repetidas entre fragmentos consecutivos, para no cortar una idea.

    Returns
    -------
    list of str
        Uno o más fragmentos; el texto completo si no supera ``max_words``.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max(1, max_words - overlap)
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words) - overlap, step)]


# --- Fase 1: extracción -----------------------------------------------------------
def extract_blocks(docx_path):
    """Recorre el documento en orden y devuelve bloques de párrafo o de tabla.

    Parameters
    ----------
    docx_path : str or pathlib.Path
        Ruta del ``.docx``.

    Returns
    -------
    list of dict
        ``{"kind": "p", "text": ...}`` o ``{"kind": "table", "rows": [[...], ...]}``.
    """
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(docx_path))
    blocks = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = clean_text(Paragraph(child, document).text)
            if text:
                blocks.append({"kind": "p", "text": text})
        elif tag == "tbl":
            rows = [[clean_text(c.text) for c in row.cells] for row in Table(child, document).rows]
            blocks.append({"kind": "table", "rows": rows})
    return blocks


def fragment_blocks(blocks, document: str, fuente: str, fecha: str, max_words: int = 120, overlap: int = 20):
    """Convierte los bloques en fragmentos con metadatos.

    Parameters
    ----------
    blocks : list of dict
        Salida de :func:`extract_blocks`.
    document : str
        Título del documento.
    fuente : str
        Archivo o referencia de origen.
    fecha : str
        Fecha de la versión del documento (AAAA-MM-DD).
    max_words, overlap : int, optional
        Parámetros de :func:`window_split`.

    Returns
    -------
    list of dict
        Fragmentos listos para escribir en JSONL.
    """
    parte, code, section, out, counter = "0", "0", "Introducción", [], {}

    def add(text, tipo):
        for piece in window_split(text, max_words, overlap):
            key = f"{parte}-{code}"
            counter[key] = counter.get(key, 0) + 1
            out.append({"id": f"{key}-{counter[key]:02d}", "document": document, "section": section, "tipo": tipo,
                        "fuente": fuente, "fecha_version": fecha, "vigencia": "por verificar en El Peruano / SPIJ",
                        "n_palabras": len(piece.split()), "text": piece})

    for block in blocks:
        if block["kind"] == "table":
            rows = [r for r in block["rows"] if any(r)]
            if len(rows) == 1 and len(rows[0]) == 1:          # recuadro de una celda: nota o título
                if not rows[0][0].upper().startswith("COMPENDIO"):
                    add(rows[0][0], "nota")
                continue
            header, body = rows[0], rows[1:]
            tipo = "norma" if parte == "II" else "escenario"
            for row in body:
                add(". ".join(f"{h}: {v}" for h, v in zip(header, row) if v), tipo)
            continue
        text = block["text"]
        m = SECTION_RE.match(text)
        if m and len(text) < 140:
            if m.group(1):
                parte = m.group(1).split()[-1]
                code, section = "0", f"Parte {parte}. {m.group(2)}".strip()
            else:
                code, section = m.group(3), f"Parte {parte}, {m.group(3)} {m.group(4)}"
            continue
        if FICHA_RE.match(text):
            add(text, "ficha")
        elif RULE_RE.match(text):
            add(text, "regla")
        else:
            add(text, "contexto")
    return out


def build_corpus(docx_path, out_path, fecha: str, max_words: int = 120, overlap: int = 20) -> dict:
    """Ejecuta las cuatro fases y escribe el corpus en JSONL.

    Parameters
    ----------
    docx_path : str or pathlib.Path
        Documento de origen (el compendio normativo del grupo).
    out_path : str or pathlib.Path
        Archivo JSONL de salida.
    fecha : str
        Fecha de la versión del documento.
    max_words, overlap : int, optional
        Parámetros de fragmentación.

    Returns
    -------
    dict
        ``fragmentos``, ``palabras`` y conteo ``por_tipo``.
    """
    blocks = extract_blocks(docx_path)
    title = next((b["rows"][0][0] for b in blocks if b["kind"] == "table" and b["rows"] and b["rows"][0]
                  and b["rows"][0][0].upper().startswith("COMPENDIO")), Path(docx_path).stem)
    chunks = fragment_blocks(blocks, title[:140], Path(docx_path).name, fecha, max_words, overlap)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    tipos = {}
    for c in chunks:
        tipos[c["tipo"]] = tipos.get(c["tipo"], 0) + 1
    return {"fragmentos": len(chunks), "palabras": sum(c["n_palabras"] for c in chunks), "por_tipo": tipos}


TIPO_POR_PREFIJO = (("I-1.1", "escenario"), ("I-1.2", "ficha"), ("I-nota", "nota"), ("II-2.3", "regla"),
                    ("II-2.1", "norma"), ("II-2.2", "norma"))


def enrich_metadata(chunks, fuente: str, fecha: str):
    """Añade metadatos a fragmentos ya curados, sin tocar su ``id`` ni su texto.

    Parameters
    ----------
    chunks : list of dict
        Fragmentos con ``id``, ``document``, ``section`` y ``text``.
    fuente : str
        Archivo o referencia de origen.
    fecha : str
        Fecha de la versión del documento (AAAA-MM-DD).

    Returns
    -------
    list of dict
        Los mismos fragmentos con ``tipo``, ``fuente``, ``fecha_version``,
        ``vigencia`` y ``n_palabras``.
    """
    out = []
    for c in chunks:
        tipo = next((t for prefix, t in TIPO_POR_PREFIJO if c["id"].startswith(prefix)), "contexto")
        out.append({**c, "tipo": tipo, "fuente": fuente, "fecha_version": fecha,
                    "vigencia": "por verificar en El Peruano / SPIJ", "n_palabras": len(c["text"].split())})
    return out


def main() -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", help="Documento de origen; genera un corpus nuevo")
    parser.add_argument("--enrich", help="JSONL curado al que solo se añaden metadatos (se reescribe en --out)")
    parser.add_argument("--fuente", default="docs/references/compendio_normativo_residuos.docx")
    parser.add_argument("--out", default="data/corpus/build/normativa_auto.jsonl")
    parser.add_argument("--fecha", required=True, help="Fecha de la versión del documento, AAAA-MM-DD")
    parser.add_argument("--max-words", type=int, default=120)
    parser.add_argument("--overlap", type=int, default=20)
    args = parser.parse_args()
    if args.enrich:
        with open(args.enrich, encoding="utf-8") as f:
            chunks = enrich_metadata([json.loads(line) for line in f if line.strip()], args.fuente, args.fecha)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print({"fragmentos": len(chunks), "palabras": sum(c["n_palabras"] for c in chunks)})
        return
    if not args.docx:
        parser.error("indique --docx o --enrich")
    print(build_corpus(args.docx, args.out, args.fecha, args.max_words, args.overlap))


if __name__ == "__main__":
    main()
