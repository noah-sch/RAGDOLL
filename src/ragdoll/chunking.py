"""Bloc 2 — Chunking : DoclingDocument JSON -> chunks en JSONL (un fichier par document).

Usage : uv run python -m ragdoll.chunking [dossier_parsé] [dossier_sortie]
"""

import re
import sys
from pathlib import Path
from typing import Literal

from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DocItemLabel, DoclingDocument
from pydantic import BaseModel

# La taille se mesure avec le tokenizer du modèle d'embedding (bloc 4).
EMBEDDING_MODEL = "BAAI/bge-m3"
MAX_TOKENS = 512
CSV_SAMPLE_ROWS = 3

# Points de conduite des tableaux PDF (« Revenus . . . . . . 12 ») : du bruit pour la recherche.
DOT_LEADERS = re.compile(r"(?:\s*\.){4,}")
TABLE_LABELS = {DocItemLabel.TABLE, DocItemLabel.DOCUMENT_INDEX}


class Chunk(BaseModel):
    id: str  # "<fichier source>#<position dans le document>"
    source: str
    kind: Literal["text", "table", "csv"]
    headings: list[str]  # titres de section qui coiffent le chunk
    pages: list[int]  # vide pour les formats sans pagination
    text: str


def build_chunker() -> HybridChunker:
    tokenizer = HuggingFaceTokenizer.from_pretrained(EMBEDDING_MODEL, max_tokens=MAX_TOKENS)
    return HybridChunker(tokenizer=tokenizer)


def strip_dot_leaders(document: DoclingDocument) -> None:
    """Nettoie le document en mémoire, avant découpe : sinon les points consomment le budget de tokens."""
    for item in document.texts:
        item.text = DOT_LEADERS.sub(" ", item.text).strip()
    for table in document.tables:
        for cell in table.data.table_cells:
            cell.text = DOT_LEADERS.sub(" ", cell.text).strip()


def chunk_document(chunker: HybridChunker, document: DoclingDocument) -> list[Chunk]:
    """Découpe par section, sans dépasser MAX_TOKENS ; un tableau coupé garde son en-tête."""
    source = document.origin.filename
    strip_dot_leaders(document)
    chunks = []
    for raw in chunker.chunk(document):
        text = raw.text.strip()
        if not text:
            continue
        items = raw.meta.doc_items
        is_table = any(item.label in TABLE_LABELS for item in items)
        pages = sorted({prov.page_no for item in items for prov in item.prov})
        chunks.append(
            Chunk(
                id=f"{source}#{len(chunks)}",
                source=source,
                kind="table" if is_table else "text",
                headings=raw.meta.headings or [],
                pages=pages,
                text=text,
            )
        )
    return chunks


def describe_csv(document: DoclingDocument) -> list[Chunk]:
    """Un CSV devient une seule fiche descriptive ; ses lignes ne sont pas indexées."""
    source = document.origin.filename
    table = document.tables[0].export_to_dataframe(document)
    sample = table.head(CSV_SAMPLE_ROWS).to_csv(index=False, header=False).strip()
    text = (
        f"Fichier de données tabulaires : {source}\n"
        f"Nombre de lignes : {len(table)}\n"
        f"Colonnes : {', '.join(map(str, table.columns))}\n"
        f"Premières lignes :\n{sample}"
    )
    return [Chunk(id=f"{source}#0", source=source, kind="csv", headings=[], pages=[], text=text)]


def chunk_dir(parsed_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunker = build_chunker()

    for path in sorted(parsed_dir.glob("*.json")):
        document = DoclingDocument.load_from_json(path)
        is_csv = document.origin.filename.lower().endswith(".csv")
        chunks = describe_csv(document) if is_csv else chunk_document(chunker, document)
        target = out_dir / f"{document.origin.filename}.jsonl"
        target.write_text("".join(chunk.model_dump_json() + "\n" for chunk in chunks))
        print(f"{len(chunks):>5} chunks  {document.origin.filename}")


def main() -> None:
    parsed_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/parsed")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/chunks")
    chunk_dir(parsed_dir, out_dir)


if __name__ == "__main__":
    main()
