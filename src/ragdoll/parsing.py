"""Bloc 1 — Parsing : fichiers bruts (PDF, HTML, MD, CSV) -> DoclingDocument en JSON.

Usage : uv run python -m ragdoll.parsing [dossier_source] [dossier_sortie]
"""

import sys
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

FORMATS = [InputFormat.PDF, InputFormat.HTML, InputFormat.MD, InputFormat.CSV]
EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".csv"}


def build_converter() -> DocumentConverter:
    # PDF natifs uniquement : pas d'OCR. La structure des tableaux reste activée.
    pdf_options = PdfPipelineOptions(do_ocr=False)
    return DocumentConverter(
        allowed_formats=FORMATS,
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)},
    )


def parse_file(converter: DocumentConverter, source: Path, out_dir: Path) -> Path:
    """Parse un fichier et sauvegarde le document structuré. Retourne le chemin du JSON."""
    # On garde l'extension d'origine dans le nom pour éviter les collisions (a.pdf / a.html).
    target = out_dir / f"{source.name}.json"
    document = converter.convert(source).document
    document.save_as_json(target)
    return target


def parse_dir(raw_dir: Path, out_dir: Path) -> None:
    """Parse tous les fichiers supportés de raw_dir, en sautant ceux déjà à jour."""
    out_dir.mkdir(parents=True, exist_ok=True)
    converter = build_converter()
    sources = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in EXTENSIONS)

    for source in sources:
        target = out_dir / f"{source.name}.json"
        if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
            print(f"déjà parsé  {source.name}")
            continue
        try:
            parse_file(converter, source, out_dir)
            print(f"ok          {source.name}")
        except Exception as error:  # un fichier illisible ne doit pas bloquer le lot
            print(f"ÉCHEC       {source.name} : {error}")


def main() -> None:
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/parsed")
    parse_dir(raw_dir, out_dir)


if __name__ == "__main__":
    main()
