"""PowerPoint pitch-deck parsing through LibreOffice and the PDF/OCR pipeline."""
from __future__ import annotations

import io
import shutil
import tempfile
import zipfile
from pathlib import Path

from .document_parser import ParsedDeck, _run, parse_deck


def count_pptx_slides(pptx_bytes: bytes) -> int:
    """Validate a PPTX container and return its slide count."""
    try:
        with zipfile.ZipFile(io.BytesIO(pptx_bytes)) as archive:
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "ppt/presentation.xml" not in names:
                raise ValueError("Uploaded file is not a valid PowerPoint presentation")
            return sum(
                name.startswith("ppt/slides/slide")
                and name.endswith(".xml")
                and "/_rels/" not in name
                for name in names
            )
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("Uploaded file is not a valid PowerPoint presentation") from exc


def parse_presentation(pptx_bytes: bytes, dpi: int = 180, max_slides: int = 40) -> ParsedDeck:
    """Convert PPTX to PDF, then extract selectable and visual text slide by slide."""
    slide_count = count_pptx_slides(pptx_bytes)
    if slide_count > max_slides:
        raise ValueError(
            f"Deck has {slide_count} slides. The upload limit is {max_slides} slides; "
            "reduce the deck before submitting."
        )
    if slide_count == 0:
        raise ValueError("PowerPoint presentation contains no slides")

    office = shutil.which("soffice") or shutil.which("libreoffice")
    if office is None:
        raise RuntimeError("LibreOffice is required to render PowerPoint slides")

    with tempfile.TemporaryDirectory(prefix="venturelens-pptx-") as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "deck.pptx"
        source.write_bytes(pptx_bytes)
        profile_uri = (tmp_path / "libreoffice-profile").as_uri()
        _run([
            office, f"-env:UserInstallation={profile_uri}", "--headless",
            "--convert-to", "pdf", "--outdir", str(tmp_path),
            str(source),
        ], timeout=max(180, slide_count * 20))
        pdf_path = tmp_path / "deck.pdf"
        if not pdf_path.exists():
            raise RuntimeError("LibreOffice could not convert the PowerPoint presentation")
        parsed = parse_deck(pdf_path.read_bytes(), dpi=dpi, max_pages=max_slides)

    parsed.unit_label = "Slide"
    return parsed
