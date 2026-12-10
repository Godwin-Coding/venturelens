"""Page-aware PDF parsing with local OCR fallback."""
from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class ParsedDeck:
    pages: list[str]
    page_images: list[bytes]
    ocr_pages: list[int]
    warnings: list[str]
    unit_label: str = "Page"

    @property
    def full_text(self) -> str:
        return "\n\n".join(
            f"[{self.unit_label} {i}]\n{text}" for i, text in enumerate(self.pages, 1) if text.strip()
        )


@dataclass
class CompressedPDF:
    data: bytes
    original_bytes: int
    compressed_bytes: int
    compressed: bool


def count_pdf_pages(pdf_bytes: bytes) -> int:
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("Uploaded file is not a valid PDF")
    return len(PdfReader(io.BytesIO(pdf_bytes)).pages)


def compress_pdf(pdf_bytes: bytes, target_bytes: int = 25 * 1024 * 1024) -> CompressedPDF:
    """Raster-compress a large deck while preserving its page count and OCR readability."""
    original_size = len(pdf_bytes)
    if original_size <= target_bytes:
        return CompressedPDF(pdf_bytes, original_size, original_size, False)
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("Poppler pdftoppm is required for automatic PDF compression")

    from PIL import Image

    original_pages = count_pdf_pages(pdf_bytes)
    best = pdf_bytes
    # First pass favours readability; the second is used only if necessary.
    for dpi, quality in ((140, 78), (110, 65)):
        with tempfile.TemporaryDirectory(prefix="venturelens-compress-") as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "source.pdf"
            source.write_bytes(pdf_bytes)
            prefix = tmp_path / "page"
            _run([
                "pdftoppm", "-jpeg", "-r", str(dpi), "-jpegopt", f"quality={quality}",
                str(source), str(prefix),
            ], timeout=max(180, original_pages * 20))
            paths = sorted(
                tmp_path.glob("page-*.jpg"),
                key=lambda path: int(path.stem.rsplit("-", 1)[-1]),
            )
            if len(paths) != original_pages:
                raise RuntimeError("PDF compressor did not render every page")
            images = [Image.open(path).convert("RGB") for path in paths]
            output = io.BytesIO()
            images[0].save(
                output, format="PDF", save_all=True, append_images=images[1:],
                resolution=dpi, quality=quality, optimize=True,
            )
            for image in images:
                image.close()
            candidate = output.getvalue()
            if count_pdf_pages(candidate) != original_pages:
                raise RuntimeError("Compressed PDF page count does not match the original")
            if len(candidate) < len(best):
                best = candidate
            if len(best) <= target_bytes:
                break

    return CompressedPDF(best, original_size, len(best), True)


def _run(command: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(command, check=True, capture_output=True, timeout=timeout)


def parse_deck(pdf_bytes: bytes, dpi: int = 180, max_pages: int = 40) -> ParsedDeck:
    """Extract selectable text, render every page, and OCR visual page content locally."""
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("Uploaded file is not a valid PDF")
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("Poppler pdftoppm is required for page rendering")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    if len(reader.pages) > max_pages:
        raise ValueError(
            f"Deck has {len(reader.pages)} pages. The upload limit is {max_pages} pages; "
            "reduce the deck before submitting."
        )
    selectable = [(page.extract_text() or "").strip() for page in reader.pages]
    warnings: list[str] = []
    ocr_pages: list[int] = []

    with tempfile.TemporaryDirectory(prefix="venturelens-deck-") as tmp:
        tmp_path = Path(tmp)
        pdf_path = tmp_path / "deck.pdf"
        pdf_path.write_bytes(pdf_bytes)
        prefix = tmp_path / "page"
        _run([
            "pdftoppm", "-png", "-r", str(dpi), "-f", "1", "-l", str(len(reader.pages)),
            str(pdf_path), str(prefix),
        ], timeout=max(120, len(reader.pages) * 15))
        image_paths = sorted(
            tmp_path.glob("page-*.png"),
            key=lambda path: int(path.stem.rsplit("-", 1)[-1]),
        )
        if len(image_paths) != len(reader.pages):
            raise RuntimeError("PDF renderer did not produce one image per page")
        images = [path.read_bytes() for path in image_paths]

        if shutil.which("tesseract") is None:
            warnings.append("Tesseract is not installed; image OCR was skipped")
            return ParsedDeck(selectable, images, ocr_pages, warnings)

        pages: list[str] = []
        for page_number, (normal_text, image_path) in enumerate(zip(selectable, image_paths), 1):
            try:
                result = _run([
                    "tesseract", str(image_path), "stdout", "--psm", "6", "-l", "eng"
                ], timeout=90)
                ocr_text = result.stdout.decode("utf-8", errors="replace").strip()
                if ocr_text:
                    ocr_pages.append(page_number)
                # Preserve selectable text and append OCR only when it adds visual content.
                if normal_text and ocr_text and ocr_text.lower() not in normal_text.lower():
                    combined = normal_text + "\n[OCR visual text]\n" + ocr_text
                else:
                    combined = normal_text or ocr_text
                pages.append(combined.strip())
            except (subprocess.SubprocessError, OSError) as exc:
                warnings.append(f"OCR failed on page {page_number}: {exc}")
                pages.append(normal_text)

    return ParsedDeck(pages, images, ocr_pages, warnings)
