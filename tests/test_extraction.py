from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfWriter

from src.extraction.document_parser import count_pdf_pages, parse_deck
from src.extraction.extractor import extract_fields
from src.extraction.presentation_parser import count_pptx_slides, parse_presentation


SAMPLE = (
    "Founded in 2021. Team of 12 employees. Annual revenue: $600K. "
    "Cash on hand: $100K. Seeking $500K through a SAFE."
)


class ExtractionTests(unittest.TestCase):
    def assert_sample_fields(self, fields):
        self.assertEqual(fields["founded"]["value"], "2021-01-01")
        self.assertEqual(fields["employees"]["value"], 12)
        self.assertEqual(fields["revenue_recent_usd"]["value"], 600_000)
        self.assertEqual(fields["cash_recent_usd"]["value"], 100_000)
        self.assertEqual(fields["target_amount_usd"]["value"], 500_000)
        self.assertEqual(fields["security_type"]["value"], "safe")

    def test_structured_text_extraction_keeps_source(self):
        fields = extract_fields([SAMPLE])
        self.assert_sample_fields(fields)
        self.assertEqual(fields["employees"]["source"], "Deck page 1")
        self.assertIn("12 employees", fields["employees"]["evidence"])

    def test_slide_source_label(self):
        fields = extract_fields([SAMPLE], source_label="Deck slide")
        self.assertEqual(fields["employees"]["source"], "Deck slide 1")

    @unittest.skipUnless(shutil.which("soffice") or shutil.which("libreoffice"),
                         "LibreOffice is required")
    def test_pptx_is_converted_and_extracted(self):
        try:
            from pptx import Presentation
        except ImportError:
            self.skipTest("python-pptx is required to create the test fixture")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.pptx"
            deck = Presentation()
            slide = deck.slides.add_slide(deck.slide_layouts[5])
            box = slide.shapes.add_textbox(100, 100, 8_000_000, 3_000_000)
            box.text_frame.text = SAMPLE
            deck.save(path)
            self.assertEqual(count_pptx_slides(path.read_bytes()), 1)
            parsed = parse_presentation(path.read_bytes())
            self.assertEqual(parsed.unit_label, "Slide")
            self.assertIn("Founded in 2021", parsed.pages[0])
            self.assert_sample_fields(extract_fields(parsed.pages, source_label="Deck slide"))

    def test_page_limit_can_be_checked_before_ocr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forty-pages.pdf"
            writer = PdfWriter()
            for _ in range(40):
                writer.add_blank_page(width=612, height=792)
            with path.open("wb") as stream:
                writer.write(stream)
            self.assertEqual(count_pdf_pages(path.read_bytes()), 40)

            too_long = Path(tmp) / "forty-one-pages.pdf"
            writer.add_blank_page(width=612, height=792)
            with too_long.open("wb") as stream:
                writer.write(stream)
            with self.assertRaisesRegex(ValueError, "upload limit is 40 pages"):
                parse_deck(too_long.read_bytes(), max_pages=40)

    @unittest.skipUnless(shutil.which("pdftoppm") and shutil.which("tesseract"),
                         "Poppler and Tesseract are required")
    def test_image_only_pdf_is_rendered_and_ocr_scanned(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image-only.pdf"
            image = Image.new("RGB", (1600, 1000), "white")
            draw = ImageDraw.Draw(image)
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 48)
            except OSError:
                font = ImageFont.load_default(size=48)
            for i, line in enumerate(SAMPLE.split(". ")):
                draw.text((80, 80 + i * 120), line, fill="black", font=font)
            image.save(path, "PDF", resolution=150)

            parsed = parse_deck(path.read_bytes())
            self.assertEqual(parsed.ocr_pages, [1])
            fields = extract_fields(parsed.pages)
            self.assert_sample_fields(fields)


if __name__ == "__main__":
    unittest.main()
