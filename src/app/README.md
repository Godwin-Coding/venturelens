# VentureLens Streamlit MVP

From the `venturelens` directory:

```bash
pip install -r requirements.txt
streamlit run src/app/app.py
```

The app currently supports:

- multiple PDF/PPTX pitch-deck uploads and text preview;
- optional analyst notes and pasted pitch transcripts;
- the model-compatible startup questionnaire;
- calibrated follow-on probability, bootstrap range and key influences;
- editable bear, base and bull revenue-growth scenarios;
- versioned Damodaran industry EV/Sales defaults and live FRED loading;
- ROI per dollar with ownership and dilution assumptions;
- completeness-adjusted fractional-Kelly investment sizing with caps;
- funding-allocation validation and deterministic warnings;
- BM25 or optional BM25+dense FAISS evidence retrieval and a cited memo;
- separate confidence measures for prediction range, completeness, verification and evidence coverage;
- explicit local SQLite audit records without raw deck storage.

Deck extraction prefills supported questionnaire fields for review. Growth, exit multiples,
dilution and Kelly settings are editable assumptions rather than ML forecasts. Investment amounts
are scenario-dependent decision support, not financial advice.

## Deck extraction

Pitch decks are rendered with Poppler and OCR-scanned locally with Tesseract. On macOS:

```bash
brew install poppler tesseract
```

The local extractor prefills explicitly supported fields and keeps page evidence. Optional
multimodal extraction for charts and visually complex slides requires `OPENAI_API_KEY`, an
explicit consent checkbox in the app, and optionally `VENTURELENS_VISION_MODEL`. Deck images
are not sent externally unless that checkbox is enabled.

For a local environment file:

```bash
cp .env.example .env
```

Then replace the placeholder in `.env`. The real `.env` file is ignored by Git.
