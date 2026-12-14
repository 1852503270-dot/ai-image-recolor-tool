# AI Image Recolor Tool

A local web app that **recolors garments in product photos** — change only the fabric color while print designs, shapes and placement stay intact, and the background, model, pose, lighting and composition are never touched. Built for e-commerce SKU image production.

![demo](screenshots/demo_before_after.png)
<!-- Sample image is AI-generated demo material. TODO(owner): replace with a 10s GIF (drop image -> pick color -> result) -->

## What it does

- **Dual engine**
  - **Local engine (no API key)** — OpenCV hue-window recoloring for white/solid-background product shots; instant and deterministic
  - **AI engine** — generative image editing for model shots and complex backgrounds; best semantic quality
- **Two recolor scopes**
  - *Base color only* — pattern/print keeps its original colors; only the fabric base color changes (hue-window replacement, prints with a different hue are untouched automatically)
  - *Full garment* — base and prints both move into the target color family while luminance structure (design, folds, texture) is fully preserved
- **Batch pipeline** — multiple images × multiple colors in one request, results saved per color
- **Background auto-detection** — white / solid color / transparent backgrounds detected via edge-connected components (avoids eating white areas *on* the garment)
- **Test-covered** — 28 automated checks: core color math, background detection, error paths, full HTTP API round-trip

## Tech stack

`Python` · `FastAPI` · `OpenCV` · `Vanilla JS frontend` · `OpenAI-compatible image generation API (Doubao Seedream / gpt-image-1 / Gemini backends)`

## Key numbers

| Metric | Value |
|---|---|
| Automated tests | 28/28 passing |
| AI backends | 3 (Doubao Seedream, OpenAI, Gemini) |
| Local engine | no API key needed |

## Project layout

```
├── server.py               # FastAPI app: /api/recolor, /api/config, static hosting
├── core/
│   ├── color_local.py      # local recolor engine (OpenCV, hue-window + luminance-preserving tint)
│   └── ai_edit.py          # AI backend adapters + prompt building
├── static/index.html       # browser UI (drop image, pick colors, preview, export)
├── tests/test_all.py       # 28 automated checks (core + HTTP, self-hosted server)
├── demo.py                 # offline demo: synthetic garment -> recolor -> save
├── config.example.json     # copy to config.json, fill API keys if using AI engine
├── requirements.txt
└── screenshots/
```

## Quick start

```bash
pip install -r requirements.txt
cp config.example.json config.json   # optional: add an image API key for the AI engine
python server.py                     # opens http://127.0.0.1:8766 in your browser
```

Offline sanity check (no server, no key):

```bash
python demo.py
```

Run the test suite (starts the server itself, writes results to tests/result.txt):

```bash
python tests/test_all.py
```

## Notes

- The local engine is designed for solid-background product shots / flat-lay images; use the AI engine for model shots with complex backgrounds.
- White/gray/black garments have no dominant hue — use *full garment* mode for those.
- API keys are stored only in local `config.json`; nothing is uploaded anywhere except the image provider you configure.

---
*Note: demo images are AI-generated samples; no client or personal photos included.*
