# AI Image Recolor Tool

A desktop tool that **recolors garment regions in product photos** using generative AI — region-aware, batch-capable, with a polished GUI and **28 automated tests covering the full pipeline**.

![demo](screenshots/demo_before_after.png)
<!-- 示例图为AI生成演示素材；【主人填：后续可替换为10秒录屏GIF（拖图→选色→结果） -->

## What it does

- **Region-aware recoloring** — changes garment color while preserving fabric texture, folds and shadows; background and model stay untouched
- **Batch mode** — queue multiple images, process with progress feedback, auto-save results
- **GUI (v1.1 redesign)** — clean workflow: drop image → pick target color → preview → export
- **Test-covered** — 28/28 automated tests passing: I/O, color mapping, queue handling, API failure retry

## Tech stack

`Python` · `【主人填：GUI框架，PySide6 / PyQt / Tkinter】` · `OpenAI-compatible image generation API`

## Key numbers

| Metric | Value |
|---|---|
| Automated tests | 28/28 passing |
| Version | v1.1 (UI redesign shipped) |
| Batch mode | queue + progress + auto-save |

## Project layout

```
├── src/
│   ├── recolor.py        # core recolor logic + prompt building
│   ├── batch.py          # queue processing
│   ├── gui.py            # desktop UI
│   └── tests/            # 28 automated tests
├── screenshots/
├── requirements.txt
└── .env.example
```

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env   # add your image API key
python src/gui.py
```

---
*Note: demo images are AI-generated samples; no client or personal photos included.*
