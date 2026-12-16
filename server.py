# -*- coding: utf-8 -*-
"""Garment recolor tool - local web service."""
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from core import ai_edit, color_local

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.json"
OUT_DIR = ROOT / "output"
IN_DIR = ROOT / "input"
OUT_DIR.mkdir(exist_ok=True)
IN_DIR.mkdir(exist_ok=True)


def _default_config() -> dict:
    """Minimal built-in fallback used when no config file exists at all."""
    return {"port": 8766, "ai_backend": "doubao", "ai": {}}


def load_config() -> dict:
    """Load config.json; when it is missing, fall back to config.example.json,
    else to built-in defaults. Never auto-creates a file."""
    for path in (CONFIG_PATH, ROOT / "config.example.json"):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
    return _default_config()


def save_config(cfg: dict):
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


app = FastAPI(title="Garment Recolor Tool")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.mount("/output", StaticFiles(directory=OUT_DIR), name="output")
app.mount("/input", StaticFiles(directory=IN_DIR), name="input")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    cfg = load_config()
    backend = cfg.get("ai_backend", "doubao")
    has_key = bool(cfg.get("ai", {}).get(backend, {}).get("api_key"))
    return {"ok": True, "backend": backend, "ai_key_ready": has_key}


@app.get("/api/config")
def get_config():
    """Return the config with every ai.*.api_key masked (empty string) and a
    has_key flag per backend, so keys never leave the server."""
    cfg = load_config()
    for backend in (cfg.get("ai") or {}).values():
        if isinstance(backend, dict):
            backend["has_key"] = bool(backend.get("api_key"))
            backend["api_key"] = ""
    return cfg


@app.post("/api/config")
def post_config(cfg: dict):
    """Save config. An empty/missing ai.*.api_key keeps the stored value, so
    a round-trip of the masked GET response can never wipe real keys."""
    old = load_config()
    merged = {**old, **{k: v for k, v in cfg.items() if k != "ai"}}
    merged_ai = {k: dict(v) for k, v in (old.get("ai") or {}).items()}
    for name, sub in (cfg.get("ai") or {}).items():
        if not isinstance(sub, dict):
            continue
        sub = {k: v for k, v in sub.items() if k != "has_key"}
        key = sub.get("api_key")
        if not isinstance(key, str) or not key.strip():
            sub.pop("api_key", None)  # empty/missing -> keep stored value
        merged_ai[name] = {**merged_ai.get(name, {}), **sub}
    merged["ai"] = merged_ai
    save_config(merged)
    return {"ok": True}


SAFE_NAME = re.compile(r'[\\/:*?"<>|\s]+')
HEX_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})")


def safe_name(s: str, fallback: str) -> str:
    s = SAFE_NAME.sub("_", (s or "").strip()) or fallback
    return s[:40]


MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # keep in sync with the 20MB hint in static/index.html


def _read_upload(f: UploadFile):
    """Return (decoded image, raw bytes)."""
    raw = f.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"image too large: {f.filename} "
                         f"(limit is {MAX_UPLOAD_BYTES // (1024 * 1024)}MB)")
    data = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot parse image: {f.filename} (jpg/png/webp supported)")
    if img.ndim == 2:  # single-channel grayscale: normalize so channel indexing works downstream
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img, raw


@app.post("/api/recolor")
def recolor(  # sync on purpose: cv2 + blocking requests run in FastAPI's threadpool
    files: list[UploadFile] = File(...),
    colors: str = Form(...),          # JSON: [{"name": "army green", "hex": "#4B5320"}]
    engine: str = Form("local"),      # local / ai
    mode: str = Form("base"),         # base = base color only / full = whole garment
    src_hex: str = Form(""),
    tolerance: int = Form(18),
    bg_hex: str = Form(""),
    highlight: float = Form(0.35),
    backend: str = Form(""),
):
    try:
        color_list = json.loads(colors)
        assert isinstance(color_list, list) and color_list, "pick at least one target color"
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid colors parameter"}, 400)
    tolerance = max(6, min(60, int(tolerance)))
    highlight = max(0.0, min(0.8, float(highlight)))

    cfg = load_config()
    backend = backend or cfg.get("ai_backend", "doubao")
    results = []

    for f in files:
        stem = safe_name(Path(f.filename).stem, "img")
        src_url = None
        try:
            img, raw = _read_upload(f)
            src_img = img[..., :3]
            ok, enc = cv2.imencode(".jpg", src_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise ValueError("image encoding failed")
            src_bytes = enc.tobytes()
            suffix = (Path(f.filename).suffix or ".jpg").lower()
            if suffix not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                suffix = ".jpg"
            (IN_DIR / f"{stem}{suffix}").write_bytes(raw)
            src_url = f"/input/{stem}{suffix}"
        except ValueError as e:
            results.append({"ok": False, "src": f.filename, "error": str(e)})
            continue

        for c in color_list:
            cname = str(c.get("name", "")).strip() or "color"
            chex = str(c.get("hex", "")).strip()
            if not HEX_RE.fullmatch(chex):
                results.append({"ok": False, "src": f.filename, "color": cname,
                                "error": f"invalid hex color: {chex or '(empty)'}"})
                continue
            out_name = f"{stem}_{safe_name(cname, chex.lstrip('#'))}.jpg"
            out_path = OUT_DIR / out_name
            try:
                if engine == "ai":
                    prompt = ai_edit.build_prompt(cname, chex, mode)
                    out_bytes = ai_edit.recolor_ai(src_bytes, prompt,
                                                   {**cfg["ai"][backend], "backend": backend})
                    out_path.write_bytes(out_bytes)
                else:
                    out = color_local.recolor(img, mode, chex, src_hex or None,
                                              tolerance, bg_hex or None, highlight)
                    ok2, enc2 = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    out_path.write_bytes(enc2.tobytes())
                results.append({"ok": True, "src": f.filename, "color": cname,
                                "hex": chex, "file": out_name,
                                "url": f"/output/{out_name}", "src_url": src_url})
            except Exception as e:
                results.append({"ok": False, "src": f.filename, "color": cname,
                                "error": str(e)})
    return {"ok": True, "results": results}


if __name__ == "__main__":
    import uvicorn
    import webbrowser

    port = load_config().get("port", 8766)
    if os.environ.get("NO_BROWSER") != "1":  # set by tests/CI to avoid opening a browser
        webbrowser.open(f"http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
