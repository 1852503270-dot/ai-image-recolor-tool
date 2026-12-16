"""AI recolor backend adapters: Doubao Seedream (Volcengine Ark) /
OpenAI gpt-image-1 / Gemini.

Unified entry: recolor_ai(img_bytes, prompt, cfg) -> img_bytes
cfg shape (config.json -> ai.<backend>, plus the backend name):
  {"backend": "doubao", "api_key": "...", "model": "...", "base_url": "..."}
"""
import base64
import io

import requests

TIMEOUT = 300


def build_prompt(target_color_name: str, target_hex: str, mode: str) -> str:
    color = f"{target_color_name} (hex {target_hex})"
    if mode == "base":
        return (
            f"Change the fabric base color of this garment to {color}. "
            "Strictly preserve the design, pattern, shape, position, size and original colors of all prints "
            "on the garment - the print colors must not change at all; "
            "preserve the garment's cut, silhouette, folds, lighting and fabric texture; "
            "the background, model, pose, composition and image size must stay exactly the same. "
            "Do not modify anything in the image other than the fabric base color."
        )
    return (
        f"Change the fabric base color of this garment to {color}, and re-color the prints "
        "into a palette that harmonizes with the new base color. "
        "Strictly preserve the original design, pattern, shape, position and size of all prints - "
        "no print detail may be lost or altered; "
        "preserve the garment's cut, silhouette, folds, lighting and fabric texture; "
        "the background, model, pose, composition and image size must stay exactly the same. "
        "Do not modify anything in the image other than the colors of the garment and its prints."
    )


def _data_url(img_bytes: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64," + base64.b64encode(img_bytes).decode()


def _download(url: str) -> bytes:
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    return r.content


def _parse_json(r: requests.Response, backend: str) -> dict:
    """Check the HTTP status before parsing, with readable errors for both
    non-2xx responses and non-JSON error pages."""
    if r.status_code // 100 != 2:
        raise RuntimeError(f"{backend} API error {r.status_code}: {r.text[:200]}")
    try:
        return r.json()
    except ValueError:
        raise RuntimeError(f"{backend} returned non-JSON response "
                           f"(HTTP {r.status_code}): {r.text[:200]}")


def _doubao(img_bytes: bytes, prompt: str, cfg: dict) -> bytes:
    """Volcengine Ark Seedream image editing (images/generations + image param)."""
    payload = {
        "model": cfg["model"],
        "prompt": prompt,
        "image": [_data_url(img_bytes)],
        "response_format": "url",
        "size": "adaptive",
        "watermark": False,
    }
    r = requests.post(
        cfg["base_url"],
        json=payload,
        headers={"Authorization": f"Bearer {cfg['api_key']}"},
        timeout=TIMEOUT,
    )
    data = _parse_json(r, "Doubao")
    item = (data.get("data") or [{}])[0]
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"])
    if item.get("url"):
        return _download(item["url"])
    raise RuntimeError(f"Doubao returned no image: {data}")


def _openai(img_bytes: bytes, prompt: str, cfg: dict) -> bytes:
    """OpenAI gpt-image-1 edits endpoint."""
    r = requests.post(
        cfg["base_url"],
        files={"image": ("input.jpg", io.BytesIO(img_bytes), "image/jpeg")},
        data={"model": cfg["model"], "prompt": prompt, "n": "1", "size": "auto"},
        headers={"Authorization": f"Bearer {cfg['api_key']}"},
        timeout=TIMEOUT,
    )
    data = _parse_json(r, "OpenAI")
    b64 = (data.get("data") or [{}])[0].get("b64_json")
    if not b64:
        raise RuntimeError(f"OpenAI returned no image: {data}")
    return base64.b64decode(b64)


def _gemini(img_bytes: bytes, prompt: str, cfg: dict) -> bytes:
    """Gemini 2.5 Flash Image."""
    url = f"{cfg['base_url']}/{cfg['model']}:generateContent?key={cfg['api_key']}"
    payload = {
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": "image/jpeg",
                                 "data": base64.b64encode(img_bytes).decode()}},
                {"text": prompt},
            ]
        }]
    }
    r = requests.post(url, json=payload, timeout=TIMEOUT)
    data = _parse_json(r, "Gemini")
    parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
    for p in parts:
        inline = p.get("inline_data") or {}
        if inline.get("data"):
            return base64.b64decode(inline["data"])
    raise RuntimeError(f"Gemini returned no image: {data}")


_BACKENDS = {"doubao": _doubao, "openai": _openai, "gemini": _gemini}


def recolor_ai(img_bytes: bytes, prompt: str, cfg: dict) -> bytes:
    name = cfg.get("backend", "doubao")
    fn = _BACKENDS.get(name)
    if not fn:
        raise ValueError(f"unknown AI backend: {name} (supported: doubao/openai/gemini)")
    if not cfg.get("api_key"):
        raise ValueError(f"API key for {name} is not configured - set it in Settings, "
                         "or switch to the local recolor engine")
    try:
        return fn(img_bytes, prompt, cfg)
    except requests.Timeout:
        raise RuntimeError(f"{name} API timed out ({TIMEOUT}s); retry or switch backend")
    except requests.RequestException as e:
        raise RuntimeError(f"{name} request failed: {e}")
