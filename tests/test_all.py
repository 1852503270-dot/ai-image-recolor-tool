# -*- coding: utf-8 -*-
"""Full test suite for the garment recolor tool (28 checks).

Runs core color-math checks, then boots the FastAPI server as a subprocess
and exercises the HTTP API end to end. Results are appended to
tests/result.txt.

    python tests/test_all.py
"""
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import cv2

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
TMP = BASE / "tests"
TMP.mkdir(exist_ok=True)

_log = open(TMP / "result.txt", "w", encoding="utf-8")
sys.stdout = _log
sys.stderr = _log

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name +
          (("  | " + str(detail)) if (detail and not cond) else ""))


# ---------- build synthetic test images ----------
def make_tshirt(bgr_body, bg=245, with_alpha=False):
    img = np.full((800, 800, (4 if with_alpha else 3)), bg, np.uint8)
    pts = np.array([[300, 180], [500, 180], [560, 240], [640, 420], [580, 470],
                    [520, 380], [520, 640], [280, 640], [280, 380], [220, 470],
                    [160, 420], [240, 240]], np.int32)
    cv2.fillPoly(img, [pts], bgr_body)
    for x in range(280, 520, 24):  # fabric folds
        cv2.line(img, (x, 200), (x, 630), tuple(int(c * 0.85) for c in bgr_body), 6)
    cv2.rectangle(img, (350, 280), (450, 380), (250, 250, 250), -1)  # white print
    cv2.putText(img, "LOGO", (352, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2)
    if with_alpha:
        img[..., 3] = 255
    return img


red_tee = make_tshirt((45, 45, 200))                        # red tee, white print
gray_tee = make_tshirt((120, 120, 120))                     # grayscale tee
white_tee = make_tshirt((248, 248, 250))                    # white tee
blue_bg = np.full((800, 800, 3), (210, 170, 140), np.uint8)  # light-blue background
cv2.fillPoly(blue_bg, [np.array([[300, 180], [500, 180], [560, 240], [640, 420],
                                 [580, 470], [520, 380], [520, 640], [280, 640],
                                 [280, 380], [220, 470], [160, 420], [240, 240]], np.int32)],
             (45, 45, 200))
alpha_tee = make_tshirt((45, 45, 200), with_alpha=True)     # transparent background

paths = {}
for name, img, ext in [("red.jpg", red_tee, ".jpg"), ("gray.png", gray_tee, ".png"),
                       ("white.png", white_tee, ".png"), ("bluebg.png", blue_bg, ".png"),
                       ("alpha.png", alpha_tee, ".png")]:
    p = str(TMP / name)
    cv2.imencode(ext, img)[1].tofile(p)
    paths[name] = p
bad_path = str(TMP / "bad.jpg")
open(bad_path, "wb").write(b"not-an-image")

from core import color_local, ai_edit  # noqa: E402

# ---------- core checks ----------
print("===== CORE =====")
try:
    out = color_local.recolor(red_tee, "base", "#376BAF")
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    body_h = hsv[300:600, 300:500, 0].mean()
    logo_s = hsv[300:360, 360:440, 1].mean()
    bg_v = out[:30, :30].mean()
    check("core/base red->blue (body hue)", abs(body_h - 107) < 15, body_h)
    check("core/base white print kept (S<40)", logo_s < 40, logo_s)
    check("core/base background untouched", abs(bg_v - 245) < 3, bg_v)
except Exception as e:
    check("core/base red->blue", False, e)

try:
    out = color_local.recolor(red_tee, "full", "#4B5320")
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    body_h = hsv[300:600, 300:500, 0].mean()
    logo_s = hsv[300:360, 360:440, 1].mean()
    check("core/full army-green tint (body hue)", abs(body_h - 35) < 12, body_h)
    check("core/full print follows tint (S>20)", logo_s > 20, logo_s)
except Exception as e:
    check("core/full army-green tint", False, e)

try:
    out = color_local.recolor(red_tee, "base", "#7B1E2B", src_hex="#C82D2D")
    check("core/base manual source color", out is not None)
except Exception as e:
    check("core/base manual source color", False, e)

try:
    color_local.recolor(gray_tee, "base", "#376BAF")
    check("core/gray base should fail (low saturation)", False, "no error raised")
except ValueError as e:
    check("core/gray base should fail (low saturation)",
          "dominant color" in str(e) or "source color" in str(e))
except Exception as e:
    check("core/gray base should fail (low saturation)", False, type(e))

try:
    out = color_local.recolor(gray_tee, "full", "#4B5320")
    check("core/gray full tint works", out is not None)
except Exception as e:
    check("core/gray full tint works", False, e)

try:
    out = color_local.recolor(alpha_tee, "base", "#376BAF")
    check("core/transparent PNG flattened to white bg", out.ndim == 2 or out.shape[2] == 3)
except Exception as e:
    check("core/transparent PNG flattened to white bg", False, e)

try:
    out = color_local.recolor(blue_bg, "base", "#C8102E")   # non-white solid background
    check("core/solid background detection", out is not None)
except Exception as e:
    check("core/solid background detection", False, e)

try:
    color_local.recolor(white_tee, "base", "#376BAF")
    check("core/white garment base should fail (no chroma)", False, "no error raised")
except ValueError:
    check("core/white garment base should fail (no chroma)", True)
except Exception as e:
    check("core/white garment base should fail (no chroma)", False, type(e))

try:
    ai_edit.recolor_ai(b"x", "p", {"backend": "doubao", "api_key": "", "model": "m", "base_url": "u"})
    check("core/AI missing key error is clear", False, "no error raised")
except Exception as e:
    check("core/AI missing key error is clear", "API key" in str(e), e)

# ---------- HTTP checks (server booted inside this script) ----------
print("===== HTTP =====")
import requests  # noqa: E402
U = "http://127.0.0.1:8766"
os.environ.setdefault("NO_BROWSER", "1")  # the subprocess server must not open a browser
proc = subprocess.Popen([sys.executable, str(BASE / "server.py")], cwd=str(BASE))
up = False
for _ in range(40):
    time.sleep(0.5)
    try:
        if requests.get(f"{U}/api/health", timeout=2).json()["ok"]:
            up = True
            break
    except Exception:
        pass
check("http/server self-start", up)
if not up:
    print("server failed to start, aborting")
    _log.flush()
    sys.exit(1)

r = requests.get(f"{U}/api/health", timeout=10)
check("http/health", r.status_code == 200 and r.json()["ok"])
r = requests.get(f"{U}/", timeout=10)
check("http/index page has v1.1 UI", "v1.1" in r.text)


def recolor_req(files_spec, **kw):
    data = {"engine": "local", "mode": "base", "tolerance": "18",
            "src_hex": "", "bg_hex": "", "highlight": "0.35", "backend": "doubao", **kw}
    fs = []
    for spec in files_spec:
        path, fn = spec
        fs.append(("files", (fn, open(path, "rb"), "image/jpeg")))
    r = requests.post(f"{U}/api/recolor", files=fs, data=data, timeout=60)
    return r


r = recolor_req([(paths["red.jpg"], "red_tee.jpg")],
                colors=json.dumps([{"name": "army green", "hex": "#4B5320"},
                                   {"name": "haze blue", "hex": "#7A9EBF"}]), mode="full")
d = r.json()
check("http/one image two colors", r.status_code == 200 and
      sum(1 for x in d["results"] if x["ok"]) == 2, d)
ok_res = [x for x in d["results"] if x["ok"]][0]
check("http/result carries src_url", ok_res.get("src_url", "").startswith("/input/"), ok_res)
r2 = requests.get(U + ok_res["url"], timeout=10)
check("http/output served statically", r2.status_code == 200)
r3 = requests.get(U + ok_res["src_url"], timeout=10)
check("http/input archive served", r3.status_code == 200)

r = recolor_req([(paths["red.jpg"], "a.jpg"), (paths["alpha.png"], "b.png")],
                colors=json.dumps([{"name": "navy", "hex": "#1F2A44"}]))
d = r.json()
check("http/multi-file batch", r.status_code == 200 and
      sum(1 for x in d["results"] if x["ok"]) == 2, d)

r = recolor_req([(paths["red.jpg"], "c.jpg")], colors=json.dumps([{"name": "x", "hex": "ZZZZ"}]))
check("http/invalid hex rejected", r.json()["results"][0]["ok"] is False and
      "invalid hex" in r.json()["results"][0].get("error", ""))

r = recolor_req([(paths["red.jpg"], "d.jpg")], colors=json.dumps([]))
check("http/empty colors returns 400", r.status_code == 400)

r = requests.post(f"{U}/api/recolor",
                  files={"files": ("e.jpg", open(bad_path, "rb"), "image/jpeg")},
                  data={"colors": json.dumps([{"name": "black", "hex": "#1A1A1A"}]),
                        "engine": "local", "mode": "full"}, timeout=30)
check("http/corrupt image fails gracefully", r.status_code == 200 and
      r.json()["results"][0]["ok"] is False)

r = recolor_req([(paths["gray.png"], "gray.png")],
                colors=json.dumps([{"name": "army green", "hex": "#4B5320"}]), mode="full")
check("http/gray full mode produces output", r.json()["results"][0]["ok"], r.json()["results"][0])

r = recolor_req([(paths["gray.png"], "gray.png")],
                colors=json.dumps([{"name": "army green", "hex": "#4B5320"}]), mode="base")
gr = r.json()["results"][0]
check("http/gray base error has guidance", gr["ok"] is False and
      ("dominant color" in gr.get("error", "") or "source color" in gr.get("error", "")), gr)

# config API (masked read / empty-keeps-old write) + AI-without-key error path.
# All mutations happen under a file-level backup so the user's real keys are
# always restored afterwards - never wiped through the API.
cfg_path = BASE / "config.json"
_cfg_bak = cfg_path.read_bytes() if cfg_path.exists() else None
try:
    cfg = requests.get(f"{U}/api/config", timeout=10).json()
    doubao = cfg["ai"]["doubao"]
    requests.post(f"{U}/api/config", json={"ai": {"doubao": {"api_key": "test_key_123"}}}, timeout=10)
    on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
    requests.post(f"{U}/api/config", json={"ai": {"doubao": {"api_key": ""}}}, timeout=10)
    on_disk2 = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg2 = requests.get(f"{U}/api/config", timeout=10).json()
    check("http/config masked read & empty-keeps-old write",
          doubao.get("api_key") == "" and isinstance(doubao.get("has_key"), bool)
          and on_disk["ai"]["doubao"]["api_key"] == "test_key_123"
          and on_disk2["ai"]["doubao"]["api_key"] == "test_key_123"
          and cfg2["ai"]["doubao"]["api_key"] == ""
          and cfg2["ai"]["doubao"]["has_key"] is True,
          {"get": doubao, "disk": on_disk["ai"]["doubao"], "disk2": on_disk2["ai"]["doubao"]})

    # make sure no doubao key is configured for the next check
    disk = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {"ai": {}}
    disk.setdefault("ai", {}).setdefault("doubao", {})["api_key"] = ""
    cfg_path.write_text(json.dumps(disk, ensure_ascii=False, indent=2), encoding="utf-8")

    # AI engine without a key: clear error path
    r = requests.post(f"{U}/api/recolor",
                      files={"files": ("f.jpg", open(paths["red.jpg"], "rb"), "image/jpeg")},
                      data={"colors": json.dumps([{"name": "black", "hex": "#1A1A1A"}]),
                            "engine": "ai", "mode": "full", "backend": "doubao"}, timeout=30)
    gr = r.json()["results"][0]
    check("http/AI without key errors clearly", gr["ok"] is False and
          "API key" in gr.get("error", ""), gr)
finally:
    if _cfg_bak is None:
        cfg_path.unlink(missing_ok=True)
    else:
        cfg_path.write_bytes(_cfg_bak)

# tolerance clamping at the boundary
r = recolor_req([(paths["red.jpg"], "g.jpg")],
                colors=json.dumps([{"name": "black", "hex": "#1A1A1A"}]), tolerance="999")
check("http/out-of-range tolerance does not crash", r.status_code == 200)

print(f"\n===== SUMMARY: {len(PASS)} PASS / {len(FAIL)} FAIL =====")
if FAIL:
    print("failed:", FAIL)
proc.terminate()
try:
    proc.wait(timeout=5)
except Exception:
    proc.kill()
_log.flush()
if FAIL:
    sys.exit(1)  # non-zero exit so CI notices failed checks
