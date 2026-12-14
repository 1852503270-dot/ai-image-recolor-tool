"""Offline demo for the local recolor engine — no server, no API key.

Draws a synthetic red T-shirt (with a white print), then:
1. base mode  -> recolor fabric to blue, print stays white
2. full mode  -> tint whole garment to army green, print follows

Outputs are saved to demo_output/ for inspection.

    python demo.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core import color_local


def make_tshirt(bgr_body, bg=245) -> np.ndarray:
    img = np.full((800, 800, 3), bg, np.uint8)
    pts = np.array([[300, 180], [500, 180], [560, 240], [640, 420], [580, 470],
                    [520, 380], [520, 640], [280, 640], [280, 380], [220, 470],
                    [160, 420], [240, 240]], np.int32)
    cv2.fillPoly(img, [pts], bgr_body)
    for x in range(280, 520, 24):  # fabric folds
        cv2.line(img, (x, 200), (x, 630), tuple(int(c * 0.85) for c in bgr_body), 6)
    cv2.rectangle(img, (350, 280), (450, 380), (250, 250, 250), -1)  # print block
    cv2.putText(img, "LOGO", (352, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2)
    return img


def main() -> None:
    out_dir = Path(__file__).parent / "demo_output"
    out_dir.mkdir(exist_ok=True)

    red_tee = make_tshirt((45, 45, 200))          # red tee with white print, white bg
    src = out_dir / "demo_input_red.jpg"
    cv2.imencode(".jpg", red_tee)[1].tofile(str(src))
    print(f"input : {src}")

    # 1) base mode: fabric -> blue, print must stay white
    blue = color_local.recolor(red_tee, "base", "#376BAF")
    p1 = out_dir / "demo_base_blue.jpg"
    cv2.imencode(".jpg", blue)[1].tofile(str(p1))
    hsv = cv2.cvtColor(blue, cv2.COLOR_BGR2HSV)
    print(f"base  : {p1}  body_hue={hsv[300:600, 300:500, 0].mean():.0f} "
          f"(expect ~107)  print_sat={hsv[300:360, 360:440, 1].mean():.0f} (expect <40)")

    # 2) full mode: whole garment -> army green, print follows the tint
    green = color_local.recolor(red_tee, "full", "#4B5320")
    p2 = out_dir / "demo_full_green.jpg"
    cv2.imencode(".jpg", green)[1].tofile(str(p2))
    hsv2 = cv2.cvtColor(green, cv2.COLOR_BGR2HSV)
    print(f"full  : {p2}  body_hue={hsv2[300:600, 300:500, 0].mean():.0f} "
          f"(expect ~35)  print_sat={hsv2[300:360, 360:440, 1].mean():.0f} (expect >20)")

    print("Done. Open demo_output/ to compare the results.")


if __name__ == "__main__":
    main()
