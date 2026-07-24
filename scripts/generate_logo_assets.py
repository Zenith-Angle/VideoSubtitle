from __future__ import annotations

from collections import deque
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = ROOT / "frontend" / "public"
ICON_DIR = ROOT / "frontend" / "src-tauri" / "icons"
SOURCE_PATH = ICON_DIR / "icon-source-gpt-image-2.png"

SIZE = 1024
ICON_NAME = "videosubtitle-icon.png"
ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def _near_color(left: tuple[int, int, int], right: tuple[int, int, int], threshold: int = 52) -> bool:
    return sum((a - b) ** 2 for a, b in zip(left, right)) ** 0.5 <= threshold


def _remove_connected_edge_background(image: Image.Image) -> Image.Image:
    """Remove only the near-white background connected to the image edges."""
    rgba = image.convert("RGBA")
    rgb = rgba.convert("RGB")
    width, height = rgb.size
    background = rgb.getpixel((0, 0))
    transparent = bytearray(width * height)
    queue: deque[tuple[int, int]] = deque()

    for x in range(width):
        queue.extend(((x, 0), (x, height - 1)))
    for y in range(height):
        queue.extend(((0, y), (width - 1, y)))

    while queue:
        x, y = queue.popleft()
        offset = y * width + x
        if transparent[offset] or not _near_color(rgb.getpixel((x, y)), background):
            continue
        transparent[offset] = 1
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < width and 0 <= ny < height:
                queue.append((nx, ny))

    alpha = Image.new("L", (width, height), 255)
    alpha.putdata([0 if value else 255 for value in transparent])
    rgba.putalpha(alpha)
    return rgba


def render_png() -> Image.Image:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"Missing generated source icon: {SOURCE_PATH}. "
            "Generate icon-source-gpt-image-2.png before running this script."
        )

    source = Image.open(SOURCE_PATH).convert("RGBA")
    source = source.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return _remove_connected_edge_background(source)


def svg_source() -> str:
    return '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" role="img" aria-label="VideoSubtitle">
  <image href="videosubtitle-icon.png" width="1024" height="1024" preserveAspectRatio="xMidYMid meet"/>
</svg>
'''


def main() -> None:
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    ICON_DIR.mkdir(parents=True, exist_ok=True)

    image = render_png()
    image.save(ICON_DIR / "icon.png", format="PNG", optimize=True)
    image.save(PUBLIC_DIR / ICON_NAME, format="PNG", optimize=True)
    image.save(ICON_DIR / "icon.ico", format="ICO", sizes=ICO_SIZES)
    (PUBLIC_DIR / "videosubtitle-logo.svg").write_text(svg_source(), encoding="utf-8")


if __name__ == "__main__":
    main()
