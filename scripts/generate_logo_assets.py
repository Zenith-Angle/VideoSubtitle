from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = ROOT / "frontend" / "public"
ICON_DIR = ROOT / "frontend" / "src-tauri" / "icons"

SIZE = 1024
BACKGROUND = "#142033"
SURFACE = "#F8FAFC"
COBALT = "#2F6FEC"
TEAL = "#26B8A6"
SLATE = "#64748B"


def _round_line(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    *,
    fill: str,
    width: int,
) -> None:
    draw.line(points, fill=fill, width=width, joint="curve")
    radius = width // 2
    for x, y in (points[0], points[-1]):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)


def render_png() -> Image.Image:
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    draw.rounded_rectangle((72, 72, 952, 952), radius=220, fill=BACKGROUND)

    # The bubble is deliberately solid rather than outlined so the mark remains
    # legible in Windows' 16px and 24px icon surfaces.
    draw.rounded_rectangle((194, 208, 830, 744), radius=122, fill=SURFACE)
    draw.polygon(((430, 704), (496, 838), (596, 724)), fill=SURFACE)

    convergence = (654, 476)
    _round_line(draw, [(304, 350), (610, 432)], fill=TEAL, width=54)
    _round_line(draw, [(304, 476), (610, 476)], fill=SLATE, width=54)
    _round_line(draw, [(304, 602), (610, 520)], fill=COBALT, width=54)
    _round_line(draw, [(694, 476), (750, 476)], fill=COBALT, width=54)
    draw.ellipse(
        (
            convergence[0] - 56,
            convergence[1] - 56,
            convergence[0] + 56,
            convergence[1] + 56,
        ),
        fill=COBALT,
    )
    draw.ellipse(
        (
            convergence[0] - 16,
            convergence[1] - 16,
            convergence[0] + 16,
            convergence[1] + 16,
        ),
        fill=SURFACE,
    )
    return image


def svg_source() -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" role="img" aria-label="VideoSubtitle">
  <rect x="72" y="72" width="880" height="880" rx="220" fill="{BACKGROUND}"/>
  <path fill="{SURFACE}" d="M316 208h392c67.4 0 122 54.6 122 122v292c0 67.4-54.6 122-122 122H596L496 838l-66-134H316c-67.4 0-122-54.6-122-122V330c0-67.4 54.6-122 122-122Z"/>
  <path d="M304 350 610 432" fill="none" stroke="{TEAL}" stroke-width="54" stroke-linecap="round"/>
  <path d="M304 476h306" fill="none" stroke="{SLATE}" stroke-width="54" stroke-linecap="round"/>
  <path d="m304 602 306-82" fill="none" stroke="{COBALT}" stroke-width="54" stroke-linecap="round"/>
  <path d="M694 476h56" fill="none" stroke="{COBALT}" stroke-width="54" stroke-linecap="round"/>
  <circle cx="654" cy="476" r="56" fill="{COBALT}"/>
  <circle cx="654" cy="476" r="16" fill="{SURFACE}"/>
</svg>
'''


def main() -> None:
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    ICON_DIR.mkdir(parents=True, exist_ok=True)

    image = render_png()
    image.save(ICON_DIR / "icon.png", format="PNG", optimize=True)
    image.save(
        ICON_DIR / "icon.ico",
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    (PUBLIC_DIR / "videosubtitle-logo.svg").write_text(svg_source(), encoding="utf-8")


if __name__ == "__main__":
    main()
