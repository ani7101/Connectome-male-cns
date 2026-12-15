"""Bundle FlyScope for a presentation without network or server dependencies."""

from base64 import b64encode
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "presentation"


def main():
    html = (SITE / "index.html").read_text()
    for sheet in ("style.css", "sections.css"):
        css = (SITE / sheet).read_text()
        html = html.replace(f'<link rel="stylesheet" href="{sheet}">', f"<style>{css}</style>")
    for image in ("rig.png", "screen.png"):
        png = b64encode((SITE / image).read_bytes()).decode("ascii")
        html = html.replace(f'src="{image}"', f'src="data:image/png;base64,{png}"')
    for name in ("traces.js", "conditions.js", "paired.js", "demo.js", "results-data.js", "sections.js"):
        code = (SITE / name).read_text()
        html = html.replace(f'<script src="{name}"></script>', f"<script>{code}</script>")
    target = ROOT / "outputs/FlyScope.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(html)
    print(target)


if __name__ == "__main__":
    main()
