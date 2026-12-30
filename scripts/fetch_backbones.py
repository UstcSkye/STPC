"""Install only the six forecasting modules required by the evaluation adapter."""

import argparse
from pathlib import Path
from urllib.request import urlopen

REVISION = "c2e96ea60996e7c1081b9b06e470d17c76b883b2"
BASE = f"https://raw.githubusercontent.com/kbrother/STemDist/{REVISION}/model"
FILES = (
    "mtgnn.py",
    "layers.py",
    "node_embed.py",
    "gwave/gwave.py",
    "stgcn/stgcn.py",
    "fgnn/fgnn.py",
)


def fetch(dest, source=None):
    files = {}
    for name in FILES:
        if source:
            text = (Path(source) / "model" / name).read_text(encoding="utf-8-sig")
        else:
            with urlopen(f"{BASE}/{name}", timeout=60) as response:
                text = response.read().decode("utf-8-sig")
        # Avoid importing unrelated training code from the upstream util module.
        text = text.replace("\r\n", "\n").replace(
            "import util\n", "from stpc import upstream_metrics as util\n"
        )
        compile(text, name, "exec")
        files[name] = text
    for name, text in files.items():
        path = Path(dest) / "model" / name
        path.parent.mkdir(exist_ok=True, parents=True)
        (path.parent / "__init__.py").touch()
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Existing, different module at {path}. Use a fresh --dest.")
        path.write_text(text, encoding="utf-8")
    print(f"Prepared {len(files)} modules under {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, help="Local checkout of the upstream repository")
    p.add_argument("--dest", type=Path, default=Path("vendor/STemDist"))
    args = p.parse_args()
    fetch(args.dest, args.source)
