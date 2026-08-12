"""Fast, dependency-free checks for the public repository package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "ASSETS.md",
    "MODEL_CARD.md",
    "notebooks/01_photo_classification.ipynb",
    "notebooks/02_image_denoising.ipynb",
    "notebooks/03_image_captioning.ipynb",
    "demo/model_registry.json",
    "demo/models/export_manifest.json",
    "requirements/demo.txt",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    missing = [relative for relative in REQUIRED_FILES if not (ROOT / relative).is_file()]
    if missing:
        raise SystemExit(f"Missing required repository files: {missing}")

    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        if notebook.get("nbformat") != 4 or not notebook.get("cells"):
            raise SystemExit(f"Invalid notebook structure: {path.relative_to(ROOT)}")
        outputs = sum(len(cell.get("outputs", [])) for cell in notebook["cells"])
        if outputs:
            raise SystemExit(
                f"Public notebook contains {outputs} saved outputs: {path.relative_to(ROOT)}"
            )

    manifest = json.loads(
        (ROOT / "demo" / "models" / "export_manifest.json").read_text(encoding="utf-8")
    )
    for entry in manifest:
        path = ROOT / "demo" / "models" / entry["file"]
        if not path.is_file():
            raise SystemExit(f"Missing model artefact: {path.relative_to(ROOT)}")
        if path.stat().st_size != entry["bytes"]:
            raise SystemExit(f"Unexpected model size: {path.relative_to(ROOT)}")
        if sha256(path) != entry["sha256"]:
            raise SystemExit(f"Hash mismatch: {path.relative_to(ROOT)}")

    print("Repository verification passed.")
    print(f"Notebooks: {len(list((ROOT / 'notebooks').glob('*.ipynb')))}")
    print(f"Verified model artefacts: {len(manifest)}")


if __name__ == "__main__":
    main()
