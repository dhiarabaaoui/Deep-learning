"""Create the minimal source tree used by the Vercel Docker deployment."""

from __future__ import annotations

from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "dist" / "vercel"


def reset_target() -> None:
    """Clean the generated bundle without removing a directory used by a shell."""
    TARGET.mkdir(parents=True, exist_ok=True)
    for path in TARGET.iterdir():
        # Keep the local Vercel project link between package regenerations.
        if path.name == ".vercel":
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def main() -> None:
    reset_target()
    shutil.copytree(
        ROOT / "demo",
        TARGET / "demo",
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "Dockerfile",
            "Dockerfile.vercel",
            "space_README.md",
        ),
    )
    shutil.copy2(ROOT / "demo" / "Dockerfile.vercel", TARGET / "Dockerfile.vercel")
    shutil.copy2(ROOT / "requirements" / "demo.txt", TARGET / "requirements-demo.txt")
    (TARGET / ".vercelignore").write_text(
        ".vercel\n__pycache__\n*.pyc\n",
        encoding="utf-8",
    )
    total_bytes = sum(path.stat().st_size for path in TARGET.rglob("*") if path.is_file())
    print(f"Vercel package ready: {TARGET}")
    print(f"Files: {sum(1 for path in TARGET.rglob('*') if path.is_file())}")
    print(f"Size: {total_bytes / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
