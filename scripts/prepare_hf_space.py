"""Create a minimal standalone Hugging Face Docker Space directory."""

from __future__ import annotations

from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "dist" / "huggingface-space"


def reset_target() -> None:
    """Clean the generated bundle without removing a directory used by a shell."""
    TARGET.mkdir(parents=True, exist_ok=True)
    for path in TARGET.iterdir():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def main() -> None:
    reset_target()
    shutil.copytree(
        ROOT / "demo",
        TARGET / "demo",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "Dockerfile", "space_README.md"),
    )
    dockerfile = (ROOT / "demo" / "Dockerfile").read_text(encoding="utf-8")
    (TARGET / "Dockerfile").write_text(
        dockerfile.replace("requirements/demo.txt", "requirements-demo.txt"),
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "requirements" / "demo.txt", TARGET / "requirements-demo.txt")
    shutil.copy2(ROOT / "demo" / "space_README.md", TARGET / "README.md")
    shutil.copy2(ROOT / ".gitattributes", TARGET / ".gitattributes")
    (TARGET / ".dockerignore").write_text(
        "**\n!demo\n!demo/**\n!requirements-demo.txt\n!Dockerfile\n",
        encoding="utf-8",
    )
    total_bytes = sum(path.stat().st_size for path in TARGET.rglob("*") if path.is_file())
    print(f"Space package ready: {TARGET}")
    print(f"Files: {sum(1 for path in TARGET.rglob('*') if path.is_file())}")
    print(f"Size: {total_bytes / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
