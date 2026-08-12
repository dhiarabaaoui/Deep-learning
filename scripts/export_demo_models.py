"""Export the selected full-run checkpoints into the deployable demo bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "demo" / "models"
REGISTRY = json.loads((ROOT / "demo" / "model_registry.json").read_text(encoding="utf-8"))

EXPORTS = {
    "l1_mobilenet_v2.keras": ROOT / "artifacts" / "deliverable1" / "full_run" / "mobilenet_v2_best.keras",
    "l2_autoencoder_mae_ssim.keras": ROOT / "artifacts" / "deliverable2" / "full_run" / "autoencoder_mae_ssim_best.keras",
    "l3_vit_transformer.weights.h5": ROOT / "artifacts" / "deliverable3" / "full_run" / "vit_transformer_best.weights.h5",
    "l3_tokenizer.json": ROOT / "artifacts" / "deliverable3" / "full_run" / "tokenizer.json",
    "l3_text_config.json": ROOT / "artifacts" / "deliverable3" / "full_run" / "text_config.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    expected = {
        REGISTRY["l1"]["file"]: REGISTRY["l1"]["sha256"],
        REGISTRY["l2"]["file"]: REGISTRY["l2"]["sha256"],
        REGISTRY["l3"]["file"]: REGISTRY["l3"]["sha256"],
        REGISTRY["l3"]["tokenizer_file"]: REGISTRY["l3"]["tokenizer_file_sha256"],
        REGISTRY["l3"]["text_config_file"]: REGISTRY["l3"]["text_config_file_sha256"],
    }
    report = []
    for target_name, source in EXPORTS.items():
        if not source.exists():
            raise FileNotFoundError(source)
        source_hash = sha256(source)
        if source_hash.lower() != expected[target_name].lower():
            raise RuntimeError(f"Empreinte source inattendue: {source}")
        target = MODEL_DIR / target_name
        shutil.copy2(source, target)
        if sha256(target) != source_hash:
            raise RuntimeError(f"Copie corrompue: {target}")
        report.append({"file": target.name, "bytes": target.stat().st_size, "sha256": source_hash})
    (MODEL_DIR / "export_manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
