"""End-to-end TouNum demo pipeline: classify, optionally denoise, caption."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Literal

from PIL import Image

from .inference import ModelManager
from .inference.common import normalize_rgb


DenoiseMode = Literal["none", "simulate_gaussian", "restore_uploaded"]


@dataclass
class PipelineResult:
    status: str
    classification: dict[str, Any]
    denoising: dict[str, Any] | None
    captioning: dict[str, Any] | None
    original_image: Image.Image
    degraded_image: Image.Image | None
    restored_image: Image.Image | None
    caption_input_image: Image.Image | None
    stopped_after_classification: bool
    total_time_ms: float
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TouNumPipeline:
    def __init__(self, manager: ModelManager | None = None):
        self.manager = manager or ModelManager()

    def run(
        self,
        image: Image.Image,
        denoise_mode: DenoiseMode = "simulate_gaussian",
        noise_sigma: float = 0.15,
        force_non_photo: bool = False,
        generate_caption: bool = True,
    ) -> PipelineResult:
        started = time.perf_counter()
        original = normalize_rgb(image)
        warnings: list[str] = []

        if denoise_mode not in {"none", "simulate_gaussian", "restore_uploaded"}:
            raise ValueError(f"Mode de débruitage inconnu: {denoise_mode}")
        if not 0.0 <= float(noise_sigma) <= 0.30:
            raise ValueError("Le sigma doit rester entre 0 et 0,30.")

        classification = self.manager.classifier.predict(original)
        is_photo = classification["label"] == "Photo"
        if not is_photo and not force_non_photo:
            warnings.append(
                "L’image est classée Non-photo. Le débruitage et le captioning "
                "sont arrêtés car ils ont été validés sur des photographies."
            )
            return PipelineResult(
                status="ok",
                classification=classification,
                denoising=None,
                captioning=None,
                original_image=original,
                degraded_image=None,
                restored_image=None,
                caption_input_image=None,
                stopped_after_classification=True,
                total_time_ms=1000.0 * (time.perf_counter() - started),
                warnings=warnings,
            )

        if not is_photo:
            warnings.append(
                "Pipeline forcé malgré une classification Non-photo : les résultats "
                "L2/L3 sont hors du domaine validé."
            )

        degraded = None
        restored = None
        denoising = None
        caption_input = original

        if denoise_mode == "simulate_gaussian":
            degraded = self.manager.denoiser.add_noise(original, float(noise_sigma))
            restored, inference = self.manager.denoiser.restore(degraded)
            noisy_metrics = self.manager.denoiser.quality_metrics(original, degraded)
            restored_metrics = self.manager.denoiser.quality_metrics(original, restored)
            denoising = {
                "mode": denoise_mode,
                "noise_sigma": float(noise_sigma),
                "inference": inference,
                "noisy_metrics": noisy_metrics,
                "restored_metrics": restored_metrics,
                "gains": {
                    "mae_reduction": noisy_metrics["mae"] - restored_metrics["mae"],
                    "psnr_gain_db": restored_metrics["psnr_db"] - noisy_metrics["psnr_db"],
                    "ssim_gain": restored_metrics["ssim"] - noisy_metrics["ssim"],
                },
                "objective_comparison_available": True,
            }
            caption_input = restored
        elif denoise_mode == "restore_uploaded":
            restored, inference = self.manager.denoiser.restore(original)
            denoising = {
                "mode": denoise_mode,
                "noise_sigma": None,
                "inference": inference,
                "objective_comparison_available": False,
            }
            warnings.append(
                "Aucune image propre de référence n’est disponible : PSNR et SSIM "
                "ne peuvent pas prouver une amélioration objective."
            )
            caption_input = restored
        else:
            denoising = {
                "mode": "none",
                "objective_comparison_available": False,
            }

        captioning = (
            self.manager.captioner.caption(caption_input)
            if generate_caption
            else None
        )
        return PipelineResult(
            status="ok",
            classification=classification,
            denoising=denoising,
            captioning=captioning,
            original_image=original,
            degraded_image=degraded,
            restored_image=restored,
            caption_input_image=caption_input,
            stopped_after_classification=False,
            total_time_ms=1000.0 * (time.perf_counter() - started),
            warnings=warnings,
        )


def summarize_result(result: PipelineResult) -> str:
    classification = result.classification
    lines = [
        f"### {classification['label']}",
        f"Probabilité Photo : **{classification['photo_probability']:.1%}** "
        f"(seuil {classification['threshold']:.3f})",
    ]
    if result.stopped_after_classification:
        lines.append("Le pipeline s’arrête ici pour respecter le domaine validé.")
    if result.denoising and result.denoising.get("objective_comparison_available"):
        gains = result.denoising["gains"]
        lines.extend(
            [
                "#### Restauration gaussienne",
                f"Gain PSNR : **{gains['psnr_gain_db']:+.2f} dB**",
                f"Gain SSIM : **{gains['ssim_gain']:+.3f}**",
                f"Réduction MAE : **{gains['mae_reduction']:+.4f}**",
            ]
        )
    if result.captioning:
        lines.extend(
            [
                "#### Légende générée",
                f"> {result.captioning['caption']}",
                "*La légende est en anglais, conformément aux annotations COCO.*",
            ]
        )
    if result.warnings:
        lines.append("#### Avertissements")
        lines.extend(f"- {warning}" for warning in result.warnings)
    lines.append(f"Temps total : **{result.total_time_ms / 1000.0:.2f} s**")
    return "\n\n".join(lines)
