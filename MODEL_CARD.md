# Model card — TouNum Vision Lab

## Overview

TouNum Vision Lab groups three independently trained computer-vision models
behind one demonstration interface. The exported weights in `demo/models/` are
provided so the public demo and local inference can run without retraining.
The notebooks in `notebooks/` remain the source of truth for training,
validation, model selection and evaluation.

| Capability | Deployed model | Input | Output |
|---|---|---|---|
| Photo / Non-photo classification | MobileNetV2 transfer learning | RGB image resized to 128×128 | Photo probability and binary label |
| Gaussian denoising | Convolutional autoencoder trained with MAE + SSIM | RGB image resized to 128×128 | Restored RGB image |
| Image captioning | Frozen ViT encoder + Transformer decoder | RGB image resized to 224×224 | English caption |

The exact file names, hashes, thresholds and inference settings are recorded in
[`demo/model_registry.json`](demo/model_registry.json). Exported-file hashes are
also listed in [`demo/models/export_manifest.json`](demo/models/export_manifest.json).

## Training data

- The classifier uses the five project categories `Photo`, `Painting`,
  `Schematics`, `Sketch` and `Text`, reduced to the binary target Photo versus
  Non-photo.
- The denoiser uses project photographs with synthetic Gaussian noise
  (`sigma=0.15`) generated during the experiment.
- The captioner uses COCO 2017 captions and images.

Training datasets are not redistributed in this repository. Users must obtain
them from their legitimate source and comply with their respective terms.

## Reference evaluation

- Classification: accuracy `96.63%`, macro F1 `95.48%`, Photo recall `94.40%`
  and PR-AUC `97.88%`.
- Denoising: MAE `0.0360`, PSNR `25.79 dB` and SSIM `0.7843` on 1,499 test
  images affected by Gaussian noise with `sigma=0.15`.
- Captioning: the selected ViT–Transformer reaches BLEU-4 `0.2744` and CIDEr
  `1.0594` on 1,000 test images with the deterministic internal metric backend.

The captioning values above are not official COCO-server scores. Scores produced
with a different metric backend must not be compared directly.

## Intended use

The models are intended for education, portfolio demonstration and exploratory
prototyping. They can support visual-content triage, demonstrations of Gaussian
noise removal and draft English captions.

## Limitations

- The classifier may confuse photorealistic art with real photographs and has
  not been calibrated for high-stakes decisions.
- The denoiser is specialized for Gaussian noise. It is not a general enhancer
  for blur, compression artefacts, exposure or focus problems.
- Denoising at 128×128 can remove fine detail and produce a smooth result.
- Captions can omit objects, confuse relationships or hallucinate content.
- Caption generation is English-only in the deployed version.
- Reported results come from one controlled split. Multi-seed and external-data
  validation would be required before production use.

## Reproducibility

Each final notebook rebuilds and trains its candidate models. Dataset paths are
configured through environment variables documented in `docs/`. Random seeds,
split rules, validation-based selection and generated artefacts are defined in
the notebooks.

## Privacy

The application does not intentionally persist uploaded images in a database.
Hosting infrastructure may still apply its own transient processing and logging
policies. Do not submit confidential or sensitive images.

## License

Repository code is released under the MIT License. Datasets, pretrained
backbones and third-party packages remain governed by their own licenses and
terms. The MIT License does not override those third-party conditions.
