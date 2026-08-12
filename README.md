# TouNum Vision Lab

[![Live demo](https://img.shields.io/badge/Live_demo-Vercel-b9f64b?style=for-the-badge)](https://tounum-vision-lab.vercel.app)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.10](https://img.shields.io/badge/TensorFlow-2.10-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-55e6b3?style=flat-square)](LICENSE)

TouNum Vision Lab is an end-to-end computer-vision project that trains,
evaluates and deploys three complementary capabilities: recognizing whether a
visual is a photograph, reducing Gaussian noise in photographs and generating
an English description of an image.

## Try the product

The public demonstration is available at
**[tounum-vision-lab.vercel.app](https://tounum-vision-lab.vercel.app)**.
Each solution can be tested independently with a personal image or a curated
example.

[![TouNum Vision Lab web demonstration](docs/assets/product-demo.png)](https://tounum-vision-lab.vercel.app)

*The public interface gives independent access to photo detection, image
restoration and automatic description. Click the preview to open the live demo.*

## Three independent solutions

| Solution | Business purpose | Selected approach |
|---|---|---|
| Photo detection | Separate real photographs from drawings, paintings, diagrams and other visuals | MobileNetV2 transfer learning |
| Noise removal | Reconstruct a cleaner photograph from a version affected by Gaussian noise | Convolutional autoencoder, MAE + SSIM |
| Image description | Produce a draft English caption for accessibility, indexing or content workflows | Frozen ViT encoder + Transformer decoder |

## Reference results

| Task | Main result | Evaluation scope |
|---|---|---|
| Classification | **95.48% macro F1** and 96.63% accuracy | Held-out test split |
| Denoising | **25.79 dB PSNR**, 0.784 SSIM and 0.036 MAE | 1,499 test photos, Gaussian noise `sigma=0.15` |
| Captioning | **0.274 BLEU-4** and 1.059 CIDEr | 1,000 COCO test images, internal deterministic scorer |

Detailed comparisons and qualitative examples are available in
[`docs/results.md`](docs/results.md). Results are reported with their limits;
in particular, the captioning scores are not official COCO-server scores.

## Project architecture

![TouNum Vision Lab global architecture](docs/assets/project-architecture.png)

Each capability is an independent inference pipeline: MobileNetV2 classifies
the nature of a visual, the convolutional autoencoder restores a noisy photo,
and the ViT--Transformer model generates a caption. The selected TensorFlow
artefacts are exposed through a shared FastAPI application and a unified web
interface deployed on Vercel.

## Repository map

```text
notebooks/      final reproducible training and evaluation notebooks
demo/           FastAPI inference application and premium web interface
demo/models/    selected exported model weights and inference configuration
docs/           detailed guides and reference results
requirements/   isolated dependencies for each experiment and the demo
scripts/        validation, export, benchmark and deployment utilities
```

Only the three final notebooks are published. Historical and experimental
working copies are intentionally excluded from the public repository.

## Reproduce the experiments

The full experiments target Windows, Python 3.10 and TensorFlow 2.10. An NVIDIA
GPU is strongly recommended.

```powershell
C:\Users\<you>\anaconda3\Scripts\conda.exe create -n tounum-tf210 python=3.10 -y
C:\Users\<you>\anaconda3\Scripts\conda.exe run -n tounum-tf210 python -m pip install -r requirements/deliverable-1.txt
```

Open the relevant notebook, first execute the smoke test, then set
`SMOKE_TEST=False`, restart the kernel and run all cells for the complete
experiment.

- [Classification notebook](notebooks/01_photo_classification.ipynb)
- [Denoising notebook](notebooks/02_image_denoising.ipynb)
- [Captioning notebook](notebooks/03_image_captioning.ipynb)

Dataset locations and detailed execution instructions are documented in:

- [Deliverable 1 guide](docs/deliverable-1.md)
- [Deliverable 2 guide](docs/deliverable-2.md)
- [Deliverable 3 guide](docs/deliverable-3.md)

Datasets and generated experiment artefacts are not committed.

## Run the demo locally

The exported models are versioned with Git LFS. Install Git LFS before cloning
or pull the model files after cloning.

```powershell
git lfs install
git lfs pull
C:\Users\<you>\anaconda3\Scripts\conda.exe run -n tounum-tf210 python -m pip install -r requirements/demo.txt
.\run_demo.ps1
```

Then open `http://127.0.0.1:7860`. See the [demo guide](docs/demo.md) for tests,
Docker packaging and deployment instructions.

## Engineering choices

- deterministic file-level train/validation/test splits;
- validation-only model and threshold selection;
- test split reserved for final evaluation;
- smoke-test and full-run modes;
- hashed deployment artefacts and a model registry;
- lazy model loading and serialized inference for controlled memory usage;
- separate training notebooks and deployment inference code;
- explicit limitations rather than unsupported production claims.

## Responsible use and limitations

This is a research and portfolio demonstrator, not a high-stakes decision
system. The denoiser is specialized for Gaussian noise, and the captioner may
produce incomplete or incorrect descriptions. Read [`MODEL_CARD.md`](MODEL_CARD.md)
before reuse.

## License

The repository code is available under the [MIT License](LICENSE). See
[`ASSETS.md`](ASSETS.md) for public visual-asset provenance. Datasets,
pretrained backbones and third-party dependencies remain subject to their own
licenses and terms.
