# Conditional Quick, Draw! Generation with Rectified Flow

This project trains class-conditional generative models on ten reproducibly selected categories from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset). The original class-conditional **U-Net** is the default backbone for 28 × 28 grayscale sketches; a compact **U-ViT** is retained as an experimental alternative. The project compares Rectified Flow sampling with a variance-preserving diffusion model sampled using a Probability Flow ODE (PF-ODE).

## Workflow

`quickdraw_rectified_flow.py` runs the full experiment:

1. Selects ten classes from a fixed category list using seed `42`, downloads each class's Quick, Draw! NumPy bitmap file, and uses up to 5,000 examples per class.
2. Normalizes images to `[-1, 1]` and trains a class-conditional Rectified Flow model with classifier-free label dropout.
3. Trains the selected backbone to predict noise for the VP diffusion / PF-ODE baseline.
4. Displays class-conditioned samples and compares both models at 1, 2, 5, 10, and 50 Euler sampling steps, with classifier-free guidance scale `1.7`.
5. Trains an evaluation CNN and reports class accuracy, confidence, feature-space Fréchet distance, and generation time. It also plots metric trends and visual sampling progressions.

Both generative models use the same selected backbone. By default, this is the original U-Net with residual blocks and two down/up-sampling stages. To experiment with U-ViT, change `BACKBONE = "unet"` to `BACKBONE = "uvit"` in `quickdraw_rectified_flow.py`. That option uses 4 × 4 input patches (49 image tokens), time and class tokens, transformer blocks with long skip connections, embedding width 192, and six attention heads. Its final class embedding is reserved as the unconditional token for classifier-free guidance.

## Reproduce the experiment

Use Python 3.10 or later. Install the dependencies from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Run the complete experiment:

```bash
python quickdraw_rectified_flow.py
```

The script selects the compute device in CUDA, Apple MPS, CPU order. It downloads missing class files into `quickdraw_data/`; the first run needs internet access and enough disk space for the selected data. The defaults are 15 epochs for each generative model, batch size 128, learning rate `3e-4`, and up to 5,000 images per category. Runtime and memory usage depend on the selected device. Plots are shown interactively, and the benchmark table is printed to the terminal. Generated sample and comparison grids are also saved as PNG files in `generated_images/` (the folder is created on the first save); the real-data preview is not saved. The benchmark saves its visual progression grid, not every image generated for its metrics.

The class selection is deterministic for the same Python/PyTorch setup and seed. For more exact comparisons, also record the Python, PyTorch, hardware, and dependency versions, and avoid changing the training or evaluation constants in the script.

## Comparison and discussion

The runtime benchmark prints one row per model and step count with:

| Metric | Interpretation |
|---|---|
| CAS accuracy | Percentage of generated images assigned to their requested class by the evaluation CNN |
| Confidence | Mean evaluation-CNN probability assigned to the requested class |
| Feature FID | Fréchet distance between the evaluation CNN's real-image and generated-image feature distributions; lower is better |
| Time | Wall-clock time to generate 1,000 images for that model and step count |

The two rows at each step count compare Rectified Flow and PF-ODE under the same class labels and guidance scale. The script also plots accuracy and feature-FID against sampling steps and shows sample progress at 2, 5, and 50 steps.

One run with the default U-Net (`SEED=42`, 5,000 samples per class, 15 epochs per generator, Apple MPS) produced:

| Steps | Method | CAS accuracy (%) | Confidence | Feature FID | Time (s) |
|---:|---|---:|---:|---:|---:|
| 1 | Rectified Flow | 35.50 | 0.2422 | 1759.8769 | 0.80 |
| 1 | PF-ODE | 10.80 | 0.1042 | 1904.3398 | 0.84 |
| 2 | Rectified Flow | 90.70 | 0.8238 | 413.2033 | 1.74 |
| 2 | PF-ODE | 16.90 | 0.1968 | 1536.2578 | 2.27 |
| 5 | Rectified Flow | 96.50 | 0.9363 | 62.3153 | 5.38 |
| 5 | PF-ODE | 76.60 | 0.6890 | 440.5271 | 5.27 |
| 10 | Rectified Flow | 97.00 | 0.9484 | 50.2113 | 10.63 |
| 10 | PF-ODE | 90.90 | 0.8590 | 158.2720 | 11.14 |
| 50 | Rectified Flow | 95.80 | 0.9364 | 41.4908 | 56.71 |
| 50 | PF-ODE | 94.50 | 0.9041 | 81.4872 | 59.84 |

These are measurements from a single run, not guaranteed scores. A separate run with the compact experimental U-ViT performed substantially worse, so the original U-Net remains the default; compare on your hardware before drawing broader conclusions.

U-ViT experiment results are available in this [Colab notebook](https://colab.research.google.com/drive/1nbL8Z-OqV2jXIA0br2cAZIVTlwmB83b0?usp=sharing). The figures below show its generated samples and benchmark comparison.

![Class-conditional Rectified Flow samples from all ten classes](results/rectified_flow_all_classes.png)

![U-ViT benchmark metrics and visual sampling progression](results/comparison.png)

Sketches are sparse, low-texture images, where a local edge alone may not identify the depicted object. The evaluation CNN therefore begins with a 7 × 7 convolution to capture a wider local context. The experimental U-ViT explores the same issue from the generative-model side: attention can relate distant sketch patches, while long skip connections preserve lower-level patch information. This architectural motivation is not a guarantee of better results; compare it with the default U-Net using the benchmark and generated samples.

The evaluation classifier is trained on the same selected training examples used by the generators, so its class accuracy and confidence are useful for controlled comparisons but are not an independent held-out evaluation. “Feature FID” is computed from this classifier's 128-dimensional embedding and should not be confused with standard Inception FID. Generation-time measurements include sampling, not training.

## References

- Liu, X., Gong, C., & Liu, Q. (2022). “Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.” [arXiv:2209.03003](https://arxiv.org/abs/2209.03003).
- [IEEE Xplore document 8784880](https://ieeexplore.ieee.org/document/8784880) (additional reference supplied for this project).
- Bao, F. et al. (2023). “All Are Worth Words: A ViT Backbone for Diffusion Models.” CVPR 2023. [arXiv:2209.12152](https://arxiv.org/abs/2209.12152). The U-ViT design is adapted for this small, grayscale sketch task; see the [official PyTorch implementation](https://github.com/baofff/U-ViT).
