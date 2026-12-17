# Conditional Quick, Draw! Generation with Rectified Flow

This project trains class-conditional generative models on ten reproducibly selected categories from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset). The image-generation backbone is a compact **U-ViT** adapted for 28 × 28 grayscale sketches. It compares Rectified Flow sampling with a variance-preserving diffusion model sampled using a Probability Flow ODE (PF-ODE).

## Workflow

`quickdraw_rectified_flow.py` runs the full experiment:

1. Selects ten classes from a fixed category list using seed `42`, downloads each class's Quick, Draw! NumPy bitmap file, and uses up to 5,000 examples per class.
2. Normalizes images to `[-1, 1]` and trains a class-conditional Rectified Flow model with classifier-free label dropout.
3. Trains the same U-ViT backbone to predict noise for the VP diffusion / PF-ODE baseline.
4. Displays class-conditioned samples and compares both models at 1, 2, 5, 10, and 50 Euler sampling steps, with classifier-free guidance scale `1.7`.
5. Trains an evaluation CNN and reports class accuracy, confidence, feature-space Fréchet distance, and generation time. It also plots metric trends and visual sampling progressions.

Both generative models use the same compact U-ViT: 4 × 4 input patches (49 image tokens), time and class tokens, transformer blocks with long skip connections, embedding width 192, and six attention heads. The final class embedding is reserved as the unconditional token for classifier-free guidance.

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

The script selects the compute device in CUDA, Apple MPS, CPU order. It downloads missing class files into `quickdraw_data/`; the first run needs internet access and enough disk space for the selected data. The defaults are 15 epochs for each generative model, batch size 128, learning rate `3e-4`, and up to 5,000 images per category. Runtime and memory usage depend on the selected device. Plots are shown interactively, and the benchmark table is printed to the terminal.

The class selection is deterministic for the same Python/PyTorch setup and seed. For more exact comparisons, also record the Python, PyTorch, hardware, and dependency versions, and avoid changing the training or evaluation constants in the script.

## Comparison and discussion

The runtime benchmark prints one row per model and step count with:

| Metric | Interpretation |
|---|---|
| CAS accuracy | Percentage of generated images assigned to their requested class by the evaluation CNN |
| Confidence | Mean evaluation-CNN probability assigned to the requested class |
| Feature FID | Fréchet distance between the evaluation CNN's real-image and generated-image feature distributions; lower is better |
| Time | Wall-clock time to generate 1,000 images for that model and step count |

The two rows at each step count compare Rectified Flow and PF-ODE under the same class labels and guidance scale. The script also plots accuracy and feature-FID against sampling steps and shows sample progress at 2, 5, and 50 steps. Numeric results are computed on the machine that runs the experiment; no fixed scores are claimed here because this repository does not include a saved run log or pretrained checkpoint. Keep the printed table and runtime details when reporting a result.

Sketches are sparse, low-texture images, where a local edge alone may not identify the depicted object. The evaluation CNN therefore begins with a 7 × 7 convolution to capture a wider local context. U-ViT is also used to address this limitation from the generative-model side: attention can relate distant sketch patches, while long skip connections preserve lower-level patch information. These are architectural motivations, not a guarantee of better results; use the benchmark and generated samples to judge the models.

The evaluation classifier is trained on the same selected training examples used by the generators, so its class accuracy and confidence are useful for controlled comparisons but are not an independent held-out evaluation. “Feature FID” is computed from this classifier's 128-dimensional embedding and should not be confused with standard Inception FID. Generation-time measurements include sampling, not training.

## References

- Liu, X., Gong, C., & Liu, Q. (2022). “Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.” [arXiv:2209.03003](https://arxiv.org/abs/2209.03003).
- [IEEE Xplore document 8784880](https://ieeexplore.ieee.org/document/8784880) (additional reference supplied for this project).
- Bao, F. et al. (2023). “All Are Worth Words: A ViT Backbone for Diffusion Models.” CVPR 2023. [arXiv:2209.12152](https://arxiv.org/abs/2209.12152). The U-ViT design is adapted for this small, grayscale sketch task; see the [official PyTorch implementation](https://github.com/baofff/U-ViT).
