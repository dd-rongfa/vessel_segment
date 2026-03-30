# Infrared Vein Segmentation (IR-Vein-Segmentation)

This project implements a pure traditional computer vision operator-based pipeline for extracting vein features from near-infrared (NIR) live-body images. Designed specifically for extremely low-contrast, high-background-noise, and strong epidermal texture interference in NIR vein imaging, it offers a computationally efficient, highly robust tubular feature extraction pipeline.

## 🎯 Project Background & Physical Challenges
In real infrared vein imaging devices, limited by hardware costs and optical design, raw images typically face the following extreme physical challenges:

- **Extremely Low Contrast & Non-uniform Illumination**: Veins as subcutaneous tissue have minimal infrared absorption difference, resulting in overall "hazy" low signal-to-noise ratio images.
- **High-Frequency Surface Texture Interference (Core Pain Point)**: Skin surface features like pores, fine wrinkles, and debris belong to "high-frequency sharp features"; while deeply buried subcutaneous vein trunks present as "low-frequency blurred features" due to light scattering.
- **Failure of Conventional Industrial Solutions**: Conventional surface defect detection algorithms (like Adaptive Local Thresholding or Edge-Preserving Bilateral Filtering) completely fail in this scenario. These operators are extremely sensitive to local drastic brightness changes, precisely extracting all epidermal fine lines and pores (high-frequency noise), while submerging the真正的 subcutaneous vein structures.

## 💡 Algorithm Design: Physics-Based Dimensionality Reduction
To combat the above physical interference and achieve minimal latency on edge devices (no GPU resources to run deep learning models like U-Net), this algorithm completely abandons conventional edge-preserving approaches, adopting an engineering strategy of "heavy low-pass erasure + forced high-pass extraction":

### 1. Deep Low-Pass Filtering: Physically Destroy High-Frequency Interference
**Cascaded Blurring & Morphological Illumination Normalization**: Continuously apply large-scale Gaussian Blur, combined with large-kernel Dilation and Inversion operations.
**Purpose**: Force flattening of all epidermal fine lines, pores, and other high-frequency physical textures, preserving only subcutaneous macroscopic low-frequency structures and basic light spot distribution.

### 2. Local Contrast Cascade Approximation
Use iterative cycles of **Erode (deepen features) → CLAHE (local contrast enhancement)** to gradually enhance微弱 subcutaneous tubular features while suppressing thermal noise.

### 3. Custom High-Pass Filter: Precisely Isolate Tubular Ridges
After表皮纹理 is completely destroyed, design a 5×5 Laplacian-variant convolutional kernel with center weight 24 and surrounding weights -1.
**Purpose**: Use this strong high-pass operator to directly extract latent vein trunks from the smoothed background.

### 4. Topological Structure Cleaning: Connected Component Denoising
Introduce `connectedComponentsWithStats` for topological structure analysis. Calculate absolute pixel counts of features, precisely black out微小孤立像素点 (residual pores) mistakenly killed by high-pass filtering, retaining only large-area connected vein networks.

## 🚀 Results Showcase
![Showcase Example 1](result_images/showcase_2023-04-14_13_25_08_427.jpg)
![Showcase Example 2](result_images/showcase_2023-04-14_13_33_01_906.jpg)
**Three-panel visualization**:
- **Left (Original)**: Raw low-contrast, fine-line noisy infrared image.
- **Middle (Cleaned Mask)**: Pure vein binary network extracted by this algorithm.
- **Right (Overlay)**: Semi-transparent fusion verification of feature extraction results on original image.

## 🛠️ Environment Dependencies & Execution
The project only relies on basic image processing libraries, requiring no deep learning framework support, greatly reducing deployment barriers.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run batch processing script
python vessel_seg_algo.py
```

## Project Structure
```
raw_images/        # Raw NIR vein images
result_images/     # Generated showcase results
backup/            # Algorithm development backups
vessel_seg_algo.py # Main segmentation pipeline
```

## Key Features
- **No Deep Learning**: Pure traditional computer vision operators
- **Edge Device Ready**: Minimal computational footprint, runs on CPU-only systems
- **Robust to Extreme Noise**: Specifically designed for challenging NIR imaging conditions
- **Physics-Informed Design**: Algorithm parameters derived from optical properties

## Applications
- Non-invasive vein visualization for medical procedures
- Biometric authentication systems
- Low-cost health monitoring devices
- Educational tools for anatomy study