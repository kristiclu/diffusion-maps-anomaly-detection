# Diffusion Maps for Anomaly Detection

This project explores image anomaly detection using **diffusion maps**, **multiscale sampling**, and **nearest-neighbor-based anomaly scoring**.

The main idea is to represent image pixels or local image patches in a lower-dimensional diffusion space, where normal background pixels form dense regions, while anomalous pixels appear as points in lower-density areas.

The project was developed as part of a university seminar on numerical methods, spectral dimensionality reduction, and anomaly detection.

## Project Overview

Anomaly detection in images can be challenging when the anomalous region is small, noisy, or visually similar to the background.

Instead of comparing a test image to a clean reference image, this approach compares the image to itself. The goal is to identify pixels or patches that differ from their local neighborhood structure.

The method combines:

- diffusion maps for nonlinear dimensionality reduction
- Gaussian affinity kernels
- nearest-neighbor anomaly scoring
- out-of-sample extension
- multiscale image representation
- guided sampling from coarse to fine image resolutions

## Motivation

Diffusion maps are useful because they preserve the geometric structure of data and provide a lower-dimensional representation that is more robust to noise.

However, applying diffusion maps directly to all image pixels can be computationally expensive. A full image may contain too many pixels or patches to process at once.

To address this, the method computes the diffusion embedding on a representative subset of pixels and extends the embedding to the remaining data points.

A key challenge is choosing a good subset. If the initial sample does not include the anomaly, the diffusion map may only describe the background, making the anomaly difficult to detect later.

This motivates a **multiscale guided sampling** approach.

## Main Concepts

### Diffusion Maps

Diffusion maps construct a graph from the data, where each point is connected to similar points using a kernel function.

In this project, a Gaussian kernel is used to measure similarity between feature vectors.

The diffusion map embedding maps the data into a lower-dimensional space, where diffusion distances reflect similarities in local data structure.

### Gaussian Kernel and Sigma Selection

The parameter `sigma` controls how quickly similarity decreases with distance.

If `sigma` is too small, many points become isolated.  
If `sigma` is too large, anomalous points may become too strongly connected to the background.

Possible strategies for choosing `sigma` include:

- median distance between points
- standard deviation of pairwise distances
- local scaling based on the distance to the k-nearest neighbor

Local scaling can be useful because different parts of an image may have different densities.

### Out-of-Sample Extension

Since computing diffusion maps on all pixels can be expensive, the embedding is computed on a subset of points and then extended to the rest of the image.

This project discusses several extension methods:

- Nyström extension
- Geometric Harmonics
- Laplacian Pyramid Extension

Nyström extension estimates the embedding of a new point using its similarity to points from the training subset.

However, this method mainly performs interpolation. If the subset does not contain the anomaly, the extension may not separate anomalous pixels from the background.

### Laplacian Pyramid Extension

Laplacian Pyramid Extension extends functions in a multiscale way.

Instead of extending a function in one step, it starts with a coarse approximation and then iteratively approximates the residuals at finer scales.

This can improve the stability and quality of the extension, especially for smooth and multiscale functions.

### Multiscale Guided Sampling

The multiscale approach starts from a coarse image resolution and gradually moves toward finer resolutions.

At the coarse level, the image is smaller, so it is possible to sample a larger portion of the image. This reduces the chance of missing the anomaly.

The algorithm then uses suspicious pixels detected at the coarse level to guide the sampling process at the next, finer level.

This creates a coarse-to-fine detection process:

1. Build a Gaussian pyramid of the image.
2. Start from the coarsest resolution.
3. Compute diffusion maps on a sampled subset.
4. Calculate anomaly scores.
5. Select suspicious pixels.
6. Use them to guide sampling at the next finer scale.
7. Repeat until reaching the original image resolution.

The coarse levels are intentionally more permissive, allowing more candidate anomalies. Finer levels then refine the detection and reduce false positives.

## Anomaly Scoring

For each pixel, an anomaly score is computed using its local neighborhood in the diffusion embedding.

The method compares a pixel to nearby pixels in a spatial window. A central part of the window can be masked out so that anomalous pixels are not compared only with other anomalous pixels close to them.

A pixel is considered suspicious if its anomaly score is high compared to other pixels at the same scale.

In the discussed implementation, the threshold is set using the 95th percentile of anomaly scores, meaning that the top 5% of pixels are treated as suspicious candidates.

## Implementation Outline

The general pipeline is:

1. Load the input image.
2. Build a Gaussian pyramid.
3. Start from the coarsest resolution.
4. Sample pixels or patches.
5. Build an affinity matrix using a Gaussian kernel.
6. Construct the diffusion map embedding.
7. Extend the embedding to the remaining points.
8. Compute nearest-neighbor-based anomaly scores.
9. Select suspicious pixels using a percentile threshold.
10. Use detected candidates to guide sampling at the next finer scale.
11. Repeat until the finest image level is reached.
12. Visualize the final anomaly map.

## Experiments

The planned experiment is based on synthetic image anomalies.

Example setup:

- take an image of size approximately `520 × 520`
- insert a visually distinct anomalous region
- apply the multiscale diffusion map detection pipeline
- compare detection results across different scales and sampling strategies

## Key Takeaways

- Diffusion maps provide a geometry-aware representation of image data.
- Nearest-neighbor scoring in diffusion space can identify low-density anomalous regions.
- Random sampling alone may miss small anomalies.
- Out-of-sample extension is not enough if the original sample does not contain the anomaly.
- Multiscale guided sampling reduces the risk of missing anomalies.
- Coarse levels generate candidate regions, while finer levels refine the detection.
- The method is especially interesting from the perspective of numerical methods, spectral graph theory, and image processing.

## Technologies

Possible implementation tools:

- Python
- NumPy
- SciPy
- scikit-learn
- OpenCV
- Matplotlib
- scikit-image

## Repository Structure

```text
.
├── README.md
├── src/
│   ├── diffusion_maps.py
│   ├── anomaly_score.py
│   ├── multiscale_sampling.py
│   ├── extensions.py
│   └── visualization.py
├── notebooks/
│   └── experiments.ipynb
├── data/
│   └── sample_images/
├── results/
│   ├── anomaly_maps/
│   └── visualizations/
└── requirements.txt
