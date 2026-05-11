from __future__ import annotations

"""
Multiscale anomaly detection using diffusion maps and Laplacian Pyramid Extension.

This implementation follows the main pipeline from:
"Multiscale Anomaly Detection Using Diffusion Maps"
Gal Mishne, Israel Cohen, IEEE JSTSP, 2013.

Compared with the earlier draft implementation, this version makes the detector
closer to the paper by:
- using local scaling sigma_i as the distance to the K-th nearest neighbor,
  not the squared distance,
- using an LPE Gaussian kernel based on squared Euclidean distance,
- adding a hard threshold and smoothing stage on the final level,
- adding connected-component extraction and filtering,
- supporting RGB->grayscale conversion for normal image datasets,
- including dataset-level evaluation utilities.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors


Array = np.ndarray


@dataclass(frozen=True)
class LevelParams:
    """Parameters for one pyramid level.

    Each scale of the Gaussian pyramid uses its own feature size,
    embedding dimension, sampling ratio, and local scoring window.
    max_sample_count is included to allow future hard caps on the subset size.
    """

    patch_size: int
    embedding_dim: int
    sample_fraction: float
    window_radius: int
    mask_radius: int
    max_sample_count: int | None = None


# Level 0 = full resolution, level 2 = coarsest resolution.
# These defaults are tuned for images roughly around 200x200 after resizing.
DEFAULT_LEVEL_PARAMS: Dict[int, LevelParams] = {
    0: LevelParams(patch_size=8, embedding_dim=6, sample_fraction=0.10, window_radius=20, mask_radius=4, max_sample_count=4000),
    1: LevelParams(patch_size=4, embedding_dim=6, sample_fraction=0.33, window_radius=10, mask_radius=2, max_sample_count=5000),
    2: LevelParams(patch_size=2, embedding_dim=3, sample_fraction=0.50, window_radius=6, mask_radius=2, max_sample_count=3000),
}


@dataclass
class DiffusionSubsetModel:
    """Stores the diffusion-map model computed on the sampled subset only.

    The subset embedding is later extended to all image pixels using LPE.
    """

    x_train: Array
    sigma_train: Array
    psi_train: Array
    eigvals: Array
    coords_train: Array
    knn_graph: int
    local_scale_k: int


@dataclass
class ConnectedComponentDetection:
    """Description of one detected connected component in the final mask."""

    label: int
    area: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    max_score: float
    mean_score: float


@dataclass
class DetectionResult:
    """Full detector output for a single image."""

    final_score: Array
    final_binary_mask: Array
    final_smoothed_mask: Array
    final_component_mask: Array
    final_threshold: float
    components: List[ConnectedComponentDetection]
    level_scores: Dict[int, Array]
    suspicious_masks: Dict[int, Array]


@dataclass
class ImageEvaluation:
    """Per-image evaluation statistics against an optional ground-truth mask."""

    image_name: str
    pixel_precision: Optional[float]
    pixel_recall: Optional[float]
    pixel_f1: Optional[float]
    pixel_iou: Optional[float]
    gt_components: Optional[int]
    pred_components: int
    matched_gt_components: Optional[int]
    false_alarm_components: Optional[int]
    miss_components: Optional[int]
    detected_any: Optional[int]


@dataclass
class DatasetEvaluation:
    """Dataset-level aggregation of all per-image evaluation results."""

    per_image: List[ImageEvaluation]
    mean_pixel_precision: Optional[float]
    mean_pixel_recall: Optional[float]
    mean_pixel_f1: Optional[float]
    mean_pixel_iou: Optional[float]
    total_gt_components: Optional[int]
    total_pred_components: int
    total_matched_gt_components: Optional[int]
    total_false_alarm_components: Optional[int]
    total_miss_components: Optional[int]
    image_level_detection_rate: Optional[float]


class MultiscaleDiffusionAnomalyDetector:
    """Main detector class.

    Pipeline summary:
    1. Build a Gaussian pyramid.
    2. At each level, describe pixels by local patches.
    3. Build a diffusion map only on a sampled subset.
    4. Extend the subset embedding to all pixels using Laplacian Pyramid Extension.
    5. Compute an anomaly score in diffusion space.
    6. Propagate suspicious pixels from coarse to fine levels.
    7. On the final level, apply a hard threshold, smooth the mask,
       and keep connected components above the minimum area.
    """

    def __init__(
        self,
        level_params: Dict[int, LevelParams] | None = None,
        pyramid_levels: int = 3,
        knn_graph: int = 16,
        local_scale_k: int = 7,
        diffusion_time: int = 1,
        score_pair_count: int = 2000,
        score_scale_factor: float = 20.0,
        suspicious_percentile: float = 1.1,
        final_threshold: float = 1.1,
        final_threshold_percentile: float = 95.0,
        final_smoothing_sigma: float = 1.0,
        final_smoothing_threshold: float = 0.25,
        min_component_area: int = 20,
        random_seed: int = 0,
        lpe_max_levels: int = 6,
        lpe_tolerance: float = 1e-3,
        lpe_initial_scale_quantile: float = 90.0,
        lpe_min_scale: float = 1e-3,
        lpe_pair_count: int = 4000,
        lpe_query_batch_size: int = 512,
    ) -> None:
        # Detector configuration: multiscale structure, graph construction,
        # anomaly scoring, final thresholding, and LPE settings.
        self.level_params = level_params or DEFAULT_LEVEL_PARAMS
        self.pyramid_levels = pyramid_levels
        self.knn_graph = knn_graph
        self.local_scale_k = local_scale_k
        self.diffusion_time = diffusion_time
        self.score_pair_count = score_pair_count
        self.score_scale_factor = score_scale_factor
        self.suspicious_percentile = suspicious_percentile
        self.final_threshold = final_threshold
        self.final_threshold_percentile = final_threshold_percentile
        self.final_smoothing_sigma = final_smoothing_sigma
        self.final_smoothing_threshold = final_smoothing_threshold
        self.min_component_area = min_component_area
        self.random_seed = random_seed
        self.lpe_max_levels = lpe_max_levels
        self.lpe_tolerance = lpe_tolerance
        self.lpe_initial_scale_quantile = lpe_initial_scale_quantile
        self.lpe_min_scale = lpe_min_scale
        self.lpe_pair_count = lpe_pair_count
        self.lpe_query_batch_size = lpe_query_batch_size

        expected_levels = set(range(pyramid_levels))
        if set(self.level_params) != expected_levels:
            raise ValueError(
                f"level_params mora sadržavati točno razine {sorted(expected_levels)}, dobiveno {sorted(self.level_params)}"
            )

    def detect(self, image_gray: Array) -> DetectionResult:
        """Run the full multiscale detector on one grayscale image."""
        if image_gray.ndim != 2:
            raise ValueError("Ulaz mora biti 2D grayscale slika.")

        image_gray = image_gray.astype(np.float32, copy=False)
        pyramid = self._build_gaussian_pyramid(image_gray)
        rng = np.random.default_rng(self.random_seed)

        suspicious_mask: Optional[Array] = None
        level_scores: Dict[int, Array] = {}
        suspicious_masks: Dict[int, Array] = {}

        # Process pyramid levels from coarse to fine.
        # The suspicious mask found at a coarser level is propagated to the next finer level.
        for level in reversed(range(self.pyramid_levels)):
            params = self.level_params[level]
            current_img = pyramid[level]
            features = self._extract_patch_features(current_img, params.patch_size)

            propagated_mask = None
            if suspicious_mask is not None:
                propagated_mask = self._upsample_suspicious_mask(suspicious_mask, current_img.shape)

            # Build the subset used to construct the diffusion map.
            sample_idx = self._choose_sample_indices(
                image_shape=current_img.shape,
                sample_fraction=params.sample_fraction,
                suspicious_mask=propagated_mask,
                rng=rng,
            )

            # Learn the embedding on the sampled subset and extend it to all pixels.
            model = self._build_diffusion_map(features[sample_idx], params.embedding_dim)
            coords = self._embed_all_points(features, sample_idx, model)

            # Compute the level-specific anomaly score in diffusion space.
            score = self._anomaly_score(
                coords=coords,
                image_shape=current_img.shape,
                window_radius=params.window_radius,
                mask_radius=params.mask_radius,
            )

            # Suspicious pixels are used only for coarse-to-fine propagation.
            suspicious_mask = self._top_percent_mask(score, self.suspicious_percentile)
            level_scores[level] = score
            suspicious_masks[level] = suspicious_mask

        # Final decision on the highest-resolution score map.
        final_score = level_scores[0]
        final_threshold = self._resolve_final_threshold(final_score)
        final_binary_mask = final_score >= final_threshold
        final_smoothed_mask = self._smooth_binary_mask(final_binary_mask)
        final_component_mask, components = self._extract_connected_components(final_smoothed_mask, final_score)

        return DetectionResult(
            final_score=final_score,
            final_binary_mask=final_binary_mask,
            final_smoothed_mask=final_smoothed_mask,
            final_component_mask=final_component_mask,
            final_threshold=final_threshold,
            components=components,
            level_scores=level_scores,
            suspicious_masks=suspicious_masks,
        )

    def _build_gaussian_pyramid(self, image: Array) -> List[Array]:
        """Create the Gaussian pyramid used by the multiscale detector.

        Each next level is blurred and downsampled by a factor of two.
        """
        pyramid = [image.astype(np.float32)]
        for _ in range(1, self.pyramid_levels):
            blurred = gaussian_filter(pyramid[-1], sigma=1.0)
            pyramid.append(blurred[::2, ::2].astype(np.float32))
        return pyramid

    @staticmethod
    def _extract_patch_features(image: Array, patch_size: int) -> Array:
        """Represent every pixel by a local square patch flattened into a feature vector."""
        pad_before = patch_size // 2
        pad_after = patch_size - pad_before - 1
        padded = np.pad(image, ((pad_before, pad_after), (pad_before, pad_after)), mode="reflect")
        windows = sliding_window_view(padded, (patch_size, patch_size))
        return windows.reshape(image.shape[0] * image.shape[1], -1).astype(np.float32)

    @staticmethod
    def _choose_sample_indices(
        image_shape: Tuple[int, int],
        sample_fraction: float,
        suspicious_mask: Optional[Array],
        rng: np.random.Generator,
    ) -> Array:
        """Choose the subset used to build the diffusion map.

        Suspicious pixels inherited from the coarser level are always included first.
        The remainder of the target subset is filled by random sampling.
        """
        total = image_shape[0] * image_shape[1]
        target_count = max(1, int(round(sample_fraction * total)))
        chosen = np.zeros(total, dtype=bool)
        if suspicious_mask is not None:
            chosen[suspicious_mask.reshape(-1)] = True
        remaining = np.flatnonzero(~chosen)
        need = max(0, target_count - int(chosen.sum()))
        if need > 0 and remaining.size > 0:
            extra = rng.choice(remaining, size=min(need, remaining.size), replace=False)
            chosen[extra] = True
        return np.flatnonzero(chosen)

    @staticmethod
    def _upsample_suspicious_mask(mask_coarse: Array, shape_fine: Tuple[int, int]) -> Array:
        """Map a suspicious mask from a coarse pyramid level to the next finer level."""
        up = np.repeat(np.repeat(mask_coarse.astype(np.uint8), 2, axis=0), 2, axis=1)
        return up[: shape_fine[0], : shape_fine[1]].astype(bool)

    def _build_diffusion_map(self, x_subset: Array, embedding_dim: int) -> DiffusionSubsetModel:
        """Build the diffusion map on the sampled subset.

        Main steps:
        - k-NN search on the subset
        - local self-tuning scale estimation
        - sparse affinity graph construction
        - symmetric normalization
        - eigendecomposition
        - diffusion coordinates lambda^t * psi
        """
        n_neighbors = max(self.knn_graph, self.local_scale_k) + 1
        knn = NearestNeighbors(n_neighbors=n_neighbors)
        knn.fit(x_subset)
        dists, inds = knn.kneighbors(x_subset)

        # The first neighbor is the point itself, so it is removed.
        dists = dists[:, 1:]
        inds = inds[:, 1:]
        dist2 = dists ** 2

        # Local scaling: sigma_i is the distance to the K-th nearest neighbor.
        sigma = dists[:, self.local_scale_k - 1].copy()
        sigma[sigma <= 1e-12] = 1e-12

        k_use = min(self.knn_graph, inds.shape[1])
        rows = np.repeat(np.arange(x_subset.shape[0]), k_use)
        cols = inds[:, :k_use].reshape(-1)
        d2 = dist2[:, :k_use].reshape(-1)

        # Self-tuning Gaussian affinity from the paper.
        weights = np.exp(-d2 / (sigma[rows] * sigma[cols] + 1e-12))

        # Keep an undirected sparse graph: edge exists if i is in kNN(j) or vice versa.
        w_forward = coo_matrix((weights, (rows, cols)), shape=(x_subset.shape[0], x_subset.shape[0])).tocsr()
        w_backward = coo_matrix((weights, (cols, rows)), shape=(x_subset.shape[0], x_subset.shape[0])).tocsr()
        w = w_forward.maximum(w_backward)

        degrees = np.asarray(w.sum(axis=1)).ravel()
        degrees[degrees <= 1e-12] = 1e-12

        # Work with the symmetric normalized form for numerical stability.
        d_inv_sqrt = diags(1.0 / np.sqrt(degrees))
        normalized = d_inv_sqrt @ w @ d_inv_sqrt

        n_points = x_subset.shape[0]
        if n_points < 3:
            raise ValueError("Premalo uzoraka za diffusion map; povećaj sample_fraction ili sliku.")

        # Compute the largest eigenpairs and discard the trivial first one.
        k_eigs = max(1, min(embedding_dim + 1, n_points - 2))
        eigvals, eigvecs = eigsh(normalized, k=k_eigs, which="LA", tol=1e-3, maxiter=500)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        eigvals = eigvals[1 : embedding_dim + 1]
        eigvecs = eigvecs[:, 1 : embedding_dim + 1]
        if eigvals.size == 0:
            raise ValueError("Nije dobiven nijedan netrivijalni svojstveni vektor.")

        # Convert eigenvectors from the symmetric form to diffusion coordinates.
        psi = eigvecs / np.sqrt(degrees[:, None])
        coords = psi * (eigvals[None, :] ** self.diffusion_time)

        return DiffusionSubsetModel(
            x_train=x_subset.astype(np.float32),
            sigma_train=sigma.astype(np.float32),
            psi_train=psi.astype(np.float32),
            eigvals=eigvals.astype(np.float32),
            coords_train=coords.astype(np.float32),
            knn_graph=self.knn_graph,
            local_scale_k=self.local_scale_k,
        )

    @staticmethod
    def _pairwise_l2_sq(xa: Array, xb: Array) -> Array:
        """Compute the full matrix of squared Euclidean distances between two point sets."""
        xa2 = np.sum(xa * xa, axis=1, keepdims=True)
        xb2 = np.sum(xb * xb, axis=1, keepdims=True).T
        dist2 = xa2 + xb2 - 2.0 * (xa @ xb.T)
        np.maximum(dist2, 0.0, out=dist2)
        return dist2

    def _estimate_lpe_initial_scale(self, x_train: Array) -> float:
        """Estimate the initial coarse LPE kernel scale from random subset-pair distances."""
        n = x_train.shape[0]
        if n < 2:
            return 1.0
        rng = np.random.default_rng(self.random_seed)
        pair_count = min(self.lpe_pair_count, n * max(1, n - 1))
        idx1 = rng.integers(0, n, size=pair_count)
        idx2 = rng.integers(0, n, size=pair_count)
        valid = idx1 != idx2
        if not np.any(valid):
            return 1.0
        d = np.linalg.norm(x_train[idx1[valid]] - x_train[idx2[valid]], axis=1)
        d = d[np.isfinite(d) & (d > 1e-12)]
        if d.size == 0:
            return 1.0
        # The LPE kernel is defined using squared distances, so epsilon is in that scale.
        eps0 = float(np.percentile(d * d, self.lpe_initial_scale_quantile))
        return max(eps0, self.lpe_min_scale)

    def _row_normalized_gaussian_kernel(
        self,
        xa: Array,
        xb: Array,
        scale: float,
        batch_size: Optional[int] = None,
    ) -> Array:
        """Build a row-normalized Gaussian kernel between two sets of feature vectors.

        The kernel is used both inside the LPE fitting stage and during
        out-of-sample extension to unseen pixels.
        """
        scale = max(float(scale), self.lpe_min_scale)

        def _compute(xaa: Array) -> Array:
            dist2 = self._pairwise_l2_sq(xaa.astype(np.float32), xb.astype(np.float32))
            w = np.exp(-dist2 / scale, dtype=np.float32)
            w /= (w.sum(axis=1, keepdims=True) + 1e-12)
            return w.astype(np.float32)

        if batch_size is None or xa.shape[0] <= batch_size:
            return _compute(xa)

        # Large query sets are processed in batches to reduce memory usage.
        out = np.empty((xa.shape[0], xb.shape[0]), dtype=np.float32)
        for start in range(0, xa.shape[0], batch_size):
            stop = min(start + batch_size, xa.shape[0])
            out[start:stop] = _compute(xa[start:stop])
        return out

    def _fit_laplacian_pyramid_extension(self, x_train: Array, coords_train: Array) -> Tuple[List[float], List[Array]]:
        """Fit the Laplacian Pyramid Extension on the sampled subset embedding.

        Each LPE level approximates the current residual using a finer Gaussian kernel.
        The process stops when the remaining relative error becomes small enough,
        or when the maximum number of pyramid levels is reached.
        """
        f = coords_train.astype(np.float32)
        scales: List[float] = []
        coeffs: List[Array] = []
        eps0 = self._estimate_lpe_initial_scale(x_train)
        approx = np.zeros_like(f, dtype=np.float32)
        norm_f = np.linalg.norm(f, axis=0)
        norm_f[norm_f <= 1e-12] = 1.0

        for level in range(self.lpe_max_levels):
            scale = max(eps0 / (2 ** level), self.lpe_min_scale)
            if level == 0:
                coeff = f.copy()
            else:
                residual = f - approx
                rel_err = np.linalg.norm(residual, axis=0) / norm_f
                active = rel_err > self.lpe_tolerance
                if not np.any(active):
                    break
                coeff = residual.astype(np.float32)
                coeff[:, ~active] = 0.0

            k_train = self._row_normalized_gaussian_kernel(
                x_train,
                x_train,
                scale,
                batch_size=self.lpe_query_batch_size,
            )
            s_level = k_train @ coeff
            approx = approx + s_level
            scales.append(scale)
            coeffs.append(coeff.astype(np.float32))
            if scale <= self.lpe_min_scale:
                break
        return scales, coeffs

    def _embed_all_points(self, features: Array, sample_idx: Array, model: DiffusionSubsetModel) -> Array:
        """Extend diffusion coordinates from the subset to all image pixels using LPE."""
        coords = np.zeros((features.shape[0], model.coords_train.shape[1]), dtype=np.float32)
        coords[sample_idx] = model.coords_train
        remaining_idx = np.setdiff1d(np.arange(features.shape[0]), sample_idx, assume_unique=False)
        if remaining_idx.size == 0:
            return coords

        scales, coeffs = self._fit_laplacian_pyramid_extension(model.x_train, model.coords_train)
        x_query = features[remaining_idx].astype(np.float32)
        coords_query = np.zeros((x_query.shape[0], model.coords_train.shape[1]), dtype=np.float32)

        # Add the contribution of each LPE level to every non-sampled point.
        for scale, coeff in zip(scales, coeffs):
            for start in range(0, x_query.shape[0], self.lpe_query_batch_size):
                stop = min(start + self.lpe_query_batch_size, x_query.shape[0])
                k_query = self._row_normalized_gaussian_kernel(
                    x_query[start:stop],
                    model.x_train,
                    scale,
                    batch_size=None,
                )
                coords_query[start:stop] += k_query @ coeff
        coords[remaining_idx] = coords_query.astype(np.float32)
        return coords

    def _anomaly_score(self, coords: Array, image_shape: Tuple[int, int], window_radius: int, mask_radius: int) -> Array:
        """Compute the local anomaly score in diffusion space.

        A pixel is considered anomalous if it has low affinity to pixels in its
        surrounding window, excluding the immediate masked neighborhood.
        """
        h, w = image_shape
        emb = coords.reshape(h, w, -1).astype(np.float32)
        rng = np.random.default_rng(self.random_seed)
        n_points = coords.shape[0]
        idx1 = rng.integers(0, n_points, size=self.score_pair_count)
        idx2 = rng.integers(0, n_points, size=self.score_pair_count)
        pair_dist = np.linalg.norm(coords[idx1] - coords[idx2], axis=1)

        # Paper-inspired global kernel scale used inside the local anomaly score.
        sigma_bar = self.score_scale_factor * (float(np.var(pair_dist)) + 1e-12)

        sim_acc = np.zeros((h, w), dtype=np.float32)
        sim_count = np.zeros((h, w), dtype=np.float32)

        # Iterate over all valid spatial offsets in the local window.
        for dy in range(-window_radius, window_radius + 1):
            for dx in range(-window_radius, window_radius + 1):
                manhattan = abs(dx) + abs(dy)
                if manhattan == 0 or manhattan <= mask_radius:
                    continue
                y0 = max(0, dy)
                y1 = min(h, h + dy)
                x0 = max(0, dx)
                x1 = min(w, w + dx)
                a = emb[y0:y1, x0:x1]
                b = emb[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
                dist2 = np.sum((a - b) ** 2, axis=2)
                similarity = np.exp(-dist2 / sigma_bar)
                sim_acc[y0:y1, x0:x1] += similarity
                sim_count[y0:y1, x0:x1] += 1.0

        # Score = 1 - average similarity to the surrounding neighborhood.
        score = 1.0 - sim_acc / (sim_count + 1e-12)
        return np.clip(score, 0.0, 1.0)

    @staticmethod
    def _top_percent_mask(score: Array, percentile: float) -> Array:
        """Return an exact top-K mask based on the requested percentile.

        This is used for suspicious-pixel propagation between pyramid levels,
        not for the final hard decision stage.
        """
        flat = score.reshape(-1)
        top_fraction = max(1e-6, (100.0 - percentile) / 100.0)
        k = max(1, int(np.ceil(top_fraction * flat.size)))
        idx = np.argpartition(flat, -k)[-k:]
        mask = np.zeros(flat.size, dtype=bool)
        mask[idx] = True
        return mask.reshape(score.shape)

    def _resolve_final_threshold(self, score: Array) -> float:
        """Resolve the final hard threshold.

        If a fixed final_threshold is provided, it is used directly.
        Otherwise the threshold is derived from a percentile of the final score map.
        """
        if self.final_threshold is not None:
            return float(self.final_threshold)
        return float(np.percentile(score, self.final_threshold_percentile))

    def _smooth_binary_mask(self, binary_mask: Array) -> Array:
        """Post-process the final binary mask with smoothing and simple morphology."""
        smooth = gaussian_filter(binary_mask.astype(np.float32), sigma=self.final_smoothing_sigma)
        smoothed_mask = smooth >= self.final_smoothing_threshold
        smoothed_mask = binary_closing(smoothed_mask, structure=np.ones((3, 3), dtype=bool))
        smoothed_mask = binary_opening(smoothed_mask, structure=np.ones((3, 3), dtype=bool))
        return smoothed_mask.astype(bool)

    def _extract_connected_components(self, binary_mask: Array, score: Array) -> Tuple[Array, List[ConnectedComponentDetection]]:
        """Extract connected components from the final mask and filter them by area."""
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
        keep_mask = np.zeros_like(binary_mask, dtype=bool)
        components: List[ConnectedComponentDetection] = []
        next_label = 1
        for label in range(1, num):
            x, y, w, h, area = stats[label]
            if int(area) < self.min_component_area:
                continue
            comp_mask = labels == label
            keep_mask[comp_mask] = True
            comp_scores = score[comp_mask]
            components.append(
                ConnectedComponentDetection(
                    label=next_label,
                    area=int(area),
                    bbox=(int(x), int(y), int(w), int(h)),
                    centroid=(float(centroids[label][0]), float(centroids[label][1])),
                    max_score=float(comp_scores.max()) if comp_scores.size else 0.0,
                    mean_score=float(comp_scores.mean()) if comp_scores.size else 0.0,
                )
            )
            next_label += 1
        return keep_mask, components


# -------------------------- I/O and visualization utilities --------------------------

def read_image_rgb(path: str | Path) -> Array:
    """Read an image from disk as RGB."""
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Ne mogu učitati sliku: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def rgb_to_grayscale(rgb: Array) -> Array:
    """Convert an RGB image to grayscale float32."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb_to_grayscale očekuje RGB sliku oblika (H, W, 3).")
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return gray.astype(np.float32)


def read_mask(path: str | Path, shape: Optional[Tuple[int, int]] = None) -> Array:
    """Read a ground-truth mask and optionally resize it to the image shape."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Ne mogu učitati masku: {path}")
    if shape is not None and mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(bool)


def normalize_to_uint8(image: Array) -> Array:
    """Linearly rescale an array into the 0..255 range for visualization."""
    image = image.astype(np.float32)
    mn = float(image.min())
    mx = float(image.max())
    if mx <= mn:
        return np.zeros_like(image, dtype=np.uint8)
    out = 255.0 * (image - mn) / (mx - mn)
    return np.clip(out, 0, 255).astype(np.uint8)


def colorize_score(score: Array) -> Array:
    """Convert a scalar anomaly score map into an RGB heatmap."""
    score_u8 = normalize_to_uint8(score)
    heat_bgr = cv2.applyColorMap(score_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)


def overlay_mask(rgb: Array, mask: Array, color: Tuple[int, int, int] = (255, 0, 0), alpha: float = 0.35) -> Array:
    """Overlay a binary mask on top of an RGB image."""
    out = rgb.astype(np.float32).copy()
    overlay = np.zeros_like(out)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    out[mask] = (1.0 - alpha) * out[mask] + alpha * overlay[mask]
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_component_boxes(rgb: Array, components: Sequence[ConnectedComponentDetection], color: Tuple[int, int, int] = (0, 255, 0)) -> Array:
    """Draw bounding boxes around the final connected components."""
    out = rgb.copy()
    for comp in components:
        x, y, w, h = comp.bbox
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), color, 2)
    return out


def save_heatmap_panel(
    output_path: str | Path,
    rgb: Array,
    gray: Array,
    result: DetectionResult,
    gt_mask: Optional[Array] = None,
) -> None:
    """Save a side-by-side panel with RGB input, grayscale, heatmap, and detections."""
    gray_rgb = np.repeat(normalize_to_uint8(gray)[..., None], 3, axis=2)
    heatmap = colorize_score(result.final_score)
    pred_overlay = overlay_mask(rgb, result.final_component_mask, color=(255, 0, 0), alpha=0.35)
    pred_overlay = draw_component_boxes(pred_overlay, result.components, color=(0, 255, 0))

    panels = [rgb, gray_rgb, heatmap, pred_overlay]
    if gt_mask is not None:
        gt_overlay = overlay_mask(rgb, gt_mask, color=(0, 255, 255), alpha=0.35)
        panels.append(gt_overlay)

    header_h = 32
    labels = ["RGB input", "Grayscale", "Anomaly heatmap", "Final detections"]
    if gt_mask is not None:
        labels.append("Ground truth")

    panel_images: List[Array] = []
    for label, panel in zip(labels, panels):
        header = np.full((header_h, panel.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(header, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
        panel_images.append(np.vstack([header, panel]))

    montage = np.hstack(panel_images)
    out_bgr = cv2.cvtColor(montage, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), out_bgr)


# -------------------------- Evaluation --------------------------

def _component_masks(mask: Array) -> List[Array]:
    """Split a binary mask into its connected-component masks."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps: List[Array] = []
    for label in range(1, num):
        if int(stats[label, cv2.CC_STAT_AREA]) <= 0:
            continue
        comps.append(labels == label)
    return comps


def evaluate_detection(image_name: str, prediction: DetectionResult, gt_mask: Optional[Array]) -> ImageEvaluation:
    """Evaluate one prediction against the optional ground-truth mask.

    Includes both pixel-level metrics and simple component-level statistics.
    """
    pred_mask = prediction.final_component_mask.astype(bool)
    pred_components = len(prediction.components)

    if gt_mask is None:
        return ImageEvaluation(
            image_name=image_name,
            pixel_precision=None,
            pixel_recall=None,
            pixel_f1=None,
            pixel_iou=None,
            gt_components=None,
            pred_components=pred_components,
            matched_gt_components=None,
            false_alarm_components=None,
            miss_components=None,
            detected_any=None,
        )

    gt_mask = gt_mask.astype(bool)
    tp = int(np.logical_and(pred_mask, gt_mask).sum())
    fp = int(np.logical_and(pred_mask, ~gt_mask).sum())
    fn = int(np.logical_and(~pred_mask, gt_mask).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    gt_components_list = _component_masks(gt_mask)
    pred_components_list = _component_masks(pred_mask)
    matched_gt = np.zeros(len(gt_components_list), dtype=bool)
    false_alarm_components = 0

    # A predicted component counts as matched if it overlaps any GT component.
    for pred_comp in pred_components_list:
        overlaps = [bool(np.logical_and(pred_comp, gt_comp).any()) for gt_comp in gt_components_list]
        if any(overlaps):
            first_match = int(np.argmax(overlaps))
            matched_gt[first_match] = True
        else:
            false_alarm_components += 1

    gt_components = len(gt_components_list)
    matched_gt_components = int(matched_gt.sum())
    miss_components = int(gt_components - matched_gt_components)
    detected_any = int(matched_gt_components > 0)

    return ImageEvaluation(
        image_name=image_name,
        pixel_precision=precision,
        pixel_recall=recall,
        pixel_f1=f1,
        pixel_iou=iou,
        gt_components=gt_components,
        pred_components=pred_components,
        matched_gt_components=matched_gt_components,
        false_alarm_components=false_alarm_components,
        miss_components=miss_components,
        detected_any=detected_any,
    )


def summarize_dataset_evaluation(per_image: Sequence[ImageEvaluation]) -> DatasetEvaluation:
    """Aggregate per-image evaluation results into dataset-level summary statistics."""
    with_gt = [x for x in per_image if x.pixel_precision is not None]

    def _mean(values: Iterable[float]) -> Optional[float]:
        vals = list(values)
        return float(np.mean(vals)) if vals else None

    mean_pixel_precision = _mean(x.pixel_precision for x in with_gt if x.pixel_precision is not None)
    mean_pixel_recall = _mean(x.pixel_recall for x in with_gt if x.pixel_recall is not None)
    mean_pixel_f1 = _mean(x.pixel_f1 for x in with_gt if x.pixel_f1 is not None)
    mean_pixel_iou = _mean(x.pixel_iou for x in with_gt if x.pixel_iou is not None)

    total_gt_components = sum(x.gt_components for x in with_gt if x.gt_components is not None) if with_gt else None
    total_pred_components = sum(x.pred_components for x in per_image)
    total_matched_gt_components = sum(x.matched_gt_components for x in with_gt if x.matched_gt_components is not None) if with_gt else None
    total_false_alarm_components = sum(x.false_alarm_components for x in with_gt if x.false_alarm_components is not None) if with_gt else None
    total_miss_components = sum(x.miss_components for x in with_gt if x.miss_components is not None) if with_gt else None
    image_level_detection_rate = _mean(float(x.detected_any) for x in with_gt if x.detected_any is not None)

    return DatasetEvaluation(
        per_image=list(per_image),
        mean_pixel_precision=mean_pixel_precision,
        mean_pixel_recall=mean_pixel_recall,
        mean_pixel_f1=mean_pixel_f1,
        mean_pixel_iou=mean_pixel_iou,
        total_gt_components=total_gt_components,
        total_pred_components=total_pred_components,
        total_matched_gt_components=total_matched_gt_components,
        total_false_alarm_components=total_false_alarm_components,
        total_miss_components=total_miss_components,
        image_level_detection_rate=image_level_detection_rate,
    )
