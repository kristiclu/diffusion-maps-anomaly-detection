from __future__ import annotations

"""
implementacija iz rada:
"Multiscale Anomaly Detection Using Diffusion Maps"
(Gal Mishne, Israel Cohen, IEEE JSTSP, 2013).

ideje i implementacioni detalji:
- višeskalni Gaussian pyramid pristup,
- difuzioni embedding nad podskupom piksela/patch-eva,
- propagacija "suspicious" piksela između nivoa piramide,
- lokalno samopodešavajući afinitet za graf nad patch-evima,
- anomaly score izračunat u difuzionom prostoru u prostornom prozoru.

napomena:
koristimo Nyström-stil proširenja difuzionih koordinata,
multiscale sampling + diffusion embedding + local anomaly score.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class LevelParams:
    """Parametri jednog nivoa Gaussian piramide."""

    patch_size: int
    embedding_dim: int
    sample_fraction: float
    window_radius: int
    mask_radius: int


DEFAULT_LEVEL_PARAMS: Dict[int, LevelParams] = {
    # Parametri iz Table I rada za slike 200x200.
    # Nivo 0 = puna rezolucija, nivo 2 = najgrublji nivo.
    0: LevelParams(patch_size=8, embedding_dim=6, sample_fraction=0.10, window_radius=20, mask_radius=4),
    1: LevelParams(patch_size=4, embedding_dim=6, sample_fraction=0.33, window_radius=10, mask_radius=2),
    2: LevelParams(patch_size=2, embedding_dim=3, sample_fraction=0.50, window_radius=6, mask_radius=2),
}


@dataclass
class DiffusionSubsetModel:
    """Model difuzione mape izračunat nad uzorkovanim subsetom."""

    x_train: np.ndarray          # (n_train, d_feat)
    sigma_train: np.ndarray      # lokalne skale iz k-NN statistike
    psi_train: np.ndarray        # desni svojstveni vektori (bez trivijalnog)
    eigvals: np.ndarray          # odgovarajuće svojstvene vrednosti
    coords_train: np.ndarray     # diffusion coordinates za train subset
    knn_graph: int
    local_scale_k: int


@dataclass
class DetectionResult:
    """Kompletan rezultat detekcije za jednu sliku."""

    final_score: np.ndarray
    level_scores: Dict[int, np.ndarray]
    suspicious_masks: Dict[int, np.ndarray]


class MultiscaleDiffusionAnomalyDetector:
    """
    Glavna klasa za višeskalnu detekciju anomalija.

    Implementacija prati implementacioni deo rada:
    - pravi se Gaussian pyramid,
    - na svakom nivou se uzima subset patch-eva,
    - računa se sparse afinitetni graf i diffusion embedding,
    - embedding se proširuje na ostatak slike,
    - u embedding prostoru se računa lokalni anomaly score,
    - top 5% piksela propagira se na finiji nivo.
    """

    def __init__(
        self,
        level_params: Dict[int, LevelParams] | None = None,
        pyramid_levels: int = 3,
        knn_graph: int = 16,
        local_scale_k: int = 7,
        extension_knn: int = 16,
        diffusion_time: int = 1,
        score_pair_count: int = 2000,
        score_scale_factor: float = 20.0,
        suspicious_percentile: float = 95.0,
        random_seed: int = 0,
    ) -> None:
        self.level_params = level_params or DEFAULT_LEVEL_PARAMS
        self.pyramid_levels = pyramid_levels
        self.knn_graph = knn_graph
        self.local_scale_k = local_scale_k
        self.extension_knn = extension_knn
        self.diffusion_time = diffusion_time
        self.score_pair_count = score_pair_count
        self.score_scale_factor = score_scale_factor
        self.suspicious_percentile = suspicious_percentile
        self.random_seed = random_seed

        expected_levels = set(range(pyramid_levels))
        if set(self.level_params) != expected_levels:
            raise ValueError(
                f"level_params mora da sadrži tačno nivoe {sorted(expected_levels)}, "
                f"dobijeno {sorted(self.level_params)}"
            )

    def detect(self, image: np.ndarray) -> DetectionResult:
        """
        Pokreće višeskalnu detekciju nad sivom slikom.

        Parameters
        ----------
        image:
            2D grayscale slika. Preporučeno 200x200 kao u radu.
            Intenzitet treba da ostane u opsegu 0..255, jer lokalna skala
            iz Eq. (8)-(9) koristi kvadrirane udaljenosti patch-eva.
        """

        if image.ndim != 2:
            raise ValueError("Ulaz mora biti 2D grayscale slika.")

        image = image.astype(np.float32, copy=False)
        pyramid = self._build_gaussian_pyramid(image)
        rng = np.random.default_rng(self.random_seed)

        suspicious_mask: Optional[np.ndarray] = None
        level_scores: Dict[int, np.ndarray] = {}
        suspicious_masks: Dict[int, np.ndarray] = {}

        # Iteriramo od najgrubljeg ka najfinijem nivou: 2 -> 1 -> 0.
        for level in reversed(range(self.pyramid_levels)):
            params = self.level_params[level]
            current_img = pyramid[level]
            features = self._extract_patch_features(current_img, params.patch_size)

            propagated_mask = None
            if suspicious_mask is not None:
                propagated_mask = self._upsample_suspicious_mask(suspicious_mask, current_img.shape)

            sample_idx = self._choose_sample_indices(
                image_shape=current_img.shape,
                sample_fraction=params.sample_fraction,
                suspicious_mask=propagated_mask,
                rng=rng,
            )

            model = self._build_diffusion_map(features[sample_idx], params.embedding_dim)
            coords = self._embed_all_points(features, sample_idx, model)

            score = self._anomaly_score(
                coords=coords,
                image_shape=current_img.shape,
                window_radius=params.window_radius,
                mask_radius=params.mask_radius,
            )

            suspicious_mask = self._top_percent_mask(score, self.suspicious_percentile)
            level_scores[level] = score
            suspicious_masks[level] = suspicious_mask

        return DetectionResult(
            final_score=level_scores[0],
            level_scores=level_scores,
            suspicious_masks=suspicious_masks,
        )

    def _build_gaussian_pyramid(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Gradi Gaussian pyramid: G0 je original, G2 najgrublji nivo.

        U radu se svaki sledeći nivo dobija Gauss filtriranjem i decimacijom x2.
        """
        pyramid = [image.astype(np.float32)]
        for _ in range(1, self.pyramid_levels):
            blurred = gaussian_filter(pyramid[-1], sigma=1.0)
            decimated = blurred[::2, ::2]
            pyramid.append(decimated.astype(np.float32))
        return pyramid

    @staticmethod
    def _extract_patch_features(image: np.ndarray, patch_size: int) -> np.ndarray:
        """
        Za svaki piksel formira flatten-ovan patch kao feature vektor.

        Napomena za parne veličine patch-a (2x2, 4x4, 8x8):
        koristimo refleksivno pad-ovanje sa blagom asimetrijom kako bi broj
        patch-eva ostao identičan broju piksela. To je praktičan diskretni izbor
        za reprodukciju rada na raster slikama.
        """
        pad_before = patch_size // 2
        pad_after = patch_size - pad_before - 1
        padded = np.pad(image, ((pad_before, pad_after), (pad_before, pad_after)), mode="reflect")
        windows = sliding_window_view(padded, (patch_size, patch_size))
        return windows.reshape(image.shape[0] * image.shape[1], -1).astype(np.float32)

    @staticmethod
    def _choose_sample_indices(
        image_shape: Tuple[int, int],
        sample_fraction: float,
        suspicious_mask: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Bira subset Γ_l za tekući nivo.

        Svi propagirani suspicious pikseli moraju da uđu u subset,
        a ostatak se dopunjava slučajnim uzorkovanjem do ciljane frakcije.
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
    def _upsample_suspicious_mask(mask_coarse: np.ndarray, shape_fine: Tuple[int, int]) -> np.ndarray:
        """
        Propagira suspicious mask sa grubog na finiji nivo.

        Kako je piramida građena decimacijom x2, svaki grubi piksel preslikavamo
        na 2x2 blok na sledećem nivou.
        """
        up = np.repeat(np.repeat(mask_coarse.astype(np.uint8), 2, axis=0), 2, axis=1)
        return up[: shape_fine[0], : shape_fine[1]].astype(bool)

    def _build_diffusion_map(self, x_subset: np.ndarray, embedding_dim: int) -> DiffusionSubsetModel:
        """
        Gradi sparse afinitetni graf i diffusion embedding nad subsetom.

        Implementacija prati Eq. (8)-(9) za lokalno skalirani afinitet i koristi
        sparse k-NN graf kao u implementacionom delu rada.

        Numerički koraci:
        1. k-NN pretraga nad subsetom,
        2. lokalne skale sigma_i = ||x_i - x_K||^2,
        3. sparse simetrični afinitet W,
        4. simetrična normalizacija D^{-1/2} W D^{-1/2},
        5. dominantni svojstveni parovi,
        6. diffusion coordinates λ ψ.
        """
        n_neighbors = max(self.knn_graph, self.local_scale_k) + 1
        knn = NearestNeighbors(n_neighbors=n_neighbors)
        knn.fit(x_subset)
        dists, inds = knn.kneighbors(x_subset)

        # Prvi sused je sam uzorak; izbacujemo ga.
        dists = dists[:, 1:]
        inds = inds[:, 1:]
        dist2 = dists ** 2

        sigma = dist2[:, self.local_scale_k - 1].copy()
        sigma[sigma <= 1e-12] = 1e-12

        k_use = min(self.knn_graph, inds.shape[1])
        rows = np.repeat(np.arange(x_subset.shape[0]), k_use)
        cols = inds[:, :k_use].reshape(-1)
        d2 = dist2[:, :k_use].reshape(-1)

        # Eq. (8): self-tuning affinity sa lokalnim skalama sigma_i, sigma_j.
        weights = np.exp(-d2 / (sigma[rows] * sigma[cols] + 1e-12))

        # Veza postoji ako je j u kNN(i) ili i u kNN(j): koristimo uniju veza.
        w_forward = coo_matrix((weights, (rows, cols)), shape=(x_subset.shape[0], x_subset.shape[0])).tocsr()
        w_backward = coo_matrix((weights, (cols, rows)), shape=(x_subset.shape[0], x_subset.shape[0])).tocsr()
        w = w_forward.maximum(w_backward)

        degrees = np.asarray(w.sum(axis=1)).ravel()
        degrees[degrees <= 1e-12] = 1e-12

        d_inv_sqrt = diags(1.0 / np.sqrt(degrees))
        normalized = d_inv_sqrt @ w @ d_inv_sqrt

        # Tražimo embedding_dim + 1 vektora, pa odbacujemo trivijalni prvi.
        k_eigs = min(embedding_dim + 1, x_subset.shape[0] - 2)
        eigvals, eigvecs = eigsh(normalized, k=k_eigs, which="LA", tol=1e-3, maxiter=500)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order][1 : embedding_dim + 1]
        eigvecs = eigvecs[:, order][:, 1 : embedding_dim + 1]

        # Desni svojstveni vektori Markov operatora dobijaju se iz simetrične forme.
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

    def _embed_all_points(
        self,
        features: np.ndarray,
        sample_idx: np.ndarray,
        model: DiffusionSubsetModel,
    ) -> np.ndarray:
        """
        Proširuje diffusion coordinates sa subseta na sve piksele slike.

        Koristimo Nyström-style proširenje:
        - za test tačku x računamo lokalno skalirani kernel prema subsetu,
        - normalizujemo ga u red-stohastičan vektor,
        - diffusion coordinate dobijamo kao P(x, ·) ψ_train.
        """
        coords = np.zeros((features.shape[0], model.coords_train.shape[1]), dtype=np.float32)
        coords[sample_idx] = model.coords_train

        remaining_idx = np.setdiff1d(np.arange(features.shape[0]), sample_idx, assume_unique=False)
        if remaining_idx.size == 0:
            return coords

        x_query = features[remaining_idx]
        k = min(self.extension_knn, model.x_train.shape[0])

        knn = NearestNeighbors(n_neighbors=max(k, self.local_scale_k))
        knn.fit(model.x_train)
        dists, inds = knn.kneighbors(x_query)
        dist2 = dists[:, :k] ** 2
        inds = inds[:, :k]

        sigma_query = dist2[:, min(self.local_scale_k, k) - 1].copy()
        sigma_query[sigma_query <= 1e-12] = 1e-12

        weights = np.exp(-dist2 / (sigma_query[:, None] * model.sigma_train[inds] + 1e-12))
        probs = weights / (weights.sum(axis=1, keepdims=True) + 1e-12)

        # Eq. analogon za coordinate extension pri t = 1: coord(x) = P(x, ·) ψ_train.
        coords_query = np.einsum("nk,nkm->nm", probs.astype(np.float32), model.psi_train[inds], optimize=True)
        coords[remaining_idx] = coords_query.astype(np.float32)
        return coords

    def _anomaly_score(
        self,
        coords: np.ndarray,
        image_shape: Tuple[int, int],
        window_radius: int,
        mask_radius: int,
    ) -> np.ndarray:
        """
        Računa anomaly score iz Eq. (19)-(20) u embedding prostoru.

        Implementacioni detalj:
        umesto eksplicitnog računanja suseda za svaki piksel i svaki njegov
        lokalni prozor, obilazimo sve relativne pomeraje (dx, dy) u prozoru i
        vektorizovano akumuliramo sličnosti. To daje isti rezultat, ali je mnogo
        brže u NumPy-u.
        """
        h, w = image_shape
        emb = coords.reshape(h, w, -1).astype(np.float32)

        rng = np.random.default_rng(self.random_seed)
        n_points = coords.shape[0]
        idx1 = rng.integers(0, n_points, size=self.score_pair_count)
        idx2 = rng.integers(0, n_points, size=self.score_pair_count)

        # Rad kaže: izaberu se nasumični parovi i meri se diffusion distance.
        # Globalna skala se zatim postavlja na alpha * var(distance).
        pair_dist = np.linalg.norm(coords[idx1] - coords[idx2], axis=1)
        sigma_bar = self.score_scale_factor * (float(np.var(pair_dist)) + 1e-12)

        sim_acc = np.zeros((h, w), dtype=np.float32)
        sim_count = np.zeros((h, w), dtype=np.float32)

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

        score = 1.0 - sim_acc / (sim_count + 1e-12)
        return np.clip(score, 0.0, 1.0)

    @staticmethod
    def _top_percent_mask(score: np.ndarray, percentile: float) -> np.ndarray:
        """
        Vraća masku top (100 - percentile)% piksela.

        Važan detalj: ne koristimo "score >= quantile" direktno, jer u slučaju
        mnogo istih vrednosti to može slučajno da vrati ogroman broj piksela.
        Umesto toga uzimamo tačno top-K po rangu.
        """
        flat = score.reshape(-1)
        top_fraction = max(1e-6, (100.0 - percentile) / 100.0)
        k = max(1, int(np.ceil(top_fraction * flat.size)))
        idx = np.argpartition(flat, -k)[-k:]
        mask = np.zeros(flat.size, dtype=bool)
        mask[idx] = True
        return mask.reshape(score.shape)


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Linearna normalizacija u 8-bit opseg 0..255."""
    image = image.astype(np.float32)
    mn = float(image.min())
    mx = float(image.max())
    if mx <= mn:
        return np.zeros_like(image, dtype=np.uint8)
    out = 255.0 * (image - mn) / (mx - mn)
    return np.clip(out, 0, 255).astype(np.uint8)


def remove_red_arrows(rgb: np.ndarray) -> np.ndarray:
    """
    Uklanja crvene strelice koje su nacrtane u Fig. 5 rada.

    Pošto korisnik traži test direktno na slikama iz rada, ove strelice bi inače
    postale lažne anomalije. Zato ih maskiramo jednostavnom detekcijom crvene
    boje i inpaint-ovanjem.
    """
    red_mask = (
        (rgb[:, :, 0] > 150)
        & (rgb[:, :, 0] > 1.4 * rgb[:, :, 1])
        & (rgb[:, :, 0] > 1.4 * rgb[:, :, 2])
    ).astype(np.uint8) * 255

    red_mask = cv2.dilate(red_mask, np.ones((5, 5), dtype=np.uint8), iterations=1)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, red_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)


def find_large_square_panels(page_rgb: np.ndarray, min_side: int = 150, max_side: int = 400) -> List[Tuple[int, int, int, int]]:
    """
    Nalazi velike kvadratne panele na renderovanoj stranici PDF-a.

    Ovo koristimo za automatsko sečenje Fig. 5 i Fig. 6 panela iz PDF stranica.
    """
    gray = cv2.cvtColor(page_rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray < 245).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    boxes: List[Tuple[int, int, int, int]] = []
    for idx in range(1, count):
        x, y, w, h, area = stats[idx]
        if area < 10_000:
            continue
        if min_side <= w <= max_side and min_side <= h <= max_side:
            boxes.append((int(x), int(y), int(w), int(h)))

    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes
