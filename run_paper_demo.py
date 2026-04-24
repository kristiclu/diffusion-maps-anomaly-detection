from __future__ import annotations

"""
Demo skripta: izvlači test slike iz PDF-a rada i pokreće višeskalni
Diffusion Maps anomaly detector nad njima.

Konačni izlazi:
- izdvojeni paneli Fig. 5 (ulazne sonar slike iz rada),
- referentni paneli Fig. 6 (rezultati iz rada),
- naši rezultat-paneli sa istim tipom bojnog skaliranja,
- komparativni kolaž original / paper / reproducirano.
"""

import argparse
from pathlib import Path
from typing import List

import cv2
import fitz
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from multiscale_diffusion_anomaly import (
    MultiscaleDiffusionAnomalyDetector,
    find_large_square_panels,
    normalize_to_uint8,
    remove_red_arrows,
)


def render_pdf_page(pdf_path: Path, page_index_zero_based: int, scale: float = 2.0) -> np.ndarray:
    doc = fitz.open(pdf_path)
    page = doc[page_index_zero_based]
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return np.array(img)


def extract_fig5_inputs(pdf_path: Path, out_dir: Path, target_size: int = 200) -> List[np.ndarray]:
    """
    Fig. 5 je na 10. strani PDF-a (zero-based index 9).
    Izdvajamo 8 panela, uklanjamo crvene strelice i resajzujemo na 200x200.
    """
    page_rgb = render_pdf_page(pdf_path, page_index_zero_based=9, scale=2.0)
    boxes = find_large_square_panels(page_rgb)
    if len(boxes) != 8:
        raise RuntimeError(f"Očekivano 8 panela u Fig. 5, pronađeno {len(boxes)}")

    images: List[np.ndarray] = []
    raw_dir = out_dir / "fig5_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    labels = list("abcdefgh")
    for label, (x, y, w, h) in zip(labels, boxes):
        crop = page_rgb[y : y + h, x : x + w]
        crop = remove_red_arrows(crop)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        images.append(gray.astype(np.float32))
        Image.fromarray(gray.astype(np.uint8)).save(raw_dir / f"fig5_{label}.png")

    return images


def extract_fig6_reference(pdf_path: Path, out_dir: Path, target_size: int = 200) -> List[np.ndarray]:
    """
    Fig. 6 je na 11. strani PDF-a (zero-based index 10), gornjih 8 panela.
    """
    page_rgb = render_pdf_page(pdf_path, page_index_zero_based=10, scale=2.0)
    boxes = find_large_square_panels(page_rgb)
    if len(boxes) < 8:
        raise RuntimeError(f"Očekivano bar 8 panela na strani sa Fig. 6, pronađeno {len(boxes)}")

    boxes = boxes[:8]
    refs: List[np.ndarray] = []
    ref_dir = out_dir / "fig6_reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    labels = list("abcdefgh")
    for label, (x, y, w, h) in zip(labels, boxes):
        crop = page_rgb[y : y + h, x : x + w]
        crop = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        refs.append(crop)
        Image.fromarray(crop).save(ref_dir / f"fig6_ref_{label}.png")

    return refs


def save_single_panel_heatmaps(scores: List[np.ndarray], out_dir: Path) -> None:
    heat_dir = out_dir / "our_heatmaps"
    heat_dir.mkdir(parents=True, exist_ok=True)

    labels = list("abcdefgh")
    for label, score in zip(labels, scores):
        plt.figure(figsize=(3.0, 3.0))
        plt.imshow(score, cmap="jet", vmin=0.0, vmax=1.0)
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(heat_dir / f"our_score_{label}.png", dpi=180, bbox_inches="tight", pad_inches=0)
        plt.close()


def make_fig6_style_grid(scores: List[np.ndarray], out_path: Path) -> None:
    """Pravi 2x4 grid sa colorbar-om, vizuelno sličan Fig. 6."""
    labels = list("abcdefgh")
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    im = None
    for ax, label, score in zip(axes.ravel(), labels, scores):
        im = ax.imshow(score, cmap="jet", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"({label})", fontsize=10, pad=4)
    fig.subplots_adjust(right=0.90, wspace=0.08, hspace=0.15)
    cax = fig.add_axes([0.92, 0.18, 0.02, 0.64])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks(np.linspace(0.0, 1.0, 11))
    fig.suptitle("Naša reprodukcija finalnog anomaly score-a (Fig. 6 stil)", fontsize=13)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_reference_grid(refs: List[np.ndarray], out_path: Path) -> None:
    labels = list("abcdefgh")
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    for ax, label, ref_img in zip(axes.ravel(), labels, refs):
        ax.imshow(ref_img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"({label})", fontsize=10, pad=4)
    fig.suptitle("Referenca iz rada - Fig. 6", fontsize=13)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_comparison_grid(inputs: List[np.ndarray], refs: List[np.ndarray], scores: List[np.ndarray], out_path: Path) -> None:
    """
    Pravi 3 reda:
    - prvi red: ulazne slike (Fig. 5),
    - drugi red: reference iz rada (Fig. 6),
    - treći red: naša reprodukcija.
    """
    labels = list("abcdefgh")
    fig, axes = plt.subplots(3, 8, figsize=(16, 6.4))

    for col, (label, inp, ref, score) in enumerate(zip(labels, inputs, refs, scores)):
        axes[0, col].imshow(inp, cmap="gray", vmin=0, vmax=255)
        axes[1, col].imshow(ref)
        axes[2, col].imshow(score, cmap="jet", vmin=0.0, vmax=1.0)
        for row in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[0, col].set_title(f"({label})", fontsize=10, pad=3)

    axes[0, 0].set_ylabel("Fig. 5 ulaz", fontsize=11)
    axes[1, 0].set_ylabel("Paper Fig. 6", fontsize=11)
    axes[2, 0].set_ylabel("Naš rezultat", fontsize=11)

    fig.suptitle("Poređenje: original iz rada / referenca iz rada / reprodukcija", fontsize=14)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdf",
        type=Path,
        required=True,
        help="Putanja do PDF-a rada.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Direktorijum za rezultate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed za sampling u multiscale algoritmu.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    inputs = extract_fig5_inputs(args.pdf, args.out_dir, target_size=200)
    refs = extract_fig6_reference(args.pdf, args.out_dir, target_size=200)

    detector = MultiscaleDiffusionAnomalyDetector(random_seed=args.seed)
    scores: List[np.ndarray] = []

    for img in inputs:
        result = detector.detect(img)
        scores.append(result.final_score)

    save_single_panel_heatmaps(scores, args.out_dir)
    make_fig6_style_grid(scores, args.out_dir / "our_results_fig6_style.png")
    make_reference_grid(refs, args.out_dir / "paper_reference_fig6.png")
    make_comparison_grid(inputs, refs, scores, args.out_dir / "paper_vs_reproduction_comparison.png")

    # Dodatno: sačuvaj score mape i kao 8-bit slike, korisno za brzi pregled.
    score_dir = args.out_dir / "our_scores_uint8"
    score_dir.mkdir(parents=True, exist_ok=True)
    labels = list("abcdefgh")
    for label, score in zip(labels, scores):
        score_u8 = normalize_to_uint8(score)
        Image.fromarray(score_u8).save(score_dir / f"score_{label}.png")

    summary = (
        "Demo završen.\n"
        f"PDF: {args.pdf}\n"
        f"Izlazni direktorijum: {args.out_dir}\n"
        "Generisano: fig5_inputs/, fig6_reference/, our_heatmaps/,\n"
        "our_results_fig6_style.png, paper_reference_fig6.png,\n"
        "paper_vs_reproduction_comparison.png\n"
    )
    (args.out_dir / "README_RUN.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
