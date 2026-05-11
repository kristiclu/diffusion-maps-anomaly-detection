from __future__ import annotations

import cv2
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from multiscale_diffusion_anomaly_detector import (
    DatasetEvaluation,
    DetectionResult,
    MultiscaleDiffusionAnomalyDetector,
    evaluate_detection,
    read_image_rgb,
    read_mask,
    rgb_to_grayscale,
    save_heatmap_panel,
    summarize_dataset_evaluation,
)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def resize_preserving_aspect(image, max_side: int):
    if max_side is None or max_side <= 0:
        return image
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def clear_generated_images(output_dir: Path) -> int:
    removed = 0
    for path in output_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            path.unlink()
            removed += 1
    return removed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pokreće višeskalnu diffusion-maps detekciju anomalija nad datasetom slika i sprema heatmape, detekcije i evaluaciju."
    )
    parser.add_argument("--max-side", type=int, default=256, help="Ako je zadano > 0, slika se proporcionalno smanjuje tako da dulja stranica bude najviše ova vrijednost.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Direktorij s ulaznim slikama.")
    parser.add_argument("--masks-dir", type=Path, default=None, help="Direktorij s ground-truth maskama. Ime maske treba odgovarati imenu slike.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Direktorij u koji se spremaju rezultati.")
    parser.add_argument("--recursive", action="store_true", help="Rekurzivno pretraži images-dir.")
    parser.add_argument("--final-threshold", type=float, default=0.6, help="Fiksni hard threshold na final score-u. Ako nije zadan, koristi se percentile prag.")
    parser.add_argument("--final-threshold-percentile", type=float, default=95.0, help="Percentil za hard threshold na finalnoj razini ako final-threshold nije zadan.")
    parser.add_argument("--suspicious-percentile", type=float, default=95.0, help="Percentil za suspicious propagation na međurazinama.")
    parser.add_argument("--min-component-area", type=int, default=20, help="Minimalna površina povezane komponente koja ostaje u završnoj detekciji.")
    parser.add_argument("--random-seed", type=int, default=0, help="Sjeme generatora slučajnih brojeva.")
    return parser.parse_args()


def find_images(images_dir: Path, recursive: bool) -> List[Path]:
    pattern = "**/*" if recursive else "*"
    images = [p for p in images_dir.glob(pattern) if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    images.sort()
    return images


def build_mask_lookup(masks_dir: Optional[Path]) -> Dict[str, Path]:
    if masks_dir is None:
        return {}
    lookup: Dict[str, Path] = {}
    for path in masks_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            lookup[path.stem] = path
    return lookup


def result_to_row(image_path: Path, result: DetectionResult, evaluation) -> Dict[str, object]:
    row: Dict[str, object] = {
        "image_name": image_path.name,
        "final_threshold": result.final_threshold,
        "pred_components": len(result.components),
    }
    row.update(
        {
            "pixel_precision": evaluation.pixel_precision,
            "pixel_recall": evaluation.pixel_recall,
            "pixel_f1": evaluation.pixel_f1,
            "pixel_iou": evaluation.pixel_iou,
            "gt_components": evaluation.gt_components,
            "matched_gt_components": evaluation.matched_gt_components,
            "false_alarm_components": evaluation.false_alarm_components,
            "miss_components": evaluation.miss_components,
            "detected_any": evaluation.detected_any,
        }
    )
    return row


def summary_to_json(summary: DatasetEvaluation) -> Dict[str, object]:
    return {
        "mean_pixel_precision": summary.mean_pixel_precision,
        "mean_pixel_recall": summary.mean_pixel_recall,
        "mean_pixel_f1": summary.mean_pixel_f1,
        "mean_pixel_iou": summary.mean_pixel_iou,
        "total_gt_components": summary.total_gt_components,
        "total_pred_components": summary.total_pred_components,
        "total_matched_gt_components": summary.total_matched_gt_components,
        "total_false_alarm_components": summary.total_false_alarm_components,
        "total_miss_components": summary.total_miss_components,
        "image_level_detection_rate": summary.image_level_detection_rate,
        "num_images": len(summary.per_image),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    removed_images = clear_generated_images(args.output_dir)
    heatmap_dir = args.output_dir / "heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)

    images = find_images(args.images_dir, args.recursive)
    if not images:
        raise SystemExit(f"Nema slika u direktoriju: {args.images_dir}")

    mask_lookup = build_mask_lookup(args.masks_dir)

    detector = MultiscaleDiffusionAnomalyDetector(
        suspicious_percentile=args.suspicious_percentile,
        final_threshold=args.final_threshold,
        final_threshold_percentile=args.final_threshold_percentile,
        min_component_area=args.min_component_area,
        random_seed=args.random_seed,
    )

    rows: List[Dict[str, object]] = []
    per_image_evals = []

    for image_path in images:
        rgb = read_image_rgb(image_path)
        rgb = resize_preserving_aspect(rgb, args.max_side)
        gray = rgb_to_grayscale(rgb)
        result = detector.detect(gray)

        gt_mask = None
        if image_path.stem in mask_lookup:
            gt_mask = read_mask(mask_lookup[image_path.stem], shape=gray.shape)

        evaluation = evaluate_detection(image_path.name, result, gt_mask)
        per_image_evals.append(evaluation)
        rows.append(result_to_row(image_path, result, evaluation))

        panel_path = heatmap_dir / f"{image_path.stem}_panel.png"
        save_heatmap_panel(panel_path, rgb=rgb, gray=gray, result=result, gt_mask=gt_mask)

    summary = summarize_dataset_evaluation(per_image_evals)

    csv_path = args.output_dir / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    json_path = args.output_dir / "summary_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_to_json(summary), f, indent=2, ensure_ascii=False)

    print(f"Obrađeno slika: {len(images)}")
    print(f"Obrisano starih slika prije pokretanja: {removed_images}")
    print(f"Heatmape spremljene u: {heatmap_dir}")
    print(f"Per-image metrics: {csv_path}")
    print(f"Summary metrics: {json_path}")


if __name__ == "__main__":
    main()
