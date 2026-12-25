"""
Experiment 1: Noisy Label Detection with Pre-trained Multimodal Models (CLIP)

Purely visual-textual multimodal pipeline:
1. Encode all candidate class names using multi-template prompt ensembling
   (plus synonym-aware prompt expansion for multi-synonym ImageNet class names).
2. Encode all images using CLIP visual encoder (with optional horizontal-flip TTA).
3. Compute calibrated cross-modal probabilities P(c | image) and margin scores
   between the top predicted class and the annotated class.
4. Select the top-K (K=50) most likely mislabeled images and output their
   filenames along with predicted true labels.

Note: Filename prefixes are NEVER used during detection or label prediction.
An optional post-hoc evaluation routine (--evaluate) is provided solely for
verifying model performance against ImageNet synset-majority pseudo ground truth.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor


PROMPT_TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a clear photo of a {}.",
    "a close-up photo of a {}.",
    "a bright photo of a {}.",
    "a cropped photo of a {}.",
    "a good photo of a {}.",
    "a picture of a {}.",
    "a photo of one {}.",
    "itap of a {}.",
]


def build_class_prompts(class_name: str) -> List[str]:
    """Generate prompt ensemble for a class name, handling comma-separated synonyms."""
    synonyms = [s.strip() for s in class_name.split(",") if s.strip()]
    # Include the full class descriptor and individual synonyms (deduplicated)
    variants = [class_name]
    for syn in synonyms:
        if syn not in variants:
            variants.append(syn)

    prompts = []
    for variant in variants:
        for tmpl in PROMPT_TEMPLATES:
            prompts.append(tmpl.format(variant))
    return prompts


@torch.no_grad()
def encode_text_prototypes(
    model: CLIPModel,
    processor: CLIPProcessor,
    class_names: List[str],
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    """Compute L2-normalized text prototype embeddings for each candidate class."""
    class_embeddings = []

    for cls_name in class_names:
        prompts = build_class_prompts(cls_name)
        feats = []
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            inputs = processor(
                text=batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
            text_out = model.get_text_features(**inputs)
            text_out = F.normalize(text_out.float(), dim=-1)
            feats.append(text_out)

        cls_feat = torch.cat(feats, dim=0).mean(dim=0)
        cls_feat = F.normalize(cls_feat, dim=-1)
        class_embeddings.append(cls_feat)

    return torch.stack(class_embeddings, dim=0)  # [C, D]


@torch.no_grad()
def encode_images(
    model: CLIPModel,
    processor: CLIPProcessor,
    image_paths: List[Path],
    device: torch.device,
    batch_size: int = 32,
    use_tta: bool = True,
) -> torch.Tensor:
    """Compute L2-normalized visual embeddings for all images (with optional flip TTA)."""
    all_feats = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]

        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            img_feats = model.get_image_features(**inputs)
        img_feats = F.normalize(img_feats.float(), dim=-1)

        if use_tta:
            flipped_imgs = [ImageOps.mirror(im) for im in imgs]
            flip_inputs = processor(images=flipped_imgs, return_tensors="pt").to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                flip_feats = model.get_image_features(**flip_inputs)
            flip_feats = F.normalize(flip_feats.float(), dim=-1)
            img_feats = F.normalize(0.5 * (img_feats + flip_feats), dim=-1)

        all_feats.append(img_feats.cpu())

    return torch.cat(all_feats, dim=0)  # [N, D]


def detect_noisy_samples(
    records: List[Dict],
    class_names: List[str],
    image_feats: torch.Tensor,
    text_feats: torch.Tensor,
    logit_scale: float,
    num_noisy: int = 50,
    use_visual_prototype: bool = True,
    alpha_visual: float = 0.10,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Score each sample for label noise using multimodal cross-modal similarity
    (and optionally refined visual class prototypes estimated from high-confidence
    clean samples).
    """
    cls_to_idx = {c: idx for idx, c in enumerate(class_names)}

    # Cross-modal cosine similarity [N, C]
    text_sim = image_feats @ text_feats.cpu().T
    text_logits = logit_scale * text_sim
    text_probs = F.softmax(text_logits, dim=-1)

    if use_visual_prototype:
        # Build robust visual prototypes using images whose top-1 zero-shot
        # text prediction agrees with their annotated class (clean core set).
        top1_text_idx = text_probs.argmax(dim=-1)
        vis_prototypes = torch.zeros_like(text_feats.cpu())
        has_vis_proto = torch.zeros(len(class_names), dtype=torch.bool)

        for c_idx in range(len(class_names)):
            clean_indices = [
                i
                for i, rec in enumerate(records)
                if cls_to_idx[rec["annotation_cls"]] == c_idx
                and top1_text_idx[i].item() == c_idx
            ]
            if len(clean_indices) >= 2:
                proto = image_feats[clean_indices].mean(dim=0)
                vis_prototypes[c_idx] = F.normalize(proto, dim=-1)
                has_vis_proto[c_idx] = True

        # Fuse text similarity with visual prototype similarity where available
        vis_sim = image_feats @ vis_prototypes.T
        # Exclude self-contribution when computing similarity to own prototype
        # is negligible for small alpha, but keep fusion strictly weighted
        fused_sim = text_sim.clone()
        fused_sim[:, has_vis_proto] = (
            (1.0 - alpha_visual) * text_sim[:, has_vis_proto]
            + alpha_visual * vis_sim[:, has_vis_proto]
        )
        final_logits = logit_scale * fused_sim
        final_probs = F.softmax(final_logits, dim=-1)
    else:
        fused_sim = text_sim
        final_logits = text_logits
        final_probs = text_probs

    scored = []
    for i, rec in enumerate(records):
        ann_cls = rec["annotation_cls"]
        ann_idx = cls_to_idx[ann_cls]

        probs_i = final_probs[i]
        logits_i = final_logits[i]
        sim_i = fused_sim[i]

        pred_idx = int(probs_i.argmax().item())
        pred_cls = class_names[pred_idx]

        ann_prob = float(probs_i[ann_idx].item())
        pred_prob = float(probs_i[pred_idx].item())
        ann_sim = float(sim_i[ann_idx].item())
        pred_sim = float(sim_i[pred_idx].item())

        # Noise score: log-odds / logit gap between predicted class and annotated class.
        # Larger positive values strongly indicate the annotated label is wrong.
        logit_gap = float((logits_i[pred_idx] - logits_i[ann_idx]).item())
        prob_gap = pred_prob - ann_prob
        sim_gap = pred_sim - ann_sim

        # Rank of annotated class among all 97 classes (1 = top-1)
        sorted_indices = torch.argsort(probs_i, descending=True)
        ann_rank = int((sorted_indices == ann_idx).nonzero(as_tuple=True)[0].item()) + 1

        scored.append(
            {
                "filename": rec["filename"],
                "annotated_label": ann_cls,
                "predicted_true_label": pred_cls,
                "is_top1_mismatch": pred_idx != ann_idx,
                "annotated_rank": ann_rank,
                "annotated_prob": round(ann_prob, 6),
                "predicted_prob": round(pred_prob, 6),
                "prob_gap": round(prob_gap, 6),
                "annotated_sim": round(ann_sim, 6),
                "predicted_sim": round(pred_sim, 6),
                "sim_gap": round(sim_gap, 6),
                "noise_score": round(logit_gap, 6),
            }
        )

    scored_sorted = sorted(scored, key=lambda x: x["noise_score"], reverse=True)
    noisy_top_k = scored_sorted[:num_noisy]
    return noisy_top_k, scored_sorted


def evaluate_against_synset_gt(
    records: List[Dict],
    noisy_detected: List[Dict],
    all_scored: List[Dict],
) -> Dict:
    """
    Post-hoc verification ONLY: infer majority class per ImageNet synset ID
    to measure detection Precision/Recall/F1 and true-label recovery accuracy.
    """
    syn_counter: Dict[str, Counter] = defaultdict(Counter)
    for rec in records:
        synset = rec["filename"].split("_")[0]
        syn_counter[synset][rec["annotation_cls"]] += 1

    syn_true_cls = {syn: cnt.most_common(1)[0][0] for syn, cnt in syn_counter.items()}

    gt_noisy = {}
    for rec in records:
        synset = rec["filename"].split("_")[0]
        true_cls = syn_true_cls[synset]
        if rec["annotation_cls"] != true_cls:
            gt_noisy[rec["filename"]] = true_cls

    det_map = {item["filename"]: item for item in noisy_detected}
    gt_set = set(gt_noisy.keys())
    det_set = set(det_map.keys())

    tp_files = gt_set & det_set
    fp_files = det_set - gt_set
    fn_files = gt_set - det_set

    correct_true_label = sum(
        1 for fn in tp_files if det_map[fn]["predicted_true_label"] == gt_noisy[fn]
    )

    precision = len(tp_files) / len(det_set) if det_set else 0.0
    recall = len(tp_files) / len(gt_set) if gt_set else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    label_acc_on_tp = correct_true_label / len(tp_files) if tp_files else 0.0
    label_acc_overall = correct_true_label / len(gt_set) if gt_set else 0.0

    # Check boundary separation between 50th and 51st sample
    score_50 = all_scored[len(det_set) - 1]["noise_score"]
    score_51 = all_scored[len(det_set)]["noise_score"]

    wrong_label_details = [
        {
            "filename": fn,
            "annotated": det_map[fn]["annotated_label"],
            "predicted": det_map[fn]["predicted_true_label"],
            "gt_true": gt_noisy[fn],
            "noise_score": det_map[fn]["noise_score"],
        }
        for fn in sorted(tp_files)
        if det_map[fn]["predicted_true_label"] != gt_noisy[fn]
    ]

    return {
        "gt_noisy_count": len(gt_set),
        "detected_count": len(det_set),
        "true_positives": len(tp_files),
        "false_positives": sorted(list(fp_files)),
        "false_negatives": sorted(list(fn_files)),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "correct_true_labels": correct_true_label,
        "true_label_acc_on_tp": round(label_acc_on_tp, 4),
        "true_label_acc_overall": round(label_acc_overall, 4),
        "boundary_score_50th": score_50,
        "boundary_score_51st": score_51,
        "wrong_label_details": wrong_label_details,
    }


def save_outputs(
    output_dir: Path,
    noisy_detected: List[Dict],
    all_scored: List[Dict],
    image_dir: Path,
    model_name: str,
) -> None:
    """Save detection results (JSON, CSV, and diagnostic visualizations)."""
    # 1. Clean submission JSON (concise required fields + confidence info)
    concise_results = [
        {
            "filename": item["filename"],
            "annotated_label": item["annotated_label"],
            "true_label": item["predicted_true_label"],
            "noise_score": item["noise_score"],
            "annotated_prob": item["annotated_prob"],
            "predicted_prob": item["predicted_prob"],
        }
        for item in noisy_detected
    ]
    json_path = output_dir / "noisy_labels_detected.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(concise_results, f, indent=2, ensure_ascii=False)

    # 2. CSV format for easy reading / spreadsheet viewing
    csv_path = output_dir / "noisy_labels_detected.csv"
    fieldnames = [
        "rank",
        "filename",
        "annotated_label",
        "true_label",
        "noise_score",
        "annotated_prob",
        "predicted_prob",
        "annotated_sim",
        "predicted_sim",
        "annotated_rank",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, item in enumerate(noisy_detected, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "filename": item["filename"],
                    "annotated_label": item["annotated_label"],
                    "true_label": item["predicted_true_label"],
                    "noise_score": item["noise_score"],
                    "annotated_prob": item["annotated_prob"],
                    "predicted_prob": item["predicted_prob"],
                    "annotated_sim": item["annotated_sim"],
                    "predicted_sim": item["predicted_sim"],
                    "annotated_rank": item["annotated_rank"],
                }
            )

    # 3. Diagnostic plot: Noise score distribution & top-12 detected samples
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    scores = np.array([x["noise_score"] for x in all_scored])
    noisy_scores = scores[: len(noisy_detected)]
    clean_scores = scores[len(noisy_detected) :]

    # Left: Sorted noise score curve showing clear gap at Top-50
    display_name = Path(model_name).name
    axes[0].plot(
        np.arange(1, len(scores) + 1),
        scores,
        color="#1f77b4",
        linewidth=2,
        label="Logit Gap (Noise Score)",
    )
    axes[0].axvline(
        len(noisy_detected) + 0.5,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Top-{len(noisy_detected)} Cutoff",
    )
    axes[0].fill_between(
        np.arange(1, len(noisy_detected) + 1),
        noisy_scores,
        color="#d62728",
        alpha=0.18,
    )
    axes[0].set_title(f"Ranked Multimodal Noise Scores ({display_name})")
    axes[0].set_xlabel("Sample Rank (Sorted by Noise Score)")
    axes[0].set_ylabel("Noise Score: Logit(Pred) - Logit(Annotated)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Right: Histogram comparing clean vs noisy groups
    bins = np.linspace(0, max(scores) * 1.02, 35)
    axes[1].hist(
        clean_scores,
        bins=bins,
        color="#2ca02c",
        alpha=0.7,
        label=f"Clean Candidates (n={len(clean_scores)})",
    )
    axes[1].hist(
        noisy_scores,
        bins=bins,
        color="#d62728",
        alpha=0.75,
        label=f"Detected Noisy (n={len(noisy_scores)})",
    )
    axes[1].set_title("Noise Score Distribution: Clean vs. Detected Noisy")
    axes[1].set_xlabel("Noise Score")
    axes[1].set_ylabel("Number of Images")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "noise_score_distribution.png", dpi=180)
    plt.close(fig)

    # 4. Visual showcase of 12 representative detected noisy samples
    sample_indices = np.linspace(0, len(noisy_detected) - 1, 12, dtype=int)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, idx in zip(axes.flat, sample_indices):
        item = noisy_detected[idx]
        img = Image.open(image_dir / item["filename"]).convert("RGB")
        img = ImageOps.pad(img, (400, 300), color=(245, 245, 245))
        ax.imshow(img)
        ann_short = item["annotated_label"].split(",")[0]
        pred_short = item["predicted_true_label"].split(",")[0]
        ax.set_title(
            f"#{idx+1} {item['filename']}\n"
            f"Noisy: {ann_short}\n"
            f"True: {pred_short} ({item['predicted_prob']:.2f})",
            fontsize=9.5,
            pad=6,
        )
        ax.axis("off")
    plt.suptitle(
        "Representative Noisy Label Detections (CLIP Multimodal Model)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.6, w_pad=0.8)
    plt.savefig(output_dir / "noisy_samples_showcase.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 1: Multimodal Noisy Label Detection using CLIP"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to Experiment1 directory",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="openai/clip-vit-large-patch14",
        help="HuggingFace CLIP model ID",
    )
    parser.add_argument(
        "--num-noisy",
        type=int,
        default=50,
        help="Number of noisy samples to detect",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for image encoding",
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable horizontal-flip test-time augmentation",
    )
    parser.add_argument(
        "--no-visual-proto",
        action="store_true",
        help="Disable visual prototype refinement (use pure text-image zero-shot only)",
    )
    parser.add_argument(
        "--alpha-visual",
        type=float,
        default=0.10,
        help="Weight for visual prototype similarity fusion",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run post-hoc verification against ImageNet synset majority labels",
    )
    args = parser.parse_args()

    info_path = args.data_dir / "experiment_1_infos.json"
    image_dir = args.data_dir / "Experiment1_Image"

    with open(info_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    class_names = sorted({rec["annotation_cls"] for rec in records})
    image_paths = [image_dir / rec["filename"] for rec in records]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Device: {device}")
    print(f"[Info] Model: {args.model_name}")
    print(f"[Info] Loaded {len(records)} images across {len(class_names)} classes.")

    processor = CLIPProcessor.from_pretrained(args.model_name, use_fast=False)
    model = CLIPModel.from_pretrained(
        args.model_name, use_safetensors=True
    ).to(device)
    model.eval()

    print("[Step 1/3] Encoding class text prototypes with prompt ensembling...")
    text_feats = encode_text_prototypes(
        model=model,
        processor=processor,
        class_names=class_names,
        device=device,
    )

    print(
        f"[Step 2/3] Encoding {len(image_paths)} images "
        f"(TTA={'on' if not args.no_tta else 'off'})..."
    )
    image_feats = encode_images(
        model=model,
        processor=processor,
        image_paths=image_paths,
        device=device,
        batch_size=args.batch_size,
        use_tta=not args.no_tta,
    )

    logit_scale = float(model.logit_scale.exp().item())
    print(
        f"[Step 3/3] Scoring label noise (logit_scale={logit_scale:.2f}, "
        f"visual_proto={'on' if not args.no_visual_proto else 'off'})..."
    )
    noisy_detected, all_scored = detect_noisy_samples(
        records=records,
        class_names=class_names,
        image_feats=image_feats,
        text_feats=text_feats,
        logit_scale=logit_scale,
        num_noisy=args.num_noisy,
        use_visual_prototype=not args.no_visual_proto,
        alpha_visual=args.alpha_visual,
    )

    save_outputs(
        output_dir=args.data_dir,
        noisy_detected=noisy_detected,
        all_scored=all_scored,
        image_dir=image_dir,
        model_name=args.model_name,
    )

    print(f"\n[Done] Saved Top-{args.num_noisy} noisy labels to:")
    print(f"  - {args.data_dir / 'noisy_labels_detected.json'}")
    print(f"  - {args.data_dir / 'noisy_labels_detected.csv'}")
    print(f"  - {args.data_dir / 'noise_score_distribution.png'}")
    print(f"  - {args.data_dir / 'noisy_samples_showcase.png'}")

    top1_mismatch_count = sum(1 for x in all_scored if x["is_top1_mismatch"])
    print(
        f"\n[Summary] Total top-1 mismatches across dataset: {top1_mismatch_count}/{len(records)}"
    )
    print(
        f"[Summary] Noise score at rank 50: {all_scored[args.num_noisy - 1]['noise_score']:.4f} | "
        f"rank 51: {all_scored[args.num_noisy]['noise_score']:.4f}"
    )

    if args.evaluate:
        metrics = evaluate_against_synset_gt(records, noisy_detected, all_scored)
        print("\n[Post-hoc Verification against Synset Majority GT]")
        print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
