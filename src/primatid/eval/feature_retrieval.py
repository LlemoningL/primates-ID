# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Supervised feature retrieval + open-set rejection (same-domain new individuals
+ cross-dataset unknowns).

Protocols (mutually exclusive; default = closed-set 6A + open-set 6B):
  (default)  6A closed-set KNN (CE-LoRA + SupCon weights) + 6B open-set
             rejection (N_GALLERY_INDIVS gallery, max-similarity scores →
             ROC-AUC / EER / TPR@FPR)
  --frozen-knn    frozen-feature k-shot KNN retrieval (zero fine-tuning)
  --frozen-openset frozen-feature strict open-set rejection (zero fine-tuning)
  --openset       strict open-set rejection with retrained individual-disjoint
             weights (needs CE + SupCon weight dirs)

Data contract:
  --datasets-csv: comma-separated "name:csv_path" pairs; each csv is
  two-column label,image_path with label = integer individual id.
  Weight dirs (--ce-dir / --supcon-dir) must follow the fewshot train layout:
  {dir}/{name}/k{k}/split{s}/checkpoint.pth (lora_weights).

Usage:
  python -m primatid.eval.feature_retrieval --frozen-knn \\
    --checkpoint /path/to/backbone.pth --datasets-csv "alpha:/path/alpha.csv"
"""
import argparse, json, os, sys, time, warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from primatid.common.models import load_backbone, load_frozen_backbone
from primatid.common.splits import kshot_split
from primatid.common.transforms import TFM_EVAL
from primatid.fewshot.losses import individual_split

warnings.filterwarnings("ignore")


class ImagePathDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = np.array(labels, dtype=np.int64)
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def _resolve_path(p, csv_dir):
    """Relative image paths resolve against the CSV's directory; absolute paths are used as-is."""
    return p if os.path.isabs(p) else os.path.join(csv_dir, p)


def parse_datasets(spec):
    """'name:csv,name:csv' → [(name, abs_csv_path)]"""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit(f'ERROR: --datasets-csv entry must be "name:csv_path": {part!r}')
        name, csv_path = part.split(":", 1)
        csv_path = os.path.abspath(csv_path)
        if not os.path.exists(csv_path):
            raise SystemExit(f"ERROR: csv not found: {csv_path}")
        out.append((name.strip(), csv_path))
    return out


def build_backbone(checkpoint_path, lora_state=None, lora_rank=64):
    """Build backbone + LoRA. If lora_state given, load it (weights-only eval)."""
    model = load_backbone(checkpoint_path, lora_rank=lora_rank,
                          with_lora=True, freeze_backbone=False)
    if lora_state is not None:
        model.load_state_dict(lora_state, strict=False)
    model.eval()
    return model


def build_frozen(checkpoint_path):
    """Load frozen backbone (DINOv2 pretrained or adapted teacher) WITHOUT LoRA."""
    return load_frozen_backbone(checkpoint_path, num_register_tokens=0,
                                img_size_fallback=224)


def extract_features(model, paths, device, batch_size=32, num_workers=0):
    """Extract L2-normalized CLS embeddings."""
    ds = ImagePathDataset(paths, np.zeros(len(paths)), TFM_EVAL)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    all_feats = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            cls_token = model(images)
            feats = F.normalize(cls_token.float(), p=2, dim=1)
            all_feats.append(feats.cpu().numpy())
    return np.concatenate(all_feats)


def knn_retrieval(gallery_feats, gallery_labels, query_feats, query_labels, k=20):
    """KNN retrieval Top-1 macro. Same protocol as the retrieval layer."""
    gallery_feats = gallery_feats / (np.linalg.norm(gallery_feats, axis=1, keepdims=True) + 1e-8)
    query_feats = query_feats / (np.linalg.norm(query_feats, axis=1, keepdims=True) + 1e-8)
    sim = query_feats @ gallery_feats.T
    k_eff = min(k, gallery_feats.shape[0])
    topk_idx = np.argsort(-sim, axis=1)[:, :k_eff]
    gl = torch.as_tensor(gallery_labels)
    topk_labels = gl[topk_idx]
    pred, _ = torch.mode(topk_labels, dim=1)
    pred = pred.numpy()

    classes = np.unique(query_labels)
    per_class = []
    for c in classes:
        mask = query_labels == c
        if mask.sum() == 0:
            continue
        per_class.append(float((pred[mask] == c).mean()))
    macro = float(np.mean(per_class) * 100) if per_class else 0.0
    return macro


def open_set_metrics(gallery_feats, known_feats, unknown_feats, fpr_target=0.01):
    """max-similarity based open-set rejection metrics."""
    gallery_feats = gallery_feats / (np.linalg.norm(gallery_feats, axis=1, keepdims=True) + 1e-8)
    known_scores = np.max(known_feats @ gallery_feats.T, axis=1)
    unknown_scores = np.max(unknown_feats @ gallery_feats.T, axis=1)

    y_true = np.concatenate([np.ones(len(known_scores)), np.zeros(len(unknown_scores))])
    y_score = np.concatenate([known_scores, unknown_scores])

    # ROC-AUC (higher = better separation)
    from sklearn.metrics import roc_auc_score, roc_curve
    auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    # EER: point where FPR = 1 - TPR
    eer_idx = np.argmin(np.abs(fpr - (1 - tpr)))
    eer = float((fpr[eer_idx] + (1 - tpr[eer_idx])) / 2)

    # TPR@FPR=target
    tpr_at_fpr = None
    for f, t in zip(fpr, tpr):
        if f >= fpr_target:
            tpr_at_fpr = float(t)
            break
    if tpr_at_fpr is None:
        tpr_at_fpr = float(tpr[-1])

    return {
        "roc_auc": round(auc, 4),
        "eer": round(eer, 4),
        "tpr_at_fpr_target": round(tpr_at_fpr, 4),
        "n_known": int(len(known_scores)),
        "n_unknown": int(len(unknown_scores)),
        "known_score_mean": round(float(np.mean(known_scores)), 4),
        "known_score_std": round(float(np.std(known_scores)), 4),
        "unknown_score_mean": round(float(np.mean(unknown_scores)), 4),
        "unknown_score_std": round(float(np.std(unknown_scores)), 4),
    }


def load_ds(csv_path):
    """Individual-level CSV → (paths, remapped_labels 0..N-1, n_indivs)."""
    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    df = pd.read_csv(csv_path)
    labels = df.iloc[:, 0].values.astype(np.int64)
    paths = [_resolve_path(p, csv_dir) for p in df.iloc[:, 1].tolist()]
    # Remap labels to 0..N-1 contiguous
    uniq = sorted(set(labels.tolist()))
    label_map = {l: i for i, l in enumerate(uniq)}
    labels = np.array([label_map[l] for l in labels])
    return paths, labels, len(uniq)


def run_openset(args, datasets, device):
    """Strict open-set rejection (individual-level disjoint, CE + SupCon dual track).

    Depends on individual-split retrained weights:
      CE:     {ce_dir}/{name}/k{k}/split{s}/checkpoint.pth
      SupCon: {supcon_dir}/{name}/k{k}/split{s}/checkpoint.pth
    Training/evaluation share primatid.fewshot.losses.individual_split, so the
    known/unknown individuals are strictly identical and disjoint.
    """
    open_seeds = [int(s) for s in args.open_seeds.split(",")]
    all_results = {"supcon": {}, "ce": {}}

    for ds, csv_path in datasets:
        paths, labels, n_indivs = load_ds(csv_path)
        print(f"\n=== OpenSet {ds} ({n_indivs} indivs) ===", flush=True)
        for track, wdir in [("supcon", args.supcon_dir), ("ce", args.ce_dir)]:
            per_seed = []
            for s in open_seeds:
                known_set, unknown_set = individual_split(labels, s, args.open_frac)
                known_mask = np.isin(labels, list(known_set))
                unk_mask = np.isin(labels, list(unknown_set))
                known_idx = np.where(known_mask)[0]
                unk_idx = np.where(unk_mask)[0]

                # k-shot inside known (all known into the gallery bank; support = train gallery)
                gmask_k, qmask_k = kshot_split(labels[known_idx], args.k_shot, s)
                gallery_idx = known_idx[gmask_k]
                knownq_idx = known_idx[qmask_k]

                ckpt_path = f"{wdir}/{ds}/k{args.k_shot}/split{s}/checkpoint.pth"
                if not os.path.exists(ckpt_path):
                    print(f"  [warn] {track} {ds} k={args.k_shot} split={s}: no weights, skip", flush=True)
                    continue
                ck = torch.load(ckpt_path, map_location="cpu")
                model = build_backbone(args.checkpoint, lora_state=ck.get("lora_weights"),
                                       lora_rank=args.lora_rank).to(device)
                full_feats = extract_features(model, paths, device, batch_size=args.batch_size)
                g_feats = full_feats[gallery_idx]
                known_feats = full_feats[knownq_idx]
                unk_feats = full_feats[unk_idx]
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                if len(known_feats) < 1 or len(unk_feats) < 1:
                    print(f"  [warn] {track} {ds} split={s}: insufficient known/unknown, skip", flush=True)
                    continue
                m = open_set_metrics(g_feats, known_feats, unk_feats, args.fpr_target)
                m["seed"] = s
                m["n_known_indivs"] = len(known_set)
                m["n_unknown_indivs"] = len(unknown_set)
                m["n_gallery"] = int(len(gallery_idx))
                m["n_known_query"] = int(len(knownq_idx))
                m["n_unknown_query"] = int(len(unk_idx))
                per_seed.append(m)
                print(f"    {track} seed={s}: AUC={m['roc_auc']:.4f} EER={m['eer']:.4f} "
                      f"TPR@{args.fpr_target:.0%}={m['tpr_at_fpr_target']:.4f} "
                      f"(known={len(known_set)}, unknown={len(unknown_set)})", flush=True)

            if per_seed:
                agg = lambda key: round(float(np.mean([m[key] for m in per_seed])), 4)
                agg_std = lambda key: round(float(np.std([m[key] for m in per_seed])), 4)
                all_results[track][ds] = {
                    "roc_auc_mean": agg("roc_auc"), "roc_auc_std": agg_std("roc_auc"),
                    "eer_mean": agg("eer"), "eer_std": agg_std("eer"),
                    "tpr_at_fpr_target_mean": agg("tpr_at_fpr_target"),
                    "n_seeds": len(per_seed),
                    "n_known_indivs": per_seed[0]["n_known_indivs"],
                    "n_unknown_indivs": per_seed[0]["n_unknown_indivs"],
                    "per_seed": per_seed,
                }

    report = {
        "config": {
            "protocol": "strict-open-set-individual-disjoint",
            "checkpoint": args.checkpoint,
            "open_frac": args.open_frac,
            "open_seeds": open_seeds,
            "k_shot": args.k_shot,
            "fpr_target": args.fpr_target,
            "ce_dir": args.ce_dir,
            "supcon_dir": args.supcon_dir,
            "lora_rank": args.lora_rank,
            "device": device.type,
        },
        "results": all_results,
    }
    os.makedirs(args.output, exist_ok=True)
    out_path = os.path.join(args.output, "openset_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nOpenSet report saved to: {out_path}", flush=True)


def run_openset_frozen(args, datasets, device):
    """Strict open-set rejection (individual-level disjoint), frozen-feature track
    (zero training). Same individual_split / kshot_split / seeds / open_frac as
    the trained tracks; features extracted once per dataset, indexed by (k, seed)
    masks, so results are directly comparable per split."""
    open_seeds = [int(s) for s in args.open_seeds.split(",")]
    k_shots = [int(x) for x in args.k_shots.split(",") if x.strip()]
    model = build_frozen(args.checkpoint).to(device)
    os.makedirs(args.output, exist_ok=True)

    per_k = {k: {"frozen": {}} for k in k_shots}
    for ds, csv_path in datasets:
        paths, labels, n_indivs = load_ds(csv_path)
        print(f"\n=== OpenSet-frozen {ds} ({n_indivs} indivs, {len(paths)} imgs) ===", flush=True)
        loader = DataLoader(ImagePathDataset(paths, labels, TFM_EVAL),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=4, prefetch_factor=2)
        full_feats = []
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(device)
                cls_token = model(images)
                full_feats.append(F.normalize(cls_token.float(), p=2, dim=1).cpu().numpy())
        full_feats = np.concatenate(full_feats)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for k in k_shots:
            per_seed = []
            for s in open_seeds:
                known_set, unknown_set = individual_split(labels, s, args.open_frac)
                known_idx = np.where(np.isin(labels, list(known_set)))[0]
                unk_idx = np.where(np.isin(labels, list(unknown_set)))[0]
                gmask_k, qmask_k = kshot_split(labels[known_idx], k, s)
                gallery_idx = known_idx[gmask_k]
                knownq_idx = known_idx[qmask_k]
                g_feats = full_feats[gallery_idx]
                known_feats = full_feats[knownq_idx]
                unk_feats = full_feats[unk_idx]
                if len(known_feats) < 1 or len(unk_feats) < 1:
                    print(f"  [warn] {ds} k={k} seed={s}: insufficient known/unknown, skip", flush=True)
                    continue
                m = open_set_metrics(g_feats, known_feats, unk_feats, args.fpr_target)
                m["seed"] = s
                m["n_known_indivs"] = len(known_set)
                m["n_unknown_indivs"] = len(unknown_set)
                m["n_gallery"] = int(len(gallery_idx))
                m["n_known_query"] = int(len(knownq_idx))
                m["n_unknown_query"] = int(len(unk_idx))
                per_seed.append(m)
                print(f"    k={k} seed={s}: AUC={m['roc_auc']:.4f} EER={m['eer']:.4f} "
                      f"TPR@{args.fpr_target:.0%}={m['tpr_at_fpr_target']:.4f} "
                      f"(known={len(known_set)}, unk={len(unknown_set)})", flush=True)

            if per_seed:
                agg = lambda key: round(float(np.mean([m[key] for m in per_seed])), 4)
                agg_std = lambda key: round(float(np.std([m[key] for m in per_seed])), 4)
                per_k[k]["frozen"][ds] = {
                    "roc_auc_mean": agg("roc_auc"), "roc_auc_std": agg_std("roc_auc"),
                    "eer_mean": agg("eer"), "eer_std": agg_std("eer"),
                    "tpr_at_fpr_target_mean": agg("tpr_at_fpr_target"),
                    "tpr_at_fpr_target_std": agg_std("tpr_at_fpr_target"),
                    "n_seeds": len(per_seed),
                    "n_known_indivs": per_seed[0]["n_known_indivs"],
                    "n_unknown_indivs": per_seed[0]["n_unknown_indivs"],
                    "per_seed": per_seed,
                }
                print(f"  [{ds}] k={k}: AUC={per_k[k]['frozen'][ds]['roc_auc_mean']}"
                      f"±{per_k[k]['frozen'][ds]['roc_auc_std']}", flush=True)

    for k in k_shots:
        report = {
            "config": {
                "protocol": "strict-open-set-individual-disjoint",
                "mode": "frozen-features",
                "checkpoint": args.checkpoint,
                "open_frac": args.open_frac,
                "open_seeds": open_seeds,
                "k_shot": k,
                "fpr_target": args.fpr_target,
                "device": device.type,
            },
            "results": per_k[k],
        }
        out_dir = os.path.join(args.output, f"k{k}")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "openset_report.json"), "w") as f:
            json.dump(report, f, indent=2)
        print(f"OpenSet-frozen k={k} report saved to: {out_dir}/openset_report.json", flush=True)


def run_frozen_knn(args, datasets, device):
    """Frozen-feature k-shot KNN retrieval (no fine-tuning).

    Efficient: one feature extraction per dataset, then (k, seed) mask indexing.
    Uses the same kshot_split/seeds as the fewshot metric protocol, so results
    are directly comparable per split."""
    k_shots = [int(x) for x in args.k_shots.split(",") if x.strip()]
    seeds = range(args.n_splits)
    model = build_frozen(args.checkpoint).to(device)
    all_results = {}
    for ds, csv_path in datasets:
        paths, labels, n_indivs = load_ds(csv_path)
        print(f"  [{ds}] extracting features for all {len(paths)} images...", flush=True)
        loader = DataLoader(ImagePathDataset(paths, labels, TFM_EVAL),
                            batch_size=args.batch_size, shuffle=False, num_workers=4,
                            prefetch_factor=2)
        all_feats = []
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(device)
                cls_token = model(images)
                all_feats.append(F.normalize(cls_token.float(), p=2, dim=1).cpu().numpy())
        all_feats = np.concatenate(all_feats)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ds_res = {}
        for k in k_shots:
            macros = []
            for s in seeds:
                gmask, qmask = kshot_split(labels, k, s)
                g_labels = labels[gmask]
                q_labels = labels[qmask]
                if len(np.unique(g_labels)) < 2 or q_labels.shape[0] < 1:
                    continue
                macros.append(knn_retrieval(all_feats[gmask], g_labels,
                                            all_feats[qmask], q_labels, k=args.knn_k))
            if macros:
                ds_res[str(k)] = {
                    "macro_mean": round(float(np.mean(macros)), 2),
                    "macro_std": round(float(np.std(macros)), 2),
                    "n_seeds": len(macros),
                }
        all_results[ds] = ds_res
        print(f"  [{ds}] { {k: v['macro_mean'] for k, v in ds_res.items()} }", flush=True)
    report = {
        "config": {"protocol": "frozen-k-shot-knn-retrieval",
                   "checkpoint": args.checkpoint, "k_shots": k_shots,
                   "n_splits": args.n_splits, "knn_k": args.knn_k,
                   "device": device.type},
        "results": all_results,
    }
    os.makedirs(args.output, exist_ok=True)
    out = os.path.join(args.output, "frozen_kshot_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Frozen k-shot report saved to: {out}", flush=True)


def run_closed_set(args, datasets, device):
    """Default mode: 6A closed-set KNN (CE-LoRA + SupCon) + 6B open-set rejection."""
    k_shots = [int(x) for x in args.k_shots.split(",") if x.strip()]
    n_splits = args.n_splits
    n_gallery_indivs = args.n_gallery_indivs
    all_results = {"6A_closed_set": {}, "6B_open_set": {}}

    for ds, csv_path in datasets:
        paths, labels, n_indivs = load_ds(csv_path)
        print(f"\n{'='*60}\nDataset: {ds} ({n_indivs} indivs, {len(paths)} imgs)\n{'='*60}", flush=True)

        ce_ckpt_dir = os.path.join(args.ce_dir, ds)
        sc_ckpt_dir = os.path.join(args.supcon_dir, ds)
        ce_exists = os.path.isdir(ce_ckpt_dir)
        sc_exists = os.path.isdir(sc_ckpt_dir)

        # ── 6A: Closed-set retrieval ──
        ds_6a = {}
        for k in k_shots:
            per_split = {"ce_lora_knn": [], "supcon_knn": []}
            for s in range(n_splits):
                gmask, qmask = kshot_split(labels, k, s)
                g_paths = [paths[i] for i in np.where(gmask)[0]]
                q_paths = [paths[i] for i in np.where(qmask)[0]]
                g_labels = labels[gmask]
                q_labels = labels[qmask]
                if len(np.unique(g_labels)) < 2 or len(q_paths) < 1:
                    continue

                if ce_exists:
                    ck = torch.load(f"{ce_ckpt_dir}/k{k}/split{s}/checkpoint.pth",
                                    map_location="cpu")
                    model = build_backbone(args.checkpoint, lora_state=ck.get("lora_weights"),
                                           lora_rank=args.lora_rank).to(device)
                    g_feats = extract_features(model, g_paths, device, batch_size=args.batch_size)
                    q_feats = extract_features(model, q_paths, device, batch_size=args.batch_size)
                    macro = knn_retrieval(g_feats, g_labels, q_feats, q_labels, k=args.knn_k)
                    per_split["ce_lora_knn"].append(macro)
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                if sc_exists:
                    ck4 = torch.load(f"{sc_ckpt_dir}/k{k}/split{s}/checkpoint.pth",
                                     map_location="cpu")
                    model = build_backbone(args.checkpoint, lora_state=ck4.get("lora_weights"),
                                           lora_rank=args.lora_rank).to(device)
                    g_feats = extract_features(model, g_paths, device, batch_size=args.batch_size)
                    q_feats = extract_features(model, q_paths, device, batch_size=args.batch_size)
                    macro = knn_retrieval(g_feats, g_labels, q_feats, q_labels, k=args.knn_k)
                    per_split["supcon_knn"].append(macro)
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            if per_split["ce_lora_knn"]:
                ds_6a.setdefault(str(k), {})["ce_lora_knn"] = {
                    "macro_mean": round(float(np.mean(per_split["ce_lora_knn"])), 2),
                    "macro_std": round(float(np.std(per_split["ce_lora_knn"])), 2),
                }
            if per_split["supcon_knn"]:
                ds_6a.setdefault(str(k), {})["supcon_knn"] = {
                    "macro_mean": round(float(np.mean(per_split["supcon_knn"])), 2),
                    "macro_std": round(float(np.std(per_split["supcon_knn"])), 2),
                }

        all_results["6A_closed_set"][ds] = ds_6a
        print(f"  6A: {ds_6a}", flush=True)

        # ── 6B: Open-set rejection ──
        # Weights at k=5 split 0; gallery = n_gallery_indivs individuals.
        # Unknown sources: (a) same dataset, individuals not in gallery;
        # (b) cross-dataset. Prefer SupCon if present, else CE.
        wdir = sc_ckpt_dir if sc_exists else ce_ckpt_dir
        if not os.path.isdir(wdir):
            print("  [warn] no weights for 6B, skip", flush=True)
            continue

        ck = torch.load(f"{wdir}/k5/split0/checkpoint.pth", map_location="cpu")
        model = build_backbone(args.checkpoint, lora_state=ck.get("lora_weights"),
                               lora_rank=args.lora_rank).to(device)

        full_loader = DataLoader(ImagePathDataset(paths, labels, TFM_EVAL),
                                 batch_size=args.batch_size, shuffle=False, num_workers=4)
        all_feats = []
        with torch.no_grad():
            for images, _ in full_loader:
                images = images.to(device)
                cls_token = model(images)
                feats = F.normalize(cls_token.float(), p=2, dim=1)
                all_feats.append(feats.cpu().numpy())
        full_feats = np.concatenate(all_feats)

        # Cross-domain unknown: sample images from the other datasets (once)
        cross_paths = []
        for other_ds, other_csv in datasets:
            if other_ds == ds:
                continue
            o_paths, _, _ = load_ds(other_csv)
            rng = np.random.RandomState(42)
            idx = rng.choice(len(o_paths), size=min(50, len(o_paths)), replace=False)
            cross_paths.extend([o_paths[i] for i in idx])
            if len(cross_paths) >= 150:
                break
        cross_feats = None
        if len(cross_paths) > 0:
            cross_loader = DataLoader(
                ImagePathDataset(cross_paths, np.zeros(len(cross_paths)), TFM_EVAL),
                batch_size=args.batch_size, shuffle=False, num_workers=4)
            cross_feats_all = []
            with torch.no_grad():
                for images, _ in cross_loader:
                    images = images.to(device)
                    cls_token = model(images)
                    feats = F.normalize(cls_token.float(), p=2, dim=1)
                    cross_feats_all.append(feats.cpu().numpy())
            cross_feats = np.concatenate(cross_feats_all)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        same_metrics, cross_metrics = [], []
        for s in range(n_splits):
            gmask, qmask = kshot_split(labels, 5, s, n_gallery_indivs=n_gallery_indivs)
            g_labels = labels[gmask]
            gallery_indivs = np.unique(g_labels)
            known_mask = qmask & np.isin(labels, gallery_indivs)
            same_unk_mask = qmask & ~np.isin(labels, gallery_indivs)

            g_feats = full_feats[gmask]
            known_feats = full_feats[known_mask]
            same_unk_feats = full_feats[same_unk_mask]

            known_idx = np.where(known_mask)[0]
            same_unk_idx = np.where(same_unk_mask)[0]
            if len(known_idx) > 0 and len(same_unk_idx) > 0:
                same_metrics.append(open_set_metrics(g_feats, known_feats, same_unk_feats,
                                                     args.fpr_target))
                if cross_feats is not None:
                    cross_metrics.append(open_set_metrics(g_feats, known_feats, cross_feats,
                                                          args.fpr_target))

        ds_6b = {"same_domain": {}, "cross_domain": {}}
        if same_metrics:
            agg = lambda key: round(float(np.mean([m[key] for m in same_metrics])), 4)
            ds_6b["same_domain"] = {
                "roc_auc": agg("roc_auc"), "eer": agg("eer"),
                "tpr_at_fpr_target": agg("tpr_at_fpr_target"),
                "known_score_mean": agg("known_score_mean"),
                "unknown_score_mean": agg("unknown_score_mean"),
                "n_seeds": len(same_metrics),
                "n_known": same_metrics[0]["n_known"],
                "n_unknown": same_metrics[0]["n_unknown"],
            }
            if cross_metrics:
                ds_6b["cross_domain"] = {
                    "roc_auc": round(float(np.mean([m["roc_auc"] for m in cross_metrics])), 4),
                    "eer": round(float(np.mean([m["eer"] for m in cross_metrics])), 4),
                    "tpr_at_fpr_target": round(float(np.mean([m["tpr_at_fpr_target"] for m in cross_metrics])), 4),
                    "known_score_mean": agg("known_score_mean"),
                    "unknown_score_mean": round(float(np.mean([m["unknown_score_mean"] for m in cross_metrics])), 4),
                    "n_seeds": len(cross_metrics),
                    "n_known": cross_metrics[0]["n_known"],
                    "n_unknown": cross_metrics[0]["n_unknown"],
                }
            print(f"  6B same: {ds_6b['same_domain']}", flush=True)
            if "cross_domain" in ds_6b and ds_6b["cross_domain"]:
                print(f"  6B cross: {ds_6b['cross_domain']}", flush=True)

        all_results["6B_open_set"][ds] = ds_6b

    report = {
        "config": {"checkpoint": args.checkpoint, "k_shots": k_shots,
                   "n_splits": n_splits, "knn_k": args.knn_k,
                   "n_gallery_indivs_6b": n_gallery_indivs,
                   "fpr_target": args.fpr_target,
                   "ce_dir": args.ce_dir, "supcon_dir": args.supcon_dir,
                   "lora_rank": args.lora_rank, "device": device.type},
        "results": all_results,
    }
    os.makedirs(args.output, exist_ok=True)
    out = os.path.join(args.output, "report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {out}")


def main():
    parser = argparse.ArgumentParser(
        description="Feature retrieval + open-set rejection evaluation")
    parser.add_argument("--checkpoint", required=True,
                        help="base backbone checkpoint (.pth)")
    parser.add_argument("--output", default="results/fewshot_exp6")
    parser.add_argument("--datasets-csv", required=True,
                        help='comma-separated "name:csv_path" pairs (individual-level CSVs)')
    parser.add_argument("--frozen-knn", action="store_true",
                        help="frozen-feature k-shot KNN retrieval (no fine-tuning)")
    parser.add_argument("--frozen-openset", action="store_true",
                        help="frozen-feature strict open-set rejection (zero training)")
    parser.add_argument("--openset", action="store_true",
                        help="strict open-set rejection mode (individual-disjoint; "
                             "needs individual-split retrained weights)")
    parser.add_argument("--open-frac", type=float, default=1.0 / 3.0,
                        help="unknown individual fraction (paper protocol defaults)")
    parser.add_argument("--open-seeds", default="0,1,2,3,4",
                        help="comma-separated individual-split seeds")
    parser.add_argument("--k-shot", type=int, default=5,
                        help="single-k protocol (openset / 6B) (paper protocol defaults)")
    parser.add_argument("--k-shots", default="5,10,15,20",
                        help="k values for closed-set / frozen loops (paper protocol defaults)")
    parser.add_argument("--n-splits", type=int, default=5, help="paper protocol defaults")
    parser.add_argument("--n-gallery-indivs", type=int, default=5,
                        help="6B gallery bank individual count (paper protocol defaults)")
    parser.add_argument("--knn-k", type=int, default=20, help="paper protocol defaults")
    parser.add_argument("--fpr-target", type=float, default=0.01,
                        help="fixed false-positive rate target (paper protocol defaults)")
    parser.add_argument("--ce-dir", default=None,
                        help="CE-LoRA weights dir ({dir}/{name}/k{k}/split{s}/checkpoint.pth)")
    parser.add_argument("--supcon-dir", default=None,
                        help="SupCon weights dir ({dir}/{name}/k{k}/split{s}/checkpoint.pth)")
    parser.add_argument("--lora-rank", type=int, default=64, help="paper protocol defaults")
    parser.add_argument("--batch-size", type=int, default=32, help="paper protocol defaults")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="auto = cuda when available, else cpu")
    args = parser.parse_args()

    need_weights = not (args.frozen_knn or args.frozen_openset)
    if need_weights and (not args.ce_dir or not args.supcon_dir):
        parser.error("--ce-dir and --supcon-dir are required for the default "
                     "(6A/6B) and --openset protocols")
    if args.frozen_knn and args.frozen_openset:
        parser.error("--frozen-knn and --frozen-openset are mutually exclusive")
    if args.openset and (args.frozen_knn or args.frozen_openset):
        parser.error("--openset is mutually exclusive with the frozen protocols")

    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else "cpu")
    datasets = parse_datasets(args.datasets_csv)
    t0 = time.time()

    if args.frozen_knn:
        run_frozen_knn(args, datasets, device)
    elif args.frozen_openset:
        run_openset_frozen(args, datasets, device)
    elif args.openset:
        run_openset(args, datasets, device)
    else:
        run_closed_set(args, datasets, device)
    print(f"\nTotal time: {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
