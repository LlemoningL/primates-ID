# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Experiment 4 orchestrator — runs primatid.fewshot.train_metric for every
(dataset, k-shot, split, loss). Checkpoint-resuming: a split whose
results.json already has status "ok" is skipped.

Data contract:
  --datasets is a comma-separated list of "name:csv_path" pairs; the name is
  used in the output tree, the csv must be a two-column label,image_path file
  (individual level). Relative csv paths are resolved against the current
  working directory.

Usage:
  python -m primatid.fewshot.run_metric --loss supcon \
    --checkpoint /path/to/backbone.pth --datasets "alpha:/path/alpha.csv"
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

K_SHOTS_DEFAULT = [5, 10, 15, 20]
ALL_LOSSES = ["supcon", "circle"]
TIMEOUT_SECONDS = 7200

# repo/src — so child processes can import primatid without installation
_SRC_DIR = str(Path(__file__).resolve().parents[2])


def _child_env():
    env = dict(os.environ)
    env["XFORMERS_DISABLED"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = _SRC_DIR + (os.pathsep + existing if existing else "")
    return env


def parse_datasets(spec):
    """'name:csv,name:csv' → [(name, abs_csv_path)]"""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit(f'ERROR: --datasets entry must be "name:csv_path": {part!r}')
        name, csv_path = part.split(":", 1)
        csv_path = os.path.abspath(csv_path)
        if not os.path.exists(csv_path):
            raise SystemExit(f"ERROR: csv not found: {csv_path}")
        out.append((name.strip(), csv_path))
    return out


def run_one(name, csv_path, k_shot, split, loss, output_dir, checkpoint, device):
    out_dir = os.path.join(output_dir, loss, name, f"k{k_shot}", f"split{split}")
    result_path = os.path.join(out_dir, "results.json")

    if os.path.exists(result_path):
        try:
            r = json.load(open(result_path))
            if r.get("status") == "ok":
                return True, r
        except Exception:
            pass

    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, "-m", "primatid.fewshot.train_metric",
           "--loss", loss,
           "--checkpoint", checkpoint, "--dataset", csv_path,
           "--k-shot", str(k_shot), "--split", str(split),
           "--output", os.path.join(output_dir, loss), "--device", device]

    log_path = os.path.join(out_dir, "train.log")
    proc = None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=TIMEOUT_SECONDS, env=_child_env())
        os.makedirs(out_dir, exist_ok=True)  # re-ensure after subprocess
        with open(log_path, "w") as f:
            f.write(proc.stdout)
            if proc.stderr:
                f.write("\n\n=== STDERR ===\n")
                f.write(proc.stderr)
    except subprocess.TimeoutExpired:
        os.makedirs(out_dir, exist_ok=True)
        with open(log_path, "w") as f:
            f.write(f"TIMEOUT after {TIMEOUT_SECONDS}s\n")
        return False, {"status": "timeout", "dataset": name, "loss": loss,
                        "k_shot": k_shot, "split": split, "top1_macro": None}
    except Exception as e:
        os.makedirs(out_dir, exist_ok=True)
        with open(log_path, "w") as f:
            f.write(f"EXCEPTION: {e}\n")
        return False, {"status": "exception", "dataset": name, "loss": loss,
                        "k_shot": k_shot, "split": split, "top1_macro": None}

    if proc.returncode != 0:
        err = proc.stderr.strip().split("\n")[-3:] if proc.stderr else ["no stderr"]
        return False, {"status": "error", "dataset": name, "loss": loss,
                        "k_shot": k_shot, "split": split, "stderr_tail": err,
                        "top1_macro": None}

    if os.path.exists(result_path):
        try:
            r = json.load(open(result_path))
            return r.get("status") == "ok", r
        except Exception:
            return False, {"status": "corrupt", "dataset": name, "loss": loss,
                            "k_shot": k_shot, "split": split, "top1_macro": None}

    return False, {"status": "no_output", "dataset": name, "loss": loss,
                    "k_shot": k_shot, "split": split, "top1_macro": None}


def aggregate(output_dir, loss, names, k_shots, n_splits):
    """Aggregate per-split results for a given loss."""
    all_results = {}
    for ds in names:
        ds_results = {}
        for k in k_shots:
            per_top1, per_r1 = [], []
            for s in range(n_splits):
                rp = os.path.join(output_dir, loss, ds, f"k{k}", f"split{s}", "results.json")
                if os.path.exists(rp):
                    try:
                        r = json.load(open(rp))
                        if r.get("status") == "ok":
                            per_top1.append(r["top1_macro"])
                            per_r1.append(r["recall_1_macro"])
                    except Exception:
                        pass
            if per_top1:
                ds_results[str(k)] = {
                    "top1_macro_mean": round(float(np.mean(per_top1)), 2),
                    "top1_macro_std": round(float(np.std(per_top1)), 2),
                    "recall1_macro_mean": round(float(np.mean(per_r1)), 2),
                    "valid_splits": len(per_top1),
                }
        if ds_results:
            all_results[ds] = ds_results
    return all_results


def print_summary(results, loss, names, k_shots):
    print(f"\n--- {loss.upper()} ---")
    header = "  {:>14s}".format("Dataset")
    for k in k_shots:
        header += "  {:>14s}".format(f"K={k}")
    print(header)
    print("  " + "-" * (14 + 16 * len(k_shots)))
    for ds in names:
        if ds not in results:
            continue
        row = "  {:<14s}".format(ds)
        for k in k_shots:
            r = results[ds].get(str(k), {})
            if r.get("valid_splits", 0) > 0:
                row += "  {:5.1f}%±{:4.1f}".format(r["top1_macro_mean"], r["top1_macro_std"])
            else:
                row += "  {:>10s}".format("N/A")
        print(row)


def save_report(all_loss_results, output_dir, checkpoint, k_shots, n_splits):
    report = {
        "config": {
            "checkpoint": checkpoint,
            "model": "dinov2_vitb14_lora_metric",
            "losses": list(all_loss_results.keys()),
            "k_shots": k_shots,
            "n_splits": n_splits,
            "epochs_max": 100,
            "patience": 15,
            "lr": 1e-4,
            "weight_decay": 0.0,
            "lora_rank": 64,
            "supcon_temperature": 0.1,
            "circle_m": 0.25,
            "circle_gamma": 256.0,
            "knn_k": 20,
        },
        "results": all_loss_results,
    }
    report_path = os.path.join(output_dir, "baselines_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 4 orchestrator (metric learning) over "
                    "(dataset, k-shot, split, loss)")
    parser.add_argument("--loss", default="all", help="supcon, circle, or all")
    parser.add_argument("--checkpoint", required=True,
                        help="DINOv2 ViT-B/14 backbone checkpoint (.pth)")
    parser.add_argument("--datasets", required=True,
                        help='comma-separated "name:csv_path" pairs (individual-level CSVs)')
    parser.add_argument("--k-shots", default="5,10,15,20",
                        help="comma-separated subset of k-shots (paper protocol defaults)")
    parser.add_argument("--n-splits", type=int, default=5, help="paper protocol defaults")
    parser.add_argument("--output", default="results/fewshot_exp4")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="passed through to each train_metric child process")
    args = parser.parse_args()

    losses = ALL_LOSSES if args.loss == "all" else [args.loss]
    datasets = parse_datasets(args.datasets)
    names = [n for n, _ in datasets]
    k_shots = [int(x) for x in args.k_shots.split(",") if x.strip()]
    os.makedirs(args.output, exist_ok=True)

    total = len(datasets) * len(k_shots) * args.n_splits * len(losses)
    done, failed = 0, 0
    t0 = time.time()
    print(f"Total runs: {total}")

    all_loss_results = {}
    for loss_name in losses:
        print(f"\n{'='*50}")
        print(f"Loss: {loss_name.upper()}")
        print(f"{'='*50}")
        for ds_name, csv_path in datasets:
            print(f"  Dataset: {ds_name}")
            for k in k_shots:
                print(f"    K={k}  ", end="", flush=True)
                for s in range(args.n_splits):
                    ok, r = run_one(ds_name, csv_path, k, s, loss_name,
                                     args.output, args.checkpoint, args.device)
                    if ok and r.get("top1_macro") is not None:
                        done += 1
                        print(f"s{s}={r['top1_macro']:.1f}%  ", end="", flush=True)
                    elif ok:
                        print(f"s{s}=skip  ", end="", flush=True)
                    else:
                        failed += 1
                        print(f"s{s}=FAIL  ", end="", flush=True)
                print()

    elapsed = time.time() - t0
    print(f"\n{'='*50}")
    print(f"Done: {done}  Failed: {failed}  Time: {elapsed/60:.0f} min")
    print(f"{'='*50}")

    for loss_name in losses:
        results = aggregate(args.output, loss_name, names, k_shots, args.n_splits)
        print_summary(results, loss_name, names, k_shots)
        all_loss_results[loss_name] = results

    save_report(all_loss_results, args.output, args.checkpoint, k_shots, args.n_splits)


if __name__ == "__main__":
    main()
