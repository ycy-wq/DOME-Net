"""Pure original DOME-Net (exact resnet_pyramid_s8, NO augmentation) trainer & leak-free evaluator.

Matches Fold_8_0 (resnet_pyramid_s8) identically:
  - align_a=(14, 14) for single-step x (5x227x99)
  - align_b=(28, 28) for multi-step z (5x227x495)
  - CE=0.5, metric=1.0, pull=0.5, push=0.8, supcon=0.2, margin=1.4, T=0.1, EMA=0.95
  - SGD lr=1e-2 (x0.6 every 15 epochs), momentum=0.9, wd=1e-4, grad_clip=1.0, batch=4, no aug
  - warmup_epochs=30, patience=10, max_epochs=100, seed=42
  - Test inference strictly uses training-set recomputed L2-normalized class mean prototypes
    (EMA prototypes and classifier head excluded from OSR metrics), evaluating Euclidean,
    radius_q95, and radius_q90 across U=2/5/8/10 and admission rates 95/90/85/80%.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import resnet_pyramid_s8  # noqa: F401 - required for deserializing Fold_8_0
from resnet_pyramid_s8 import ResNet18


SPLITS = {
    "0": [1, 2, 3, 4, 5, 6, 7, 8, 9, 13],
    "2": [0, 3, 6, 8, 10, 11, 13, 14, 16, 19],
    "3": [0, 1, 2, 4, 7, 9, 13, 15, 17, 18],
    "4": [1, 3, 4, 5, 9, 10, 12, 14, 16, 17],
    "5": [0, 4, 5, 6, 13, 14, 16, 17, 18, 19],
}
SEED_BASE = 2026

TRANSFORM_SINGLE = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            (0.29382405, 0.31110755, 0.333575, 0.3448717, 0.3354617),
            (0.08475687, 0.10914939, 0.16213238, 0.14575034, 0.12631622),
        ),
    ]
)
TRANSFORM_MULTI = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            (0.2978428, 0.3141507, 0.33672965, 0.345798, 0.337347),
            (0.07503843, 0.09711462, 0.14508125, 0.1299235, 0.11258475),
        ),
    ]
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CachedDualDataset(Dataset):
    def __init__(self, cache_split_dir: Path, classes: list[int], label_map: dict[int, int]) -> None:
        self.x_arrays = []
        self.z_arrays = []
        self.index_map: list[tuple[int, int, int]] = []
        for c_idx, cid in enumerate(classes):
            xa = np.load(cache_split_dir / f"class_{cid}_single.npy", mmap_mode="r")
            za = np.load(cache_split_dir / f"class_{cid}_multi.npy", mmap_mode="r")
            assert xa.shape[0] == za.shape[0]
            self.x_arrays.append(xa)
            self.z_arrays.append(za)
            y = label_map[cid]
            for i in range(xa.shape[0]):
                self.index_map.append((c_idx, i, y))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int):
        c_idx, row_idx, y = self.index_map[idx]
        x = torch.from_numpy(np.array(self.x_arrays[c_idx][row_idx], dtype=np.float32, copy=True))
        z = torch.from_numpy(np.array(self.z_arrays[c_idx][row_idx], dtype=np.float32, copy=True))
        return x, z, y


class MatDualDataset(Dataset):
    def __init__(self, root: Path, classes: list[int], label_map: dict[int, int]) -> None:
        self.samples: list[tuple[Path, int]] = []
        for cid in classes:
            for p in sorted((root / str(cid)).glob("*.mat")):
                self.samples.append((p, label_map[cid]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        d = loadmat(path, variable_names=["heatmaps", "heatmaps5"])
        x = TRANSFORM_SINGLE(d["heatmaps"].astype(np.float32))
        z = TRANSFORM_MULTI(d["heatmaps5"].astype(np.float32))
        return x, z, label


def collate(batch):
    xs, zs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(zs), torch.tensor(ys, dtype=torch.long)


def build_dataset(
    data_root: Path,
    cache_root: str,
    split_name: str,
    classes: list[int],
    label_map: dict[int, int],
) -> Dataset:
    if cache_root:
        cdir = Path(cache_root) / split_name
        if all((cdir / f"class_{c}_single.npy").exists() and (cdir / f"class_{c}_multi.npy").exists() for c in classes):
            return CachedDualDataset(cdir, classes, label_map)
    return MatDualDataset(data_root / split_name, classes, label_map)


def adjust_learning_rate(optimizer: torch.optim.Optimizer, epoch_idx: int, start_lr: float) -> float:
    lr = start_lr * (0.6 ** (epoch_idx // 15))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


@torch.no_grad()
def extract_embeddings(model: nn.Module, loader: DataLoader, device: torch.device):
    embs, labels = [], []
    for x, z, y in loader:
        _, emb = model(x.to(device, non_blocking=True), z.to(device, non_blocking=True), return_features=True)
        embs.append(emb.cpu().numpy().astype(np.float64))
        labels.append(y.numpy())
    return np.concatenate(embs, axis=0), np.concatenate(labels, axis=0)


def protocols(remaining: list[int]):
    out = []
    for u in (2, 5, 8, 10):
        n_folds = 1 if u == 10 else 2
        for f in range(n_folds):
            if u == len(remaining):
                unk = sorted(remaining)
            else:
                rng = np.random.default_rng(SEED_BASE + u * 100 + f)
                unk = sorted(rng.choice(remaining, size=u, replace=False).tolist())
            out.append({"n_unknown": u, "fold": f, "unknown": unk})
    return out


def eval_scores(known_scores: np.ndarray, unknown_scores: np.ndarray) -> dict[str, float]:
    labels = np.r_[np.ones(len(known_scores)), np.zeros(len(unknown_scores))]
    auroc = float(roc_auc_score(labels, np.r_[-known_scores, -unknown_scores]))
    res = {"auroc": auroc}
    for rate in (0.95, 0.90, 0.85, 0.80):
        pct = int(round(rate * 100))
        theta = float(np.quantile(known_scores, rate))
        res[f"fpr{pct}"] = float((unknown_scores <= theta).mean())
        res[f"accept{pct}"] = float((known_scores <= theta).mean())
        res[f"theta{pct}"] = theta
    return res


def run_open_set_eval(
    model: nn.Module,
    data_root: Path,
    cache_root: str,
    known: list[int],
    output_dir: Path,
    device: torch.device,
    workers: int,
) -> None:
    model.eval()
    remaining = [c for c in range(20) if c not in known]
    label_map = {c: i for i, c in enumerate(known)}

    tr_ds = build_dataset(data_root, cache_root, "train", known, label_map)
    kn_ds = build_dataset(data_root, cache_root, "val", known, label_map)
    uk_ds = build_dataset(data_root, cache_root, "val", remaining, {c: c for c in remaining})

    w_tr = 0 if isinstance(tr_ds, CachedDualDataset) else workers
    w_kn = 0 if isinstance(kn_ds, CachedDualDataset) else workers
    w_uk = 0 if isinstance(uk_ds, CachedDualDataset) else workers

    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=False, collate_fn=collate, num_workers=w_tr, pin_memory=True)
    kn_loader = DataLoader(kn_ds, batch_size=32, shuffle=False, collate_fn=collate, num_workers=w_kn, pin_memory=True)
    uk_loader = DataLoader(uk_ds, batch_size=32, shuffle=False, collate_fn=collate, num_workers=w_uk, pin_memory=True)

    tr_emb, tr_y = extract_embeddings(model, tr_loader, device)
    kn_emb, kn_y = extract_embeddings(model, kn_loader, device)
    uk_emb, uk_y = extract_embeddings(model, uk_loader, device)

    K = len(known)
    # Test prototypes strictly recomputed from training-set class means (L2-normalized); EMA prototypes excluded.
    protos = np.zeros((K, tr_emb.shape[1]), dtype=np.float64)
    r_q95 = np.zeros(K, dtype=np.float64)
    r_q90 = np.zeros(K, dtype=np.float64)
    for k in range(K):
        xk = tr_emb[tr_y == k]
        mu = xk.mean(axis=0)
        mu /= np.linalg.norm(mu) + 1e-12
        protos[k] = mu
        dk = np.linalg.norm(xk - mu[None, :], axis=1)
        r_q95[k] = float(np.quantile(dk, 0.95))
        r_q90[k] = float(np.quantile(dk, 0.90))

    def score_map(emb: np.ndarray):
        dists = np.linalg.norm(emb[:, None, :] - protos[None, :, :], axis=-1)
        pred = np.argmin(dists, axis=1)
        return (
            {
                "euclidean": dists.min(axis=1),
                "radius_q95": (dists / (r_q95[None, :] + 1e-12)).min(axis=1),
                "radius_q90": (dists / (r_q90[None, :] + 1e-12)).min(axis=1),
            },
            pred,
        )

    ks_map, kn_pred = score_map(kn_emb)
    us_map, _ = score_map(uk_emb)
    closed_acc = float((kn_pred == kn_y).mean())
    print(f"[EVAL] nearest_proto_closed_acc={closed_acc*100:.2f}%", flush=True)

    rows = []
    for proto in protocols(remaining):
        mask = np.isin(uk_y, proto["unknown"])
        for sname in ("euclidean", "radius_q95", "radius_q90"):
            m = eval_scores(ks_map[sname], us_map[sname][mask])
            rows.append(
                {
                    "score": sname,
                    "n_unknown": proto["n_unknown"],
                    "fold": proto["fold"],
                    "unknown_classes": json.dumps(proto["unknown"]),
                    "closed_acc": closed_acc,
                    **m,
                }
            )
            if proto["n_unknown"] == 10:
                print(
                    f"  [U=10] {sname:12s} ACC={closed_acc*100:.2f}% "
                    f"AUROC={m['auroc']*100:.2f}% FPR95={m['fpr95']*100:.2f}% "
                    f"(accept95={m['accept95']*100:.2f}%, FPR90={m['fpr90']*100:.2f}%, "
                    f"FPR85={m['fpr85']*100:.2f}%, FPR80={m['fpr80']*100:.2f}%, "
                    f"theta95={m['theta95']:.3f})",
                    flush=True,
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_protocol.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for sname in ("euclidean", "radius_q95", "radius_q90"):
        for u in (2, 5, 8, 10):
            sub = [r for r in rows if r["score"] == sname and r["n_unknown"] == u]
            summary.append(
                {
                    "score": sname,
                    "n_unknown": u,
                    "n_folds": len(sub),
                    "closed_acc": float(np.mean([r["closed_acc"] for r in sub])),
                    "auroc": float(np.mean([r["auroc"] for r in sub])),
                    "fpr95": float(np.mean([r["fpr95"] for r in sub])),
                    "accept95": float(np.mean([r["accept95"] for r in sub])),
                    "fpr90": float(np.mean([r["fpr90"] for r in sub])),
                    "fpr85": float(np.mean([r["fpr85"] for r in sub])),
                    "fpr80": float(np.mean([r["fpr80"] for r in sub])),
                }
            )
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    torch.save(
        {
            "train_emb": torch.from_numpy(tr_emb.astype(np.float32)),
            "train_labels": torch.from_numpy(tr_y),
            "known_emb": torch.from_numpy(kn_emb.astype(np.float32)),
            "known_labels": torch.from_numpy(kn_y),
            "unknown_emb": torch.from_numpy(uk_emb.astype(np.float32)),
            "unknown_labels": torch.from_numpy(uk_y),
            "known_classes": known,
            "r_q95": r_q95,
            "r_q90": r_q90,
        },
        output_dir / "eval_features.pt",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=list(SPLITS.keys()))
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--data-root", default="./data/CGDS_20")
    parser.add_argument(
        "--cache-root",
        default="",
    )
    parser.add_argument("--output-root", default="./outputs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--start-lr", type=float, default=1e-2)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--eval-only-checkpoint", default="")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)
    known = SPLITS[args.split]
    label_map = {c: i for i, c in enumerate(known)}
    exp_dir = Path(args.output_root) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only_checkpoint:
        obj = torch.load(args.eval_only_checkpoint, map_location=device, weights_only=False)
        assert isinstance(obj, torch.nn.Module), "Expected full s8 model checkpoint"
        assert obj.spatial_pyramid_a.align_size == (14, 14)
        assert obj.spatial_pyramid_b.align_size == (28, 28)
        model = obj.to(device).eval()
        print(
            f"EVAL_ONLY exp={args.exp_name} split={args.split} ckpt={args.eval_only_checkpoint} "
            f"align_a={model.spatial_pyramid_a.align_size} align_b={model.spatial_pyramid_b.align_size}",
            flush=True,
        )
        run_open_set_eval(model, data_root, args.cache_root, known, exp_dir / "eval", device, args.workers)
        return

    train_ds = build_dataset(data_root, args.cache_root, "train", known, label_map)
    val_ds = build_dataset(data_root, args.cache_root, "val", known, label_map)
    using_cache = isinstance(train_ds, CachedDualDataset)
    workers = 0 if using_cache else args.workers

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=32,
        shuffle=False,
        collate_fn=collate,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    model = ResNet18(
        num_classes=len(known),
        embedding_dim=64,
        base_channels=64,
        ce_weight=0.5,
        metric_weight=1.0,
        prototype_momentum=0.95,
        prototype_margin=1.4,
        prototype_pull_weight=0.5,
        prototype_push_weight=0.8,
        supcon_weight=0.2,
        supcon_temperature=0.1,
        dropout=0.5,
        embedding_dropout=0.2,
    ).to(device)
    assert model.spatial_pyramid_a.align_size == (14, 14)
    assert model.spatial_pyramid_b.align_size == (28, 28)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.start_lr,
        momentum=0.9,
        weight_decay=1e-4,
    )

    ckpt_path = exp_dir / "best_model_all.pth"
    state_path = exp_dir / "best_model_state.pth"
    metrics_path = exp_dir / "training_metrics.csv"
    fieldnames = [
        "epoch", "lr", "train_loss", "ce_loss", "metric_loss",
        "proto_pos", "proto_neg", "val_cls_acc", "sec",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(fieldnames)

    print(
        f"START exp={args.exp_name} split={args.split} device={device} "
        f"train={len(train_ds)} val={len(val_ds)} cache={using_cache} "
        f"batch={args.batch_size} lr={args.start_lr} aug=False "
        f"align_a={model.spatial_pyramid_a.align_size} align_b={model.spatial_pyramid_b.align_size}",
        flush=True,
    )

    best_val_acc = -1.0
    best_epoch = 0
    no_improve = 0

    for epoch_idx in range(args.max_epochs):
        current_epoch = epoch_idx + 1
        t0 = time.time()
        lr_now = adjust_learning_rate(optimizer, epoch_idx, args.start_lr)

        model.train()
        loss_sum = ce_sum = metric_sum = pos_sum = neg_sum = 0.0
        batches = 0

        for x, z, y in train_loader:
            x = x.to(device, non_blocking=True)
            z = z.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).long()

            optimizer.zero_grad(set_to_none=True)
            total_loss, _, _, ce_loss, metric_loss, aux = model(
                x, z, labels=y, compute_metric_loss=True
            )
            if not torch.isfinite(total_loss):
                continue
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not torch.isfinite(grad_norm):
                continue
            optimizer.step()

            loss_sum += float(total_loss)
            ce_sum += float(ce_loss)
            metric_sum += float(metric_loss)
            pos_sum += float(aux["proto_pos_dist"])
            neg_sum += float(aux["proto_neg_dist"])
            batches += 1

        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for x, z, y in val_loader:
                outputs, _ = model(
                    x.to(device, non_blocking=True),
                    z.to(device, non_blocking=True),
                    return_features=True,
                )
                val_correct += int((outputs.argmax(dim=1).cpu() == y).sum())
                val_total += y.numel()

        row = {
            "epoch": current_epoch,
            "lr": lr_now,
            "train_loss": loss_sum / max(batches, 1),
            "ce_loss": ce_sum / max(batches, 1),
            "metric_loss": metric_sum / max(batches, 1),
            "proto_pos": pos_sum / max(batches, 1),
            "proto_neg": neg_sum / max(batches, 1),
            "val_cls_acc": val_correct / max(val_total, 1),
            "sec": time.time() - t0,
        }
        print(
            "epoch={epoch:02d} lr={lr:.5f} loss={train_loss:.4f} ce={ce_loss:.4f} "
            "metric={metric_loss:.4f} pos={proto_pos:.3f} neg={proto_neg:.3f} "
            "val_cls_acc={val_cls_acc:.4f} sec={sec:.1f}".format(**row),
            flush=True,
        )
        with metrics_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row[k] for k in fieldnames])

        if current_epoch > args.warmup_epochs:
            if row["val_cls_acc"] > best_val_acc:
                best_val_acc = row["val_cls_acc"]
                best_epoch = current_epoch
                no_improve = 0
                torch.save(model.state_dict(), state_path)
                torch.save(model, ckpt_path)
                print(
                    f"  saved best epoch={best_epoch} val_cls_acc={best_val_acc:.4f}",
                    flush=True,
                )
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(
                        f"  early stop at epoch={current_epoch} (best_epoch={best_epoch})",
                        flush=True,
                    )
                    break

    print(f"TRAIN_DONE best_epoch={best_epoch} best_val_cls_acc={best_val_acc:.4f}", flush=True)
    model.load_state_dict(torch.load(state_path, map_location=device, weights_only=True))
    run_open_set_eval(model, data_root, args.cache_root, known, exp_dir / "eval", device, args.workers)


if __name__ == "__main__":
    main()

