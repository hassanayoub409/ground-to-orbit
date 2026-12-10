"""Train the land-use classifiers on EuroSAT and run the experiments shown in the app.

    python train.py                                   # full run: about 45-75 minutes on a Colab T4 GPU
    python train.py --quick                           # smaller experiments: about 20-30 minutes
    python train.py --fake-data --smoke --out /tmp/smoke   # a few minutes on a CPU, checks the whole pipeline

Writes to --out (default models/):
    finetuned_weights.npz   the assignment's recipe: frozen MobileNetV2 + new head, then fine-tuning from layer 120
    frozen_head.npz         the new head after stage 1 only (the base is the untouched ImageNet MobileNetV2)
    scratch_weights.npz     the same architecture trained from random weights
    gallery.npz             test tiles with predictions and feature-space coordinates, for the app
    results.json            every number and curve the app shows
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src import data
from src.analysis import (confusion_matrix, features_and_logits, knn_accuracy, pca_2d, save_weights_npz,
                          softmax)
from src.model import (BASE_LEARNING_RATE, FINE_TUNE_AT, base_of, compile_model, count_trainable,
                       imagenet_classifier, imagenet_top_labels, landuse_model, unfreeze_top_layers)

HISTORY_KEYS = ("accuracy", "val_accuracy", "loss", "val_loss")
POLICY = {"name": "float32"}


def fresh_session():
    """clear_session() also resets the global dtype policy, so mixed precision is switched back on afterwards."""
    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy(POLICY["name"])


# ------------------------------------------------------------------ helpers
def fit(model, train_ds, val_ds, epochs, initial_epoch=0):
    start = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, initial_epoch=initial_epoch, verbose=2)
    return {k: [float(v) for v in history.history[k]] for k in HISTORY_KEYS if k in history.history}, \
        history, time.time() - start


def predict_logits(model, images, batch_size=128):
    ds = tf.data.Dataset.from_tensor_slices(images).batch(batch_size).map(data.to_model_input)
    return model.predict(ds, verbose=0).astype(np.float32)


def evaluate(logits, labels):
    pred = logits.argmax(axis=1)
    cm = confusion_matrix(labels, pred)
    return {"test_accuracy": float((pred == labels).mean()),
            "per_class": (cm.diagonal() / np.maximum(cm.sum(axis=1), 1)).tolist(),
            "confusion": cm.tolist()}


def pooled_features(model, images):
    feats, _ = features_and_logits(model, data.to_model_input(images).numpy())
    return feats.astype(np.float32).mean(axis=(1, 2))


def snapshot(model):
    """Weights keyed by the variable object itself: immune to order changes when layers are (un)frozen."""
    return [(v, v.numpy()) for v in model.weights]


def restore(saved):
    for variable, value in saved:
        variable.assign(value)


def epochs_for(n_images, batch_size, min_epochs, min_steps):
    """Small training sets get more epochs, so every run takes at least `min_steps` optimisation steps."""
    return max(min_epochs, math.ceil(min_steps / math.ceil(n_images / batch_size)))


# ------------------------------------------------------------------ the experiments
def transfer_run(train_ds, val_ds, args, fine_tune_at, on_stage1=None):
    """The assignment's recipe: stage 1 trains the new head on a frozen base; stage 2 fine-tunes the top layers."""
    keras.utils.set_random_seed(args.seed)
    model = compile_model(landuse_model(), BASE_LEARNING_RATE)
    print(f"\n=== Stage 1: frozen ImageNet MobileNetV2 + new head ({count_trainable(model):,} trainable weights) ===")
    hist1, history, secs1 = fit(model, train_ds, val_ds, args.epochs)
    if on_stage1:
        on_stage1(model)
    unfreeze_top_layers(model, fine_tune_at)
    compile_model(model, 0.1 * BASE_LEARNING_RATE)
    print(f"\n=== Stage 2: fine-tuning from layer {fine_tune_at} ({count_trainable(model):,} trainable weights) ===")
    # As in the assignment: the second fit starts at the last epoch of the first one.
    hist2, _, secs2 = fit(model, train_ds, val_ds, args.epochs + args.fine_tune_epochs,
                          initial_epoch=history.epoch[-1])
    return model, hist1, hist2, secs1, secs2


def depth_experiment(model, stage1_weights, train_ds, val_ds, test_x, test_y, args, main_result):
    """How many layers should be unfrozen? Every variant starts from the same stage-1 weights."""
    n_layers = len(base_of(model).layers)
    runs = []
    for at in sorted({min(a, n_layers) for a in args.depths}, reverse=True):
        if at == args.fine_tune_at:
            runs.append({**main_result, "fine_tune_at": at, "unfrozen_layers": n_layers - at})
            continue
        restore(stage1_weights)
        keras.utils.set_random_seed(args.seed)
        unfreeze_top_layers(model, at)
        compile_model(model, 0.1 * BASE_LEARNING_RATE)
        trainable = count_trainable(model)
        print(f"\n=== Depth experiment: fine-tune from layer {at} ({n_layers - at} layers, {trainable:,} weights) ===")
        hist, _, secs = fit(model, train_ds, val_ds, args.epochs + args.fine_tune_epochs, initial_epoch=args.epochs - 1)
        acc = evaluate(predict_logits(model, test_x), test_y)["test_accuracy"]
        runs.append({"fine_tune_at": at, "unfrozen_layers": n_layers - at, "trainable_weights": trainable,
                     "val_accuracy": hist["val_accuracy"][-1], "test_accuracy": acc, "seconds": round(secs, 1)})
        print(f"from layer {at}: test accuracy {acc:.4f}")
    return {"n_layers": n_layers, "runs": runs}


def efficiency_experiment(x_train, y_train, train_idx, test_x, test_y, args):
    """How many labelled tiles does each approach need? Same subsets for every approach."""
    rows = []
    for n in args.sizes:
        for seed in range(args.efficiency_seeds):
            idx = data.per_class_subset(train_idx, y_train, n, seed=seed)
            ds = data.make_dataset(x_train[idx], y_train[idx], shuffle=True, seed=seed)
            e_transfer = epochs_for(len(idx), data.BATCH_SIZE, args.epochs, args.min_steps)
            e_scratch = epochs_for(len(idx), data.BATCH_SIZE, args.scratch_epochs, 4 * args.min_steps)

            fresh_session()
            keras.utils.set_random_seed(seed)
            model = compile_model(landuse_model(), BASE_LEARNING_RATE)
            model.fit(ds, epochs=e_transfer, verbose=0)
            frozen = evaluate(predict_logits(model, test_x), test_y)["test_accuracy"]
            unfreeze_top_layers(model, args.fine_tune_at)
            compile_model(model, 0.1 * BASE_LEARNING_RATE)
            model.fit(ds, epochs=e_transfer, verbose=0)
            tuned = evaluate(predict_logits(model, test_x), test_y)["test_accuracy"]

            fresh_session()
            keras.utils.set_random_seed(seed)
            model = compile_model(landuse_model(weights=None, base_training=True), BASE_LEARNING_RATE)
            model.fit(ds, epochs=e_scratch, verbose=0)
            scratch = evaluate(predict_logits(model, test_x), test_y)["test_accuracy"]

            for method, acc, epochs in (("frozen", frozen, e_transfer), ("finetuned", tuned, 2 * e_transfer),
                                        ("scratch", scratch, e_scratch)):
                rows.append({"method": method, "n_per_class": n, "seed": seed, "test_accuracy": acc, "epochs": epochs})
            print(f"{n:5d} tiles per class, seed {seed}: frozen {frozen:.3f}  fine-tuned {tuned:.3f}  "
                  f"scratch {scratch:.3f}")
    return rows


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5, help="stage 1 epochs (assignment: 5)")
    ap.add_argument("--fine-tune-epochs", type=int, default=5, help="stage 2 epochs (assignment: 5)")
    ap.add_argument("--fine-tune-at", type=int, default=FINE_TUNE_AT)
    ap.add_argument("--scratch-epochs", type=int, default=15)
    ap.add_argument("--depths", default="154,140,120,100,70,0",
                    help="fine_tune_at values to compare (154 = nothing unfrozen, 0 = everything)")
    ap.add_argument("--sizes", default="10,50,250", help="tiles per class for the data-efficiency experiment")
    ap.add_argument("--efficiency-seeds", type=int, default=2)
    ap.add_argument("--min-steps", type=int, default=150, help="minimum optimisation steps per stage on small subsets")
    ap.add_argument("--quick", action="store_true", help="fewer depths, sizes and seeds (about half the time)")
    ap.add_argument("--smoke", action="store_true", help="1 epoch everywhere and tiny experiments: pipeline check")
    ap.add_argument("--fake-data", action="store_true", help="synthetic tiles instead of EuroSAT (smoke tests only)")
    ap.add_argument("--no-mixed-precision", action="store_true", help="mixed precision is used on GPUs by default")
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="use only this many tiles per class (0 = all). For quick CPU dry runs, not for results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    args.depths = [int(d) for d in args.depths.split(",")]
    args.sizes = [int(s) for s in args.sizes.split(",")]
    if args.quick:
        args.depths, args.sizes, args.efficiency_seeds, args.scratch_epochs = [154, 120, 70, 0], [10, 100], 1, 10
    if args.smoke:
        args.epochs = args.fine_tune_epochs = args.scratch_epochs = 1
        args.depths, args.sizes, args.efficiency_seeds, args.min_steps = [154, 120, 0], [5], 1, 2

    gpu = bool(tf.config.list_physical_devices("GPU"))
    if gpu and not args.no_mixed_precision:
        POLICY["name"] = "mixed_float16"
        keras.mixed_precision.set_global_policy(POLICY["name"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images, labels = data.fake_eurosat() if args.fake_data else data.download_eurosat()
    if args.max_per_class:
        keep = data.per_class_subset(np.arange(len(labels)), labels, args.max_per_class, seed=args.seed)
        images, labels = images[keep], labels[keep]
    train_idx, val_idx, test_idx = data.stratified_split(labels)
    test_x, test_y = images[test_idx], labels[test_idx]
    train_ds = data.make_dataset(images[train_idx], labels[train_idx], shuffle=True, seed=args.seed)
    val_ds = data.make_dataset(images[val_idx], labels[val_idx])
    print(f"{len(train_idx):,} train / {len(val_idx):,} validation / {len(test_idx):,} test tiles. GPU: {gpu}. "
          f"Policy: {keras.mixed_precision.global_policy().name}")

    rng = np.random.default_rng(args.seed)
    gallery_idx = np.concatenate([rng.permutation(np.where(test_y == c)[0])[:30] for c in range(10)])
    knn_idx = np.concatenate([rng.permutation(np.where(test_y == c)[0])[:100] for c in range(10)])

    # ---- 1. The assignment's recipe
    stage1 = {}

    def after_stage1(model):
        stage1["weights"] = snapshot(model)
        stage1["logits"] = predict_logits(model, test_x)
        stage1["gallery_features"] = pooled_features(model, test_x[gallery_idx])
        stage1["knn_features"] = pooled_features(model, test_x[knn_idx])
        save_weights_npz(model.get_layer("classifier"), out / "frozen_head.npz")

    model, hist1, hist2, secs1, secs2 = transfer_run(train_ds, val_ds, args, args.fine_tune_at, after_stage1)
    tuned_logits = predict_logits(model, test_x)
    frozen_eval, tuned_eval = evaluate(stage1["logits"], test_y), evaluate(tuned_logits, test_y)
    print(f"\nFrozen base: test accuracy {frozen_eval['test_accuracy']:.4f}   "
          f"fine-tuned: {tuned_eval['test_accuracy']:.4f}")
    save_weights_npz(model, out / "finetuned_weights.npz")
    tuned_gallery_features = pooled_features(model, test_x[gallery_idx])
    tuned_knn_features = pooled_features(model, test_x[knn_idx])
    main_depth_result = {"trainable_weights": count_trainable(model), "val_accuracy": hist2["val_accuracy"][-1],
                         "test_accuracy": tuned_eval["test_accuracy"], "seconds": round(secs2, 1)}

    # ---- 2. How many layers to unfreeze
    depth = depth_experiment(model, stage1["weights"], train_ds, val_ds, test_x, test_y, args, main_depth_result) \
        if args.depths else None

    # ---- 3. The same network from scratch
    fresh_session()
    keras.utils.set_random_seed(args.seed)
    scratch = compile_model(landuse_model(weights=None, base_training=True), BASE_LEARNING_RATE)
    print(f"\n=== From scratch: random weights, everything trainable ({count_trainable(scratch):,} weights) ===")
    scratch_hist, _, scratch_secs = fit(scratch, train_ds, val_ds, args.scratch_epochs)
    scratch_logits = predict_logits(scratch, test_x)
    scratch_eval = evaluate(scratch_logits, test_y)
    print(f"From scratch: test accuracy {scratch_eval['test_accuracy']:.4f}")
    save_weights_npz(scratch, out / "scratch_weights.npz")

    # ---- 4. How much data does each approach need?
    efficiency = efficiency_experiment(images, labels, train_idx, test_x, test_y, args) if args.sizes else []
    n_full = int(np.bincount(labels[train_idx]).min())
    efficiency += [{"method": m, "n_per_class": n_full, "seed": args.seed, "test_accuracy": e["test_accuracy"],
                    "epochs": ep, "full_training_set": True}
                   for m, e, ep in (("frozen", frozen_eval, args.epochs),
                                    ("finetuned", tuned_eval, args.epochs + args.fine_tune_epochs),
                                    ("scratch", scratch_eval, args.scratch_epochs))]

    # ---- 5. What does the original ImageNet classifier make of satellite tiles?
    fresh_session()
    imagenet = imagenet_classifier()
    imagenet_per_class = {}
    for c in range(10):
        idx = np.where(test_y == c)[0][:100]
        tops = imagenet_top_labels(imagenet, data.to_model_input(test_x[idx]), top=1)
        counts = Counter(row[0][0] for row in tops)
        imagenet_per_class[data.CLASS_NAMES[c]] = [[name, n / len(idx)] for name, n in counts.most_common(5)]

    # ---- 6. The gallery: sample tiles + the fine-tuned model's mistakes
    wrong = np.where(tuned_logits.argmax(1) != test_y)[0]
    pairs = Counter(zip(test_y[wrong], tuned_logits[wrong].argmax(1)))
    error_idx = []
    for (t, p), _ in pairs.most_common():
        error_idx += [i for i in wrong if test_y[i] == t and tuned_logits[i].argmax() == p][:4]
    in_gallery = set(gallery_idx.tolist())
    error_idx = np.array([i for i in error_idx if i not in in_gallery][:240], dtype=int)
    all_idx = np.concatenate([gallery_idx, error_idx]).astype(int)
    imagenet_top3 = imagenet_top_labels(imagenet, data.to_model_input(test_x[all_idx]), top=3)

    before_xy, before_var = pca_2d(stage1["gallery_features"])
    after_xy, after_var = pca_2d(tuned_gallery_features)
    np.savez_compressed(
        out / "gallery.npz", tiles=test_x[all_idx], labels=test_y[all_idx], test_index=all_idx,
        is_error_pick=np.r_[np.zeros(len(gallery_idx), bool), np.ones(len(error_idx), bool)],
        probs_finetuned=softmax(tuned_logits[all_idx]), probs_frozen=softmax(stage1["logits"][all_idx]),
        probs_scratch=softmax(scratch_logits[all_idx]),
        pca_before=before_xy.astype(np.float32), pca_after=after_xy.astype(np.float32),
        imagenet_labels=np.array([[name for name, _ in row] for row in imagenet_top3]),
        imagenet_probs=np.array([[p for _, p in row] for row in imagenet_top3], dtype=np.float32))

    mean, std = data.channel_stats(images[train_idx])
    results = {
        "config": {"epochs": args.epochs, "fine_tune_epochs": args.fine_tune_epochs, "fine_tune_at": args.fine_tune_at,
                   "scratch_epochs": args.scratch_epochs, "batch_size": data.BATCH_SIZE, "img_size": data.IMG_SIZE,
                   "base_learning_rate": BASE_LEARNING_RATE, "seed": args.seed, "train": len(train_idx),
                   "validation": len(val_idx), "test": len(test_idx), "fake_data": args.fake_data,
                   "smoke": args.smoke, "quick": args.quick, "min_steps": args.min_steps,
                   "max_per_class": args.max_per_class},
        "classes": data.CLASS_NAMES, "display_names": data.DISPLAY_NAMES,
        "channel_mean": mean, "channel_std": std,
        "models": {
            "frozen": {**frozen_eval, "seconds": round(secs1, 1), "trainable_weights": 1280 * 10 + 10},
            "finetuned": {**tuned_eval, "seconds": round(secs1 + secs2, 1),
                          "trainable_weights": main_depth_result["trainable_weights"]},
            "scratch": {**scratch_eval, "seconds": round(scratch_secs, 1), "trainable_weights": count_trainable(scratch),
                        "history": scratch_hist},
        },
        "history": {"stage1": hist1, "stage2": hist2},
        "depth": depth, "efficiency": efficiency,
        "feature_space": {"knn_before": knn_accuracy(stage1["knn_features"], test_y[knn_idx]),
                          "knn_after": knn_accuracy(tuned_knn_features, test_y[knn_idx]),
                          "knn_tiles": len(knn_idx), "pca_variance_before": before_var,
                          "pca_variance_after": after_var},
        "imagenet_per_class": imagenet_per_class,
        "environment": {"tensorflow": tf.__version__, "keras": keras.__version__, "gpu": gpu,
                        "policy": keras.mixed_precision.global_policy().name},
    }
    (out / "results.json").write_text(json.dumps(results))

    print(f"\nSaved to {out}/: finetuned_weights.npz, frozen_head.npz, scratch_weights.npz, gallery.npz, results.json")
    for name, info in results["models"].items():
        print(f"  {name:9s} test accuracy {info['test_accuracy']:.4f}")
    print(f"  feature-space 5-NN accuracy: before fine-tuning {results['feature_space']['knn_before']:.3f}, "
          f"after {results['feature_space']['knn_after']:.3f}")


if __name__ == "__main__":
    main()
