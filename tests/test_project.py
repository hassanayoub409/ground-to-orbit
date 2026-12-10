"""Run from the repo root:  python -m pytest -q

Uses random (weights=None) networks, so no download is needed.
"""
import numpy as np
import pytest
import tensorflow as tf

from src import data
from src.analysis import (class_activation_map, confusion_matrix, features_and_logits, knn_accuracy,
                          load_weights_npz, pca_2d, save_weights_npz, softmax)
from src.mapping import area_km2, cut_tiles, match_colours, to_tile
from src.model import base_of, compile_model, count_trainable, data_augmenter, landuse_model, unfreeze_top_layers
from src.theme import CLASS_COLOUR, FAMILY_OF
from train import epochs_for, restore, snapshot

RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def model():
    """Random weights avoid a download; freezing the base gives the same state as transfer learning."""
    m = landuse_model(weights=None)
    base_of(m).trainable = False
    return m


def images(n, size=160):
    return RNG.uniform(0, 255, (n, size, size, 3)).astype("float32")


# ---------------------------------------------------------------- the assignment's model
def test_data_augmenter_matches_the_assignment():
    aug = data_augmenter()
    assert aug.layers[0].name.startswith("random_flip") and aug.layers[0].mode == "horizontal"
    assert aug.layers[1].name.startswith("random_rotation")
    assert aug.layers[1].factor in (0.2, (-0.2, 0.2))      # Keras 3 stores the symmetric range
    assert len(aug.layers) == 2


def test_model_structure(model):
    assert [l.name for l in model.layers] == ["image", "data_augmentation", "mobilenetv2_1.00_160", "pool",
                                              "dropout", "classifier"]
    assert model.output_shape == (None, 10)
    assert model.get_layer("dropout").rate == 0.2
    assert count_trainable(model) == 1280 * 10 + 10          # stage 1: only the new head learns


def test_unfreeze_top_layers(model):
    unfreeze_top_layers(model, 120)
    base = base_of(model)
    bn = tf.keras.layers.BatchNormalization
    assert not any(l.trainable for l in base.layers[:120])
    assert all(l.trainable == (not isinstance(l, bn)) for l in base.layers[120:])
    assert count_trainable(model) > 1280 * 10 + 10
    unfreeze_top_layers(model, len(base.layers))             # nothing unfrozen = the frozen model again
    assert count_trainable(model) == 1280 * 10 + 10


def test_unfreezing_works_repeatedly(model):
    """Regression: Keras 3 ignores `trainable = True` when it is already True, so repeated calls once did nothing."""
    counts = []
    for at in (154, 140, 100, 0):
        unfreeze_top_layers(model, at)
        counts.append(count_trainable(model))
    assert counts == sorted(counts) and len(set(counts)) == 4
    unfreeze_top_layers(model, len(base_of(model).layers))


def test_fine_tuning_does_not_change_batch_norm_statistics():
    """Regression: an unfrozen batch-norm layer would update its statistics inside fit() despite training=False."""
    m = landuse_model(weights=None)
    base_of(m).trainable = False
    unfreeze_top_layers(m, 120)
    compile_model(m, 1e-4)
    norms = [l for l in base_of(m).layers[120:] if isinstance(l, tf.keras.layers.BatchNormalization)]
    before = [l.moving_mean.numpy().copy() for l in norms]
    gamma = norms[0].gamma.numpy().copy()
    x, y = data.fake_eurosat(n_per_class=2)
    m.fit(data.make_dataset(x, y, batch_size=10), epochs=1, verbose=0)
    assert all(np.array_equal(b, l.moving_mean.numpy()) for b, l in zip(before, norms))
    assert np.array_equal(gamma, norms[0].gamma.numpy())
    unfreeze_top_layers(m, len(base_of(m).layers))


def test_scratch_model_trains_everything_and_is_batch_independent_at_inference():
    m = landuse_model(weights=None, base_training=True)
    bns = [l for l in base_of(m).layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    assert bns and all(l.momentum == 0.99 for l in bns)
    assert count_trainable(m) == m.count_params() - sum(int(np.prod(v.shape)) for v in m.non_trainable_weights)
    x = images(4)
    assert np.allclose(m(x[:2], training=False).numpy(), m(x, training=False).numpy()[:2], atol=1e-5)


# ---------------------------------------------------------------- analysis
def test_features_reproduce_the_model_exactly(model):
    x = images(3)
    feats, logits = features_and_logits(model, x)
    assert feats.shape == (3, 5, 5, 1280)
    assert np.allclose(logits, model(x, training=False).numpy(), atol=1e-4)


def test_class_activation_map_adds_up_to_the_logit(model):
    x = images(1)
    feats, logits = features_and_logits(model, x)
    head = model.get_layer("classifier")
    w, b = head.kernel.numpy(), head.bias.numpy()
    assert np.allclose((feats[0] @ w).mean(axis=(0, 1)) + b, logits[0], atol=1e-4)
    cam = class_activation_map(model, feats[0], 3)
    assert cam.shape == (5, 5) and cam.min() >= 0 and cam.max() <= 1 + 1e-6


def test_weights_roundtrip(tmp_path, model):
    unfreeze_top_layers(model, 100)                          # different trainable flags than the fresh model
    for v in model.weights:
        if "moving_mean" in v.path or "classifier" in v.path:
            v.assign(RNG.normal(size=v.shape).astype("float32") * 0.01)
    save_weights_npz(model, tmp_path / "w.npz")
    fresh = landuse_model(weights=None)
    load_weights_npz(fresh, tmp_path / "w.npz")
    x = images(2)
    assert np.allclose(model(x, training=False).numpy(), fresh(x, training=False).numpy(), atol=1e-5)

    save_weights_npz(model.get_layer("classifier"), tmp_path / "head.npz")
    other = landuse_model(weights=None)
    load_weights_npz(other.get_layer("classifier"), tmp_path / "head.npz")
    assert np.allclose(other.get_layer("classifier").kernel.numpy(), model.get_layer("classifier").kernel.numpy())


def test_loading_into_a_different_architecture_fails(tmp_path, model):
    save_weights_npz(model.get_layer("classifier"), tmp_path / "head.npz")
    with pytest.raises(ValueError):
        load_weights_npz(model, tmp_path / "head.npz")


def test_snapshot_restore(model):
    saved = snapshot(model)
    before = model.get_layer("classifier").kernel.numpy().copy()
    model.get_layer("classifier").kernel.assign(np.zeros_like(before))
    restore(saved)
    assert np.array_equal(model.get_layer("classifier").kernel.numpy(), before)


def test_pca_knn_confusion_softmax():
    feats = np.r_[RNG.normal(0, 1, (20, 8)) + [6, 6, 6, 6, 0, 0, 0, 0], RNG.normal(0, 1, (20, 8)) + [0, 0, 0, 0, 6, 6, 6, 6]]
    labels = np.r_[np.zeros(20, int), np.ones(20, int)]
    coords, var = pca_2d(feats)
    assert coords.shape == (40, 2) and 0 < var <= 1
    assert knn_accuracy(feats, labels) == 1.0
    cm = confusion_matrix(np.array([0, 1, 1]), np.array([0, 1, 0]), n=2)
    assert cm.tolist() == [[1, 0], [1, 1]]
    assert np.allclose(softmax(np.array([[1.0, 2.0, 3.0]])).sum(), 1)


# ---------------------------------------------------------------- data
def test_split_is_stratified_and_disjoint():
    labels = np.repeat(np.arange(10), 50)
    train, val, test = data.stratified_split(labels)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert len(train) + len(val) + len(test) == len(labels)
    assert np.all(np.bincount(labels[test]) == 10) and np.all(np.bincount(labels[val]) == 5)


def test_per_class_subsets_are_nested():
    labels = np.repeat(np.arange(10), 30)
    idx = np.arange(len(labels))
    small, large = data.per_class_subset(idx, labels, 5), data.per_class_subset(idx, labels, 10)
    assert np.all(np.bincount(labels[small]) == 5) and set(small) <= set(large)


def test_dataset_pipeline():
    x, y = data.fake_eurosat(n_per_class=4)
    xb, yb = next(iter(data.make_dataset(x, y, batch_size=8, shuffle=True)))
    assert tuple(xb.shape) == (8, 160, 160, 3) and xb.dtype == tf.float32 and tuple(yb.shape) == (8,)
    assert 0 <= float(tf.reduce_min(xb)) and float(tf.reduce_max(xb)) <= 255


def test_epochs_for_small_sets():
    assert epochs_for(100, 32, 5, 150) == 38         # 4 steps per epoch
    assert epochs_for(20000, 32, 5, 150) == 5


# ---------------------------------------------------------------- mapping
def test_cut_tiles_grid():
    img = RNG.integers(0, 255, (200, 330, 3)).astype(np.uint8)
    tiles, rows, cols = cut_tiles(img, 64)
    assert (rows, cols) == (3, 5) and tiles.shape == (15, 64, 64, 3)
    tiles, rows, cols = cut_tiles(img, 64, stride=32)
    assert (rows, cols) == (5, 9)
    tiles, rows, cols = cut_tiles(img, 128)                  # e.g. a 5 m/pixel image: tiles are shrunk to 64
    assert tiles.shape[1:] == (64, 64, 3)
    with pytest.raises(ValueError):
        cut_tiles(img[:30, :30], 64)


def test_to_tile_and_colour_matching():
    assert to_tile(RNG.integers(0, 255, (300, 300, 3)).astype(np.uint8)).shape == (64, 64, 3)
    img = RNG.integers(100, 200, (50, 50, 3)).astype(np.uint8)
    out = match_colours(img, [80, 90, 100], [20, 20, 20]).reshape(-1, 3).astype(float)
    assert np.allclose(out.mean(0), [80, 90, 100], atol=1.5)
    assert np.isclose(area_km2(4, 64), 4 * 0.4096)


def test_every_class_has_a_family_and_colour():
    assert set(FAMILY_OF) == set(data.CLASS_NAMES) and set(CLASS_COLOUR) == set(data.CLASS_NAMES)
