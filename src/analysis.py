"""Looking inside the trained network: features, class activation maps, feature-space maps, portable weights."""
import numpy as np
import tensorflow as tf

from .model import base_of, preprocess_input


# ---------------------------------------------------------------- forward pass with the features exposed
def features_and_logits(model, images_160, batch_size=64):
    """MobileNetV2 feature maps (N, 5, 5, 1280) and class logits (N, 10), in inference mode.

    Re-runs the model's own layers in order (augmentation is skipped, as it is at inference), so the logits are
    exactly those of `model(images, training=False)`.
    """
    base, head = base_of(model), model.get_layer("classifier")
    feats, logits = [], []
    for start in range(0, len(images_160), batch_size):
        x = preprocess_input(tf.convert_to_tensor(images_160[start:start + batch_size], tf.float32))
        f = base(x, training=False)
        feats.append(f.numpy())
        logits.append(head(tf.reduce_mean(f, axis=(1, 2))).numpy())
    return np.concatenate(feats), np.concatenate(logits)


def softmax(logits):
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------- class activation map
def class_activation_map(model, feature_map, class_index):
    """Where in the tile is the evidence for `class_index`? Returns a (5, 5) map scaled to [0, 1].

    The head is global average pooling + one dense layer, so a class score is the average over positions of
    (features at that position) . (that class's weights). The map shows that per-position contribution
    (B. Zhou et al., 2016, "Learning Deep Features for Discriminative Localization"). No gradients needed.
    """
    w = model.get_layer("classifier").kernel.numpy()[:, class_index]
    cam = np.maximum(feature_map @ w, 0)
    peak = cam.max()
    return cam / peak if peak > 0 else cam


# ---------------------------------------------------------------- the feature space
def pca_2d(features):
    """Project features (N, D) onto their two main directions. Returns (coords (N, 2), explained share of variance)."""
    centred = features - features.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    coords = centred @ vt[:2].T
    return coords, float((s[:2] ** 2).sum() / (s ** 2).sum())


def knn_accuracy(features, labels, k=5):
    """Leave-one-out k-nearest-neighbour accuracy (cosine similarity): are same-class tiles close together?"""
    unit = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    neighbours = np.argsort(-sim, axis=1)[:, :k]
    votes = labels[neighbours]
    pred = np.array([np.bincount(v, minlength=labels.max() + 1).argmax() for v in votes])
    return float((pred == labels).mean())


def confusion_matrix(true, pred, n=10):
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (true, pred), 1)
    return m


# ---------------------------------------------------------------- portable weights
def _key(variable):
    """'block_16_project/kernel'-style key. Stable across Keras 3 versions because every layer has a fixed name."""
    return getattr(variable, "path", variable.name).split(":")[0]


def save_weights_npz(model_or_layer, path):
    """Saves every weight (trainable or not, e.g. batch-norm statistics) in a plain .npz file."""
    weights = model_or_layer.weights
    np.savez_compressed(path, **{f"{i:04d}|{_key(v)}": v.numpy() for i, v in enumerate(weights)})


def load_weights_npz(model_or_layer, path):
    """Loads by name; if the names differ (another Keras version), falls back to the order, checking every shape."""
    data = np.load(path)
    stored = {k.split("|", 1)[1]: k for k in data.files}
    ordered = sorted(data.files)
    weights = model_or_layer.weights
    if len(ordered) != len(weights):
        raise ValueError(f"{path} holds {len(ordered)} weights, the model has {len(weights)}: different architecture?")
    by_name = all(_key(v) in stored for v in weights)
    for i, variable in enumerate(weights):
        value = data[stored[_key(variable)]] if by_name else data[ordered[i]]
        if tuple(value.shape) != tuple(variable.shape):
            raise ValueError(f"Shape mismatch for {_key(variable)}: file {value.shape} vs model {tuple(variable.shape)}")
        variable.assign(value)
