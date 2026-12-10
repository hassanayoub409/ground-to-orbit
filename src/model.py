"""The transfer-learning model: an ImageNet MobileNetV2 with a new classification head.

ACKNOWLEDGEMENT. `data_augmenter`, `landuse_model` and `unfreeze_top_layers` are adapted from the
"Transfer Learning with MobileNetV2" programming assignment of the Convolutional Neural Networks course
(Deep Learning Specialization, DeepLearning.AI, on Coursera). All rights to the original assignment code
are reserved by DeepLearning.AI. The changes made here:
  - 10 output units (softmax logits) instead of 1, because EuroSAT has 10 classes;
  - `weights` and `base_training` arguments, so the same network can also be trained from scratch;
  - Keras 3 imports (`tf.keras.layers.RandomFlip` instead of the removed `experimental.preprocessing` path)
    and `learning_rate=` instead of the removed `lr=`;
  - explicit layer names, so weights can be saved and loaded across Keras versions;
  - batch norm stays frozen during fine-tuning, which is what `training=False` achieved in TensorFlow 2.3
    (see `unfreeze_top_layers`).
"""
import tensorflow as tf
import tensorflow.keras.layers as tfl

from .data import IMG_SIZE

NUM_CLASSES = 10
BASE_LEARNING_RATE = 0.001     # as in the assignment
FINE_TUNE_AT = 120             # as in the assignment: layers 120+ of MobileNetV2 are unfrozen for fine-tuning

preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input


# ADAPTED from the assignment (Exercise 1)
def data_augmenter():
    '''
    Create a Sequential model composed of 2 layers
    Returns:
        tf.keras.Sequential
    '''
    data_augmentation = tf.keras.Sequential(name="data_augmentation")
    data_augmentation.add(tfl.RandomFlip('horizontal'))
    data_augmentation.add(tfl.RandomRotation(0.2))
    return data_augmentation


# ADAPTED from the assignment (Exercise 2, `alpaca_model`)
def landuse_model(image_shape=IMG_SIZE, data_augmentation=None, num_classes=NUM_CLASSES,
                  weights="imagenet", base_training=False):
    ''' Define a tf.keras model for land-use classification out of the MobileNetV2 model
    Arguments:
        image_shape -- Image width and height
        data_augmentation -- data augmentation function (default: data_augmenter())
        num_classes -- number of output classes
        weights -- "imagenet" for transfer learning, None to start from random weights
        base_training -- let batch norm follow the training flag (batch statistics while fitting, moving averages
                         at inference). Needed when training from scratch: random-init batch norm has no
                         statistics yet. For transfer learning it stays False, as in the assignment.
    Returns:
        tf.keras.model
    '''
    input_shape = image_shape + (3,)
    if data_augmentation is None:
        data_augmentation = data_augmenter()

    base_model = tf.keras.applications.MobileNetV2(input_shape=input_shape,
                                                   include_top=False,  # <== Important!!!!
                                                   weights=weights)

    # freeze the base model by making it non trainable (only for transfer learning)
    base_model.trainable = weights is None
    if base_training:
        # MobileNetV2's batch norm uses momentum 0.999: after 600 steps its inference statistics would still be
        # 55% the random-init defaults, which would unfairly cripple small from-scratch runs. 0.99 is Keras' default.
        for layer in base_model.layers:
            if isinstance(layer, tfl.BatchNormalization):
                layer.momentum = 0.99

    # create the input layer (Same as the imageNetv2 input size)
    inputs = tf.keras.Input(shape=input_shape, name="image")

    # apply data augmentation to the inputs
    x = data_augmentation(inputs)

    # data preprocessing using the same weights the model was trained on
    x = preprocess_input(x)

    # set training to False to avoid keeping track of statistics in the batch norm layer
    x = base_model(x) if base_training else base_model(x, training=False)

    # add the new classification layers
    # use global avg pooling to summarize the info in each channel
    x = tfl.GlobalAveragePooling2D(name="pool")(x)
    # include dropout with probability of 0.2 to avoid overfitting
    x = tfl.Dropout(0.2, name="dropout")(x)

    # use a prediction layer with one neuron per class
    outputs = tfl.Dense(num_classes, dtype="float32", name="classifier")(x)

    model = tf.keras.Model(inputs, outputs, name="landuse_mobilenetv2")

    return model


def base_of(model):
    """The MobileNetV2 inside the model (the assignment uses `model2.layers[4]`)."""
    return next(layer for layer in model.layers if layer.name.startswith("mobilenetv2"))


# ADAPTED from the assignment (Exercise 3)
def unfreeze_top_layers(model, fine_tune_at=FINE_TUNE_AT):
    """Unfreeze MobileNetV2 from layer `fine_tune_at` onwards; everything before stays frozen.

    Two Keras 3 differences from the assignment's TensorFlow 2.3 are handled here:
      - `base_model.trainable = True` does not reach the inner layers if the flag was already True,
        so every layer's flag is set explicitly;
      - an unfrozen BatchNormalization layer runs in training mode inside `fit()` even though the base is called
        with `training=False`, so its statistics drift from what is used at inference. The assignment's intent
        ("avoid keeping track of statistics in the batch norm layer") is kept by leaving batch norm frozen.
    """
    base_model = base_of(model)
    base_model.trainable = True
    # Freeze all the layers before the `fine_tune_at` layer (and batch norm everywhere)
    for i, layer in enumerate(base_model.layers):
        layer.trainable = i >= fine_tune_at and not isinstance(layer, tfl.BatchNormalization)
    return model


def compile_model(model, learning_rate):
    """Adam + sparse categorical cross-entropy on logits (the assignment's binary loss, for 10 classes)."""
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model


def count_trainable(model):
    return int(sum(tf.size(w).numpy() for w in model.trainable_weights))


def imagenet_classifier():
    """The original MobileNetV2 with its 1000-class ImageNet head, to show what ImageNet 'thinks' a tile is."""
    return tf.keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=True, weights="imagenet")


def imagenet_top_labels(model, images_160, top=3):
    """[(label, probability), ...] per image, with readable labels such as 'jigsaw puzzle'."""
    probs = model.predict(preprocess_input(tf.identity(images_160)), batch_size=32, verbose=0)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(probs, top=top)
    return [[(name.replace("_", " "), float(p)) for _, name, p in row] for row in decoded]
