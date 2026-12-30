"""Fine-tune EfficientNetB0 on lesion-grouped HAM10000 and export it to ONNX.

    python -m training.train             # about an hour on 4 CPU cores
    python -m training.train --epochs 1  # check that the pipeline runs

Everything that is chosen (temperature, review threshold) is chosen on validation lesions.
The official test set is read only by `training.evaluate`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import onnx
import tensorflow as tf
import tf2onnx
from onnx import TensorProto, helper

from src.dermascan.imaging import INPUT_SIZE
from training.data import CLASSES, ROOT, load
from training.metrics import MALIGNANT, fit_temperature, softmax, threshold_for_sensitivity

OUTPUT = ROOT / "models"
SEED, BATCH = 42, 32
PEAK_LEARNING_RATE = 5e-4
TARGET_SENSITIVITY = 0.95


def augment(image: tf.Tensor) -> tf.Tensor:
    """Skin has no up or down, and phones differ in framing and light."""
    image = tf.image.random_flip_left_right(tf.image.random_flip_up_down(image))
    image = tf.image.rot90(image, tf.random.uniform((), 0, 4, tf.int32))
    side = tf.random.uniform((), 0.75, 1.0)
    corner = tf.random.uniform((2,)) * (1 - side)
    box = tf.concat([corner, corner + side], 0)
    image = tf.image.crop_and_resize(image[None], box[None], [0], INPUT_SIZE)[0]
    image = tf.image.random_brightness(image, 25.0)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = image * tf.random.uniform((3,), 0.93, 1.07)
    return tf.clip_by_value(image, 0.0, 255.0)


def build() -> tuple[keras.Model, keras.Model]:
    """The classifier, and the same layers ending in logits and class activation maps."""
    backbone = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(*INPUT_SIZE, 3)
    )
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    pooled = keras.layers.GlobalAveragePooling2D()(backbone.output)
    head = keras.layers.Dense(len(CLASSES), name="head")
    logits = head(keras.layers.Dropout(0.4)(pooled))
    return keras.Model(backbone.input, logits), backbone


def class_weights(labels: np.ndarray) -> dict[int, float]:
    """Square root of inverse frequency: rare lesions count more without drowning the rest."""
    counts = np.bincount(labels, minlength=len(CLASSES))
    weights = np.sqrt(len(labels) / (len(CLASSES) * counts))
    return dict(enumerate(weights / np.average(weights, weights=counts)))


def export(model: keras.Model, backbone: keras.Model, path: Path) -> None:
    """One ONNX file: pixels in [0, 255] in, logits and one activation map per label out.

    With global average pooling before a linear layer, the class activation map is exactly
    what Grad-CAM would compute, so serving needs no gradients and no TensorFlow.
    """
    normal = next(x for x in backbone.layers if isinstance(x, keras.layers.Normalization))
    after = backbone.layers.index(normal) + 1
    while isinstance(backbone.layers[after], keras.layers.Rescaling):
        after += 1
    start = backbone.layers[after - 1].output
    # The first layers only scale the pixels; read that scale back from the layers themselves.
    scaling = keras.Model(backbone.input, start)
    zero, one = (scaling(np.full((1, *INPUT_SIZE, 3), v, "float32"))[0, 0, 0] for v in (0, 1))
    offset, scale = np.asarray(zero), np.asarray(one) - np.asarray(zero)

    kernel, bias = model.get_layer("head").get_weights()
    body = keras.Model(start, backbone.output)

    @tf.function(input_signature=[tf.TensorSpec((None, *INPUT_SIZE, 3), tf.float32, "scaled")])
    def serve(x):
        features = body(x, training=False)
        maps = tf.tensordot(features, tf.constant(kernel), 1)
        return {
            "logits": tf.identity(tf.reduce_mean(maps, (1, 2)) + bias, "logits"),
            "maps": tf.identity(maps, "maps"),
        }

    graph, _ = tf2onnx.convert.from_function(serve, serve.input_signature, opset=17)
    graph = graph.graph
    graph.initializer.extend(
        [
            helper.make_tensor("pixel_scale", TensorProto.FLOAT, [3], scale),
            helper.make_tensor("pixel_offset", TensorProto.FLOAT, [3], offset),
        ]
    )
    graph.input[0].name = "pixels"
    graph.node.insert(0, helper.make_node("Add", ["unit", "pixel_offset"], ["scaled"]))
    graph.node.insert(0, helper.make_node("Mul", ["pixels", "pixel_scale"], ["unit"]))
    result = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    result.ir_version = 9
    onnx.checker.check_model(result)
    onnx.save(result, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    keras.utils.set_random_seed(SEED)
    data = load()
    held = data["train_is_val"]
    x, y = data["train_x"][~held], data["train_y"][~held]
    val_x, val_y = data["train_x"][held], data["train_y"][held]

    training = (
        tf.data.Dataset.range(len(y))
        .shuffle(len(y), seed=SEED)
        .map(lambda i: (tf.numpy_function(lambda j: x[j], [i], tf.uint8), i))
        .map(lambda image, i: (tf.ensure_shape(image, (*INPUT_SIZE, 3)), tf.gather(y, i)))
        .map(lambda image, label: (augment(tf.cast(image, tf.float32)), label), tf.data.AUTOTUNE)
        .batch(BATCH, drop_remainder=True)
        .prefetch(4)
    )
    model, backbone = build()
    steps = args.epochs * (len(y) // BATCH)
    schedule = keras.optimizers.schedules.CosineDecay(
        PEAK_LEARNING_RATE / 20,
        max(1, steps - steps // 10),
        warmup_target=PEAK_LEARNING_RATE,
        warmup_steps=max(1, steps // 10),
    )
    model.compile(
        keras.optimizers.AdamW(schedule, weight_decay=1e-4, global_clipnorm=1.0, use_ema=True),
        keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    # No early stopping: the last averaged weights are used, so validation picks no epoch.
    model.fit(
        training,
        epochs=args.epochs,
        validation_data=tf.data.Dataset.from_tensor_slices((val_x, val_y)).batch(64),
        class_weight=class_weights(y),
        verbose=2,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "dermoscopy.onnx"
    model.save(args.output / "dermoscopy.keras")
    export(model, backbone, path)

    from training.evaluate import run_onnx

    logits = run_onnx(path, val_x)
    gap = float(np.abs(logits - model.predict(val_x, batch_size=64, verbose=0)).max())
    if gap > 0.01:
        raise RuntimeError(f"ONNX and Keras disagree by {gap:.4f}")
    temperature = fit_temperature(logits, val_y)
    risk = softmax(logits / temperature)[:, MALIGNANT].sum(axis=1)
    threshold = threshold_for_sensitivity(risk, np.isin(val_y, MALIGNANT), TARGET_SENSITIVITY)
    manifest = {
        "schema_version": 2,
        "architecture": "EfficientNetB0",
        "domain": "dermoscopy",
        "classes": CLASSES,
        "review_classes": [CLASSES[i] for i in MALIGNANT],
        "review_threshold": round(threshold, 4),
        "temperature": round(temperature, 4),
        "clinical_validation": False,
        "data": "HAM10000, ViDIR Group, Medical University of Vienna, CC BY-NC 4.0",
    }
    (args.output / "dermoscopy.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
