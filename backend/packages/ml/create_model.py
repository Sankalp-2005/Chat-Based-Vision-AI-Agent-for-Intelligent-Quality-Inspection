from __future__ import annotations

import random
import shutil
import tempfile
from pathlib import Path

from backend.config import get_settings
from backend.packages.ml.dataset_validation import SUPPORTED_IMAGE_SUFFIXES, validate_image_dataset


class CreateModel:
    @staticmethod
    def generate(dataset_path: str, output_path: str) -> tuple[str, dict, list[str]]:
        """Train a CNN model from a local dataset directory and save it locally."""

        import tensorflow as tf
        from keras import layers
        from tensorflow import keras  # type: ignore

        settings = get_settings()
        source_dataset_path = Path(dataset_path)
        validation_summary = validate_image_dataset(source_dataset_path)
        workspace_root = Path(tempfile.mkdtemp(prefix="cnn-training-"))
        try:
            working_dataset_path = workspace_root / "dataset"
            shutil.copytree(source_dataset_path, working_dataset_path)

            labels = validation_summary.labels
            test_dir = workspace_root / "test"
            test_dir.mkdir(parents=True, exist_ok=True)
            rng = random.Random(settings.cnn_seed)
            total_test_images = 0

            for label in labels:
                test_label_path = test_dir / label
                test_label_path.mkdir(parents=True, exist_ok=True)
                dataset_label_path = working_dataset_path / label
                image_names = [
                    entry.name
                    for entry in dataset_label_path.iterdir()
                    if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
                ]
                test_sample_size = min(len(image_names), int(len(image_names) * settings.cnn_test_split))
                test_images = rng.sample(image_names, test_sample_size) if test_sample_size else []
                total_test_images += len(test_images)
                for image_name in test_images:
                    shutil.move(str(dataset_label_path / image_name), str(test_label_path / image_name))

            train_ds = keras.utils.image_dataset_from_directory(
                directory=str(working_dataset_path),
                subset="training",
                label_mode="int",
                validation_split=settings.cnn_validation_split,
                seed=settings.cnn_seed,
                batch_size=settings.cnn_batch_size,
                image_size=(settings.cnn_image_size, settings.cnn_image_size),
                color_mode="rgb",
            )

            validation_ds = keras.utils.image_dataset_from_directory(
                directory=str(working_dataset_path),
                subset="validation",
                label_mode="int",
                validation_split=settings.cnn_validation_split,
                batch_size=settings.cnn_batch_size,
                seed=settings.cnn_seed,
                image_size=(settings.cnn_image_size, settings.cnn_image_size),
                color_mode="rgb",
            )

            test_ds = None
            if total_test_images:
                test_ds = keras.utils.image_dataset_from_directory(
                    directory=str(test_dir),
                    label_mode="int",
                    image_size=(settings.cnn_image_size, settings.cnn_image_size),
                    color_mode="rgb",
                    batch_size=settings.cnn_batch_size,
                    shuffle=False,
                )

            num_classes = len(train_ds.class_names)
            autotune = tf.data.AUTOTUNE
            train_ds = train_ds.cache().shuffle(settings.cnn_batch_size * 20).prefetch(buffer_size=autotune)
            validation_ds = validation_ds.cache().prefetch(buffer_size=autotune)

            base_model = tf.keras.applications.EfficientNetB0(
                include_top=False,
                weights="imagenet",
                input_shape=(settings.cnn_image_size, settings.cnn_image_size, 3),
            )
            base_model.trainable = False

            inputs = keras.Input(shape=(settings.cnn_image_size, settings.cnn_image_size, 3))
            x = base_model(inputs, training=False)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.3)(x)
            outputs = layers.Dense(num_classes, activation="softmax")(x)
            model = keras.Model(inputs, outputs)

            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            history = model.fit(train_ds, epochs=settings.cnn_epochs, validation_data=validation_ds)
            evaluation_ds = test_ds if test_ds is not None else validation_ds
            _, test_accuracy = model.evaluate(evaluation_ds)

            accuracy_dict = {
                "train_accuracy": history.history["accuracy"][-1],
                "validation_accuracy": history.history["val_accuracy"][-1],
                "test_accuracy": test_accuracy,
            }

            model_path = Path(output_path)
            if model_path.suffix != ".keras":
                model_path = model_path.with_suffix(".keras")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(model_path)

            return str(model_path), accuracy_dict, labels
        finally:
            shutil.rmtree(workspace_root, ignore_errors=True)


Create_model = CreateModel
