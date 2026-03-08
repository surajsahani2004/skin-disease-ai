import argparse
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DEFAULT_CLASSES = ["Acne", "Eczema", "Psoriasis", "Melanoma", "Normal"]


def validate_dataset(dataset_dir: Path, class_names: list[str]) -> None:
    missing = [name for name in class_names if not (dataset_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing class folders in dataset directory: "
            + ", ".join(missing)
            + "\nExpected folder structure:\n"
            + "\n".join([f"- {dataset_dir / class_name}" for class_name in class_names])
        )


def build_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN for skin disease classification.")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="../dataset",
        help="Path to dataset directory containing class subfolders.",
    )
    parser.add_argument(
        "--output_model",
        type=str,
        default="skin_disease_model.h5",
        help="Output model file (.h5).",
    )
    parser.add_argument(
        "--output_classes",
        type=str,
        default="class_names.json",
        help="Output class metadata JSON file.",
    )
    parser.add_argument("--img_size", type=int, default=224, help="Image size for training.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument(
        "--class_names",
        type=str,
        default=",".join(DEFAULT_CLASSES),
        help="Comma-separated class names, e.g. Acne,Eczema,Psoriasis,Melanoma,Normal",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    output_model = Path(args.output_model).resolve()
    output_classes = Path(args.output_classes).resolve()
    class_names = [name.strip() for name in args.class_names.split(",") if name.strip()]
    if len(class_names) < 2:
        raise ValueError("At least 2 classes are required for training.")

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    validate_dataset(dataset_dir, class_names)

    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    train_gen = datagen.flow_from_directory(
        dataset_dir.as_posix(),
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="categorical",
        subset="training",
        classes=class_names,
        shuffle=True,
    )

    val_gen = datagen.flow_from_directory(
        dataset_dir.as_posix(),
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="categorical",
        subset="validation",
        classes=class_names,
        shuffle=False,
    )

    # Fail fast with a clear message if dataset is empty or badly populated.
    train_counts = np.bincount(train_gen.classes, minlength=len(class_names))
    val_counts = np.bincount(val_gen.classes, minlength=len(class_names))
    total_counts = train_counts + val_counts

    if int(total_counts.sum()) == 0:
        class_summary = ", ".join(
            [f"{class_name}=0" for class_name in class_names]
        )
        raise ValueError(
            "No training images found in dataset.\n"
            f"Checked directory: {dataset_dir}\n"
            f"Class counts: {class_summary}\n"
            "Add images into class folders before training."
        )

    missing_classes = [
        class_names[idx] for idx, count in enumerate(total_counts) if int(count) == 0
    ]
    if missing_classes:
        raise ValueError(
            "Some classes have zero images: "
            + ", ".join(missing_classes)
            + "\nPlease add at least one image for each class."
        )

    model = build_cnn((args.img_size, args.img_size, 3), len(class_names))
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    output_model.parent.mkdir(parents=True, exist_ok=True)
    output_classes.parent.mkdir(parents=True, exist_ok=True)

    callback_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6),
        callbacks.ModelCheckpoint(
            filepath=output_model.as_posix(),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callback_list,
    )

    loss, accuracy = model.evaluate(val_gen, verbose=0)
    print(f"Validation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy:.4f}")

    model.save(output_model.as_posix())
    print(f"Model saved to: {output_model}")

    with open(output_classes, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Class metadata saved to: {output_classes}")


if __name__ == "__main__":
    # Suppress noisy TensorFlow logs in local runs.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
