"""Train the PCOSense PCOS ultrasound classifier.

Usage (from the project root):
    venv\\Scripts\\python training\\train.py
    venv\\Scripts\\python training\\train.py --data-dir "path\\to\\dataset"

The dataset folder must contain two class sub-folders. Sorted alphabetically, the first
must be the infected class and the second the non-infected class (e.g. "Infected" and
"Non - Infected"), matching CLASS_NAMES in app.py.

Outputs (overwritten on each successful run):
    model/final_model.h5          the model the app loads
    training/figures/Figure_1.png accuracy and loss per epoch
    training/figures/Figure_2.png confusion matrix (test set)
    training/figures/Figure_3.png precision-recall curve (test set)
    training/figures/Figure_4.png ROC curve (test set)
    training/results.txt          dataset summary and test-set metrics
"""
import argparse
import hashlib
import os
import random
import time
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")  # save charts to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (auc, classification_report, confusion_matrix,
                             precision_recall_curve, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
# Import from the Keras 3 package directly (it is what tf.keras points to in TF 2.16+);
# "tensorflow.keras.*" is a lazy alias that editors such as Pylance cannot resolve.
from keras.callbacks import EarlyStopping
from keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from keras.models import Sequential

SEED = 42
IMG_SIZE = (128, 128)  # must match IMG_SIZE in app.py
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT_DIR, "training")
FIG_DIR = os.path.join(TRAIN_DIR, "figures")
MODEL_PATH = os.path.join(ROOT_DIR, "model", "final_model.h5")
RESULTS_PATH = os.path.join(TRAIN_DIR, "results.txt")

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def fingerprint(img_bgr):
    """Coarse 16x16 greyscale fingerprint: identical for exact and near-identical copies."""
    small = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (16, 16), interpolation=cv2.INTER_AREA)
    return hashlib.md5((small // 16).tobytes()).hexdigest()


def load_data(data_dir):
    """Load images (uint8, RGB, resized) with duplicates removed.

    The dataset contains many copies of the same scan under different file names. Keeping
    them would put copies of one scan in both the training and test sets and inflate the
    test score, so only one image per fingerprint is kept. Fingerprints that appear under
    both classes have contradictory labels and are dropped.
    """
    class_names = sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)))
    if len(class_names) != 2:
        raise SystemExit(f"Expected 2 class folders in {data_dir}, found: {class_names}")
    first, second = class_names[0].lower(), class_names[1].lower()
    if "infected" not in first or "non" in first or "not" in first or not ("non" in second or "not" in second):
        raise SystemExit(f"Class folders {class_names} do not sort as [infected, non-infected]; "
                         "app.py would mislabel the results.")

    groups = defaultdict(list)  # fingerprint -> [(label, image)]
    total = unreadable = 0
    for label, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        for name in sorted(os.listdir(class_dir)):
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                continue
            total += 1
            img = cv2.imread(os.path.join(class_dir, name))
            if img is None:
                unreadable += 1
                continue
            key = fingerprint(img)
            if groups[key]:
                if all(lbl == label for lbl, _ in groups[key]):
                    continue  # duplicate of an image already kept
                groups[key].append((label, None))  # mark label conflict
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)  # same as app.py
            groups[key].append((label, img))

    images, labels, conflicts = [], [], 0
    for entries in groups.values():
        if len({lbl for lbl, _ in entries}) > 1:
            conflicts += 1
            continue
        labels.append(entries[0][0])
        images.append(entries[0][1])

    stats = {
        "total_files": total,
        "unreadable": unreadable,
        "unique": len(images),
        "duplicates_removed": total - unreadable - len(images) - conflicts,
        "conflicting_groups_dropped": conflicts,
    }
    return np.stack(images).astype(np.uint8), np.array(labels), class_names, stats


def make_dataset(x, y, batch_size, training):
    ds = tf.data.Dataset.from_tensor_slices((x, tf.one_hot(y, 2)))
    if training:
        ds = ds.shuffle(len(x), seed=SEED, reshuffle_each_iteration=True)

    def prep(img, lbl):
        img = tf.cast(img, tf.float32) / 255.0  # same normalisation as app.py
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.1)
            img = tf.image.random_contrast(img, 0.85, 1.15)
            img = tf.clip_by_value(img, 0.0, 1.0)
        return img, lbl

    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(input_shape, num_classes):
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def save_history_plot(history, path):
    plt.figure(figsize=(12, 5))
    for i, (metric, title) in enumerate([("accuracy", "Accuracy"), ("loss", "Loss")], start=1):
        plt.subplot(1, 2, i)
        plt.plot(history.history[metric], label="Train")
        plt.plot(history.history[f"val_{metric}"], label="Validation")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


def evaluate(model, x_test, y_test, class_names):
    """Evaluate on the held-out test set, save charts, and return a text report."""
    probs = model.predict(make_dataset(x_test, y_test, 64, training=False), verbose=0)
    y_pred = probs.argmax(axis=1)

    report = classification_report(y_test, y_pred, target_names=class_names, digits=4)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix (test set)")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Figure_2.png"), dpi=110)
    plt.close()

    # Curves treat the infected class (index 0) as the positive class
    y_pos = (y_test == 0).astype(int)
    p_pos = probs[:, 0]

    precision, recall, _ = precision_recall_curve(y_pos, p_pos)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f"Precision-Recall (area = {pr_auc:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve (positive = {class_names[0]}, test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Figure_3.png"), dpi=110)
    plt.close()

    fpr, tpr, _ = roc_curve(y_pos, p_pos)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="blue", label=f"ROC (area = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="grey", linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve (positive = {class_names[0]}, test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Figure_4.png"), dpi=110)
    plt.close()

    accuracy = float((y_pred == y_test).mean())
    text = (f"Test accuracy: {accuracy:.4f}\nROC AUC: {roc_auc:.4f}\nPR AUC: {pr_auc:.4f}\n\n"
            f"Confusion matrix (rows = true, cols = predicted; order {class_names}):\n{cm}\n\n"
            f"Classification report:\n{report}")
    return text


def main():
    parser = argparse.ArgumentParser(description="Train the PCOSense PCOS model")
    parser.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "PCOS (Tarin Dataset)"),
                        help="Folder with two class sub-folders: infected and non-infected")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be at least 1")
    if not os.path.isdir(args.data_dir):
        raise SystemExit(f"Dataset directory not found: {args.data_dir}")
    os.makedirs(FIG_DIR, exist_ok=True)
    started = time.time()

    print("Loading dataset from:", args.data_dir)
    x, y, class_names, stats = load_data(args.data_dir)
    print("Dataset:", stats, "classes:", class_names)

    # 70% train / 15% validation / 15% test, keeping class proportions in each part
    x_train, x_tmp, y_train, y_tmp = train_test_split(x, y, test_size=0.30, stratify=y, random_state=SEED)
    x_val, x_test, y_val, y_test = train_test_split(x_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    split_counts = {name: [int((part == i).sum()) for part in (y_train, y_val, y_test)]
                    for i, name in enumerate(class_names)}
    print("Split [train, val, test] per class:", split_counts)

    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}

    model = build_model((*IMG_SIZE, 3), len(class_names))
    model.summary()
    early_stop = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)
    history = model.fit(
        make_dataset(x_train, y_train, args.batch_size, training=True),
        validation_data=make_dataset(x_val, y_val, 64, training=False),
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=2,
    )
    save_history_plot(history, os.path.join(FIG_DIR, "Figure_1.png"))

    metrics_text = evaluate(model, x_test, y_test, class_names)
    print("\n" + metrics_text)

    # Save to a temporary file first so a failed save never leaves the app without a model
    tmp_path = MODEL_PATH + ".tmp.h5"
    model.save(tmp_path)
    os.replace(tmp_path, MODEL_PATH)

    epochs_run = len(history.history["loss"])
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write("PCOSense model training results\n")
        f.write(f"Trained: {time.strftime('%Y-%m-%d %H:%M')}  ({(time.time() - started) / 60:.1f} min)\n")
        f.write(f"Dataset: {args.data_dir}\n")
        f.write(f"Files: {stats['total_files']}, unreadable: {stats['unreadable']}, "
                f"duplicates removed: {stats['duplicates_removed']}, "
                f"conflicting-label groups dropped: {stats['conflicting_groups_dropped']}, "
                f"unique images used: {stats['unique']}\n")
        f.write(f"Split [train, val, test] per class: {split_counts}\n")
        f.write(f"Epochs run: {epochs_run}, best epoch (lowest validation loss): {best_epoch}\n\n")
        f.write(metrics_text)
    print(f"\nModel saved to {MODEL_PATH}\nResults saved to {RESULTS_PATH}\nCharts saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
