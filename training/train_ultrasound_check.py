"""Train the "is this an ultrasound scan?" detector used by app.py to reject other images.

Usage (from the project root, after `pip install -r training/requirements.txt`):
    venv\\Scripts\\python training\\train_ultrasound_check.py

Positive examples: the de-duplicated scans of the PCOS training dataset (both classes).
Negative examples:
  * crops of ordinary photos/illustrations found on this computer (see PHOTO_SOURCES;
    missing folders are skipped), converted to greyscale most of the time, and
  * generated images: grey gradients (linear, radial, angular, multi-stop, banded),
    noise and texture fields, shapes, text, stripes/checkerboards, fan-shaped
    gradients, and mixes of these.
Photo files are split into training and test files, so the test score measures images
the detector has never seen.

The detector looks at the image the same way the PCOS model does (resized to 128x128),
in greyscale. Outputs (overwritten on success):
    model/ultrasound_check.h5              sigmoid output = probability of "ultrasound"
    training/ultrasound_check_results.txt  test-set results
"""
import argparse
import glob
import gzip
import os
import random
import string
import sys
import time

import cv2
import numpy as np
import tensorflow as tf
from keras import layers, models
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import IMG_SIZE, MODEL_PATH, ROOT_DIR, SEED, TRAIN_DIR, load_data  # noqa: E402

CHECK_MODEL_PATH = os.path.join(os.path.dirname(MODEL_PATH), "ultrasound_check.h5")
RESULTS_PATH = os.path.join(TRAIN_DIR, "ultrasound_check_results.txt")
SITE = os.path.dirname(os.path.dirname(np.__file__))  # .../site-packages
PHOTO_SOURCES = [
    os.path.join(ROOT_DIR, "frontend", "public", "assets"),
    r"C:\Windows\Web",
    r"C:\Windows\SystemApps",
    os.path.join(SITE, "matplotlib", "mpl-data", "sample_data"),
    os.path.join(SITE, "sklearn", "datasets", "images"),
]
H, W = IMG_SIZE

rng = np.random.default_rng(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)


# ----------------------------------------------------------------------------- photos
def load_photo_files():
    """Return a list of greyscale/colour images (BGR uint8) from the photo folders."""
    images = []
    for src in PHOTO_SOURCES:
        if not os.path.isdir(src):
            continue
        for path in sorted(glob.glob(os.path.join(src, "**", "*"), recursive=True)):
            low = path.lower()
            img = None
            try:
                if low.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")) and os.path.getsize(path) > 15000:
                    img = cv2.imread(path, cv2.IMREAD_COLOR)
                elif low.endswith("s1045.ima.gz"):  # MRI slice: a medical image that is not ultrasound
                    with gzip.open(path) as f:
                        a = np.frombuffer(f.read(), np.uint16).reshape(256, 256).astype(np.float32)
                    img = cv2.cvtColor(cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                                       cv2.COLOR_GRAY2BGR)
                elif low.endswith(".npz") and ("dem" in low or "topobathy" in low):  # elevation maps
                    with np.load(path) as z:
                        a = z[z.files[0]].astype(np.float32)
                    img = cv2.cvtColor(cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                                       cv2.COLOR_GRAY2BGR)
            except Exception:
                img = None
            if img is not None and min(img.shape[:2]) >= 64:
                images.append(img)
    return images


def photo_crop(img):
    h, w = img.shape[:2]
    s = rng.uniform(0.35, 1.0)
    ch, cw = int(h * s * rng.uniform(0.8, 1.0)), int(w * s * rng.uniform(0.8, 1.0))
    y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    crop = cv2.resize(img[y:y + ch, x:x + cw], (W, H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if rng.random() < 0.15:
        gray = 255 - gray
    return finish(gray)


# --------------------------------------------------------------------------- synthetic
def grid():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return yy / (H - 1), xx / (W - 1)


def norm01(a):
    a = a - a.min()
    return a / (a.max() + 1e-6)


def linear_gradient():
    yy, xx = grid()
    t = rng.uniform(0, 2 * np.pi)
    g = norm01(np.cos(t) * xx + np.sin(t) * yy)
    if rng.random() < 0.4:  # several colour stops
        stops = np.sort(rng.uniform(0, 1, rng.integers(3, 6)))
        g = np.interp(g, np.linspace(0, 1, len(stops)), stops)
    return g


def radial_gradient():
    yy, xx = grid()
    cy, cx = rng.uniform(-0.2, 1.2, 2)
    g = norm01(np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2))
    return 1 - g if rng.random() < 0.5 else g


def angular_gradient():
    yy, xx = grid()
    cy, cx = rng.uniform(0.2, 0.8, 2)
    return norm01(np.arctan2(yy - cy, xx - cx))


def noise_field():
    kind = rng.integers(0, 4)
    if kind == 0:
        return np.clip(rng.normal(0.5, rng.uniform(0.05, 0.3), (H, W)), 0, 1)
    if kind == 1:
        return rng.uniform(0, 1, (H, W))
    if kind == 2:  # multi-scale "clouds"
        out = np.zeros((H, W), np.float32)
        for scale in (4, 8, 16, 32):
            out += cv2.resize(rng.uniform(0, 1, (scale, scale)).astype(np.float32), (W, H),
                              interpolation=cv2.INTER_CUBIC) / scale ** 0.5
        return norm01(out)
    sp = rng.uniform(0, 1, (H, W))  # salt and pepper over a gradient
    g = linear_gradient()
    g[sp < 0.05] = 0
    g[sp > 0.95] = 1
    return g


def shapes():
    img = np.full((H, W), rng.uniform(0, 1), np.float32)
    for _ in range(rng.integers(1, 8)):
        c = float(rng.uniform(0, 1))
        p = tuple(int(v) for v in rng.integers(0, W, 2))
        kind = rng.integers(0, 4)
        if kind == 0:
            cv2.circle(img, p, int(rng.integers(5, 50)), c, -1 if rng.random() < 0.6 else 2)
        elif kind == 1:
            cv2.rectangle(img, p, tuple(int(v) for v in rng.integers(0, W, 2)), c, -1 if rng.random() < 0.6 else 2)
        elif kind == 2:
            cv2.line(img, p, tuple(int(v) for v in rng.integers(0, W, 2)), c, int(rng.integers(1, 6)))
        else:
            cv2.ellipse(img, p, tuple(int(v) for v in rng.integers(5, 50, 2)), float(rng.uniform(0, 180)),
                        0, 360, c, -1)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.5, 4)))
    return img


def text_image():
    bg, fg = (0.95, 0.05) if rng.random() < 0.7 else (0.05, 0.95)
    img = np.full((H, W), bg, np.float32)
    for row in range(int(rng.integers(3, 12))):
        txt = "".join(random.choices(string.ascii_letters + string.digits + "   ", k=int(rng.integers(5, 20))))
        y = int(10 + row * rng.uniform(9, 14))
        cv2.putText(img, txt, (int(rng.integers(0, 20)), y), int(rng.choice([0, 1, 2, 3, 4])),
                    float(rng.uniform(0.25, 0.5)), fg, 1, cv2.LINE_AA)
    return img


def pattern():
    yy, xx = grid()
    kind = rng.integers(0, 3)
    f = rng.uniform(2, 20)
    if kind == 0:
        return (np.sin(2 * np.pi * f * (xx * np.cos(f) + yy * np.sin(f))) + 1) / 2
    if kind == 1:
        n = int(rng.integers(2, 16))
        return ((np.floor(xx * n) + np.floor(yy * n)) % 2).astype(np.float32)
    return (np.sin(2 * np.pi * f * xx) * np.sin(2 * np.pi * f * yy) + 1) / 2


def fan_gradient():
    """A fan/sector shape like an ultrasound field of view, filled with something that is
    not a scan (smooth gradient, flat grey or plain noise) on a black background."""
    yy, xx = grid()
    cx, cy = rng.uniform(0.4, 0.6), rng.uniform(-0.3, 0.05)
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ang = np.abs(np.arctan2(xx - cx, yy - cy))
    mask = (r < rng.uniform(0.8, 1.2)) & (r > rng.uniform(0, 0.15)) & (ang < rng.uniform(0.4, 0.9))
    fill = [linear_gradient, radial_gradient, lambda: np.full((H, W), rng.uniform(0.2, 0.9))][rng.integers(0, 3)]()
    return np.where(mask, fill, 0.0).astype(np.float32)


def solid():
    return np.full((H, W), rng.uniform(0, 1), np.float32)


SYNTHETIC = [linear_gradient, linear_gradient, radial_gradient, angular_gradient, noise_field,
             noise_field, shapes, text_image, pattern, fan_gradient, solid]


def synthetic():
    img = SYNTHETIC[rng.integers(0, len(SYNTHETIC))]()
    if rng.random() < 0.25:  # blend two kinds
        other = SYNTHETIC[rng.integers(0, len(SYNTHETIC))]()
        a = rng.uniform(0.2, 0.8)
        img = a * img + (1 - a) * other
    lo, hi = sorted(rng.uniform(0, 1, 2))
    if hi - lo < 0.1:
        lo, hi = max(0, lo - 0.2), min(1, hi + 0.2)
    img = lo + norm01(img) * (hi - lo) if img.max() > img.min() else img
    return finish((np.clip(img, 0, 1) * 255).astype(np.uint8))


def finish(gray):
    """Random gamma, blur, noise (incl. speckle-like) and JPEG artefacts."""
    g = gray.astype(np.float32) / 255
    if rng.random() < 0.3:
        g = g ** rng.uniform(0.5, 2.0)
    if rng.random() < 0.2:
        g = cv2.GaussianBlur(g, (0, 0), float(rng.uniform(0.5, 2)))
    if rng.random() < 0.35:
        g = g + rng.normal(0, rng.uniform(0.01, 0.08), g.shape)
    if rng.random() < 0.15:
        g = g * rng.gamma(4.0, 0.25, g.shape)  # multiplicative speckle
    if rng.random() < 0.2:  # quantised / banded
        n = int(rng.integers(4, 16))
        g = np.round(g * n) / n
    out = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.3:
        _, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return out


# ------------------------------------------------------------------------------- model
def build_model():
    model = models.Sequential([
        layers.Input(shape=(H, W, 1)),
        layers.Rescaling(1 / 255.0),
        layers.Conv2D(32, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        # Flatten keeps WHERE things are (e.g. the fan-shaped scan area on a black
        # background), which separates speckle-heavy scans from plain noise textures.
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


AUGMENT = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomZoom((-0.25, 0.1), fill_mode="constant"),
    layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),
    layers.RandomContrast(0.3),
    layers.RandomBrightness(0.15, value_range=(0, 255)),
])


def rotate(img):
    """Rotate like the dataset's rotated copies: empty corners filled with smeared edge
    pixels, black or white."""
    m = cv2.getRotationMatrix2D((W / 2, H / 2), float(rng.uniform(-45, 45)), float(rng.uniform(0.9, 1.1)))
    kind = rng.integers(0, 3)
    if kind == 0:
        return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=0 if kind == 1 else 255)


def with_rotated_copies(images):
    return np.concatenate([images, np.stack([rotate(im) for im in images])])


def make_dataset(x, y, training, batch=64):
    ds = tf.data.Dataset.from_tensor_slices((x[..., None], y.astype(np.float32)))
    if training:
        ds = ds.shuffle(len(x), seed=SEED, reshuffle_each_iteration=True).batch(batch)
        ds = ds.map(lambda a, b: (tf.clip_by_value(AUGMENT(tf.cast(a, tf.float32), training=True), 0, 255), b),
                    num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(batch)
    return ds.prefetch(tf.data.AUTOTUNE)


def to_gray(rgb_images):
    return np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgb_images])


def main():
    parser = argparse.ArgumentParser(description="Train the PCOSense ultrasound detector")
    parser.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "PCOS (Tarin Dataset)"))
    parser.add_argument("--negatives", type=int, default=12000, help="number of generated negatives")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    if args.epochs < 1 or args.negatives < 100:
        parser.error("--epochs must be at least 1 and --negatives at least 100")
    started = time.time()

    print("Loading ultrasound scans ...")
    x_rgb, _, _, stats = load_data(args.data_dir)
    pos = to_gray(x_rgb)
    print("Scans:", stats)

    photos = load_photo_files()
    if len(photos) < 10:
        raise SystemExit("Too few photos found for negative examples; check PHOTO_SOURCES.")
    order = rng.permutation(len(photos))
    n_test = max(3, len(photos) // 5)
    photo_test = [photos[i] for i in order[:n_test]]
    photo_train = [photos[i] for i in order[n_test:]]
    print(f"Photos: {len(photo_train)} for training, {len(photo_test)} held out for testing")

    def negatives(n, photo_pool):
        out, kinds = [], []
        for _ in range(n):
            if rng.random() < 0.45:
                out.append(photo_crop(photo_pool[rng.integers(0, len(photo_pool))]))
                kinds.append("photo")
            else:
                out.append(synthetic())
                kinds.append("synthetic")
        return np.stack(out), np.array(kinds)

    neg_train, _ = negatives(args.negatives, photo_train)
    neg_val, _ = negatives(max(200, args.negatives // 10), photo_train)
    neg_test, neg_test_kind = negatives(max(400, args.negatives // 6), photo_test)

    pos_train, pos_tmp = train_test_split(pos, test_size=0.2, random_state=SEED)
    pos_val, pos_test = train_test_split(pos_tmp, test_size=0.5, random_state=SEED)
    # Add one rotated copy of every scan, and rotate some non-scans too so that rotation
    # itself is not a sign of "ultrasound".
    pos_train, pos_val, pos_test = (with_rotated_copies(p) for p in (pos_train, pos_val, pos_test))
    for negs in (neg_train, neg_val, neg_test):
        for i in np.flatnonzero(rng.random(len(negs)) < 0.2):
            negs[i] = rotate(negs[i])

    x_train = np.concatenate([pos_train, neg_train])
    y_train = np.concatenate([np.ones(len(pos_train)), np.zeros(len(neg_train))])
    x_val = np.concatenate([pos_val, neg_val])
    y_val = np.concatenate([np.ones(len(pos_val)), np.zeros(len(neg_val))])
    w_pos = len(y_train) / (2 * len(pos_train))
    w_neg = len(y_train) / (2 * len(neg_train))

    model = build_model()
    model.fit(make_dataset(x_train, y_train, True), validation_data=make_dataset(x_val, y_val, False),
              epochs=args.epochs, class_weight={0: w_neg, 1: w_pos}, verbose=2,
              callbacks=[ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
                         EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1)])

    def probs(x):
        return model.predict(make_dataset(x, np.zeros(len(x)), False), verbose=0).ravel()

    p_pos, p_neg = probs(pos_test), probs(neg_test)
    lines = [f"Ultrasound detector trained {time.strftime('%Y-%m-%d %H:%M')} "
             f"({(time.time() - started) / 60:.1f} min)",
             f"Training: {len(pos_train)} scans, {len(neg_train)} non-scans; photos used: {len(photo_train)}",
             f"Test: {len(pos_test)} unseen scans (half of them rotated copies), {len(neg_test)} non-scans "
             f"(photo crops come from {len(photo_test)} held-out photos)", ""]
    for thr in (0.5, 0.7, 0.9):
        lines.append(f"threshold {thr}: scans accepted {np.mean(p_pos >= thr):.4f}, "
                     f"non-scans rejected {np.mean(p_neg < thr):.4f} "
                     f"(photos {np.mean(p_neg[neg_test_kind == 'photo'] < thr):.4f}, "
                     f"synthetic {np.mean(p_neg[neg_test_kind == 'synthetic'] < thr):.4f})")
    all_pass = np.mean(probs(pos) >= 0.5)
    lines.append(f"\nAll {len(pos)} unique dataset scans accepted at threshold 0.5: {all_pass:.4f}")
    text = "\n".join(lines)
    print("\n" + text)

    tmp = CHECK_MODEL_PATH + ".tmp.h5"
    model.save(tmp)
    os.replace(tmp, CHECK_MODEL_PATH)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nDetector saved to {CHECK_MODEL_PATH}\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
