"""PCOSense - single Flask app that serves the frontend and the /predict API."""
import os

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "model", "final_model.h5"))
# Trained "is this an ultrasound scan?" detector (training/train_ultrasound_check.py)
CHECK_MODEL_PATH = os.environ.get("CHECK_MODEL_PATH", os.path.join(BASE_DIR, "model", "ultrasound_check.h5"))
ULTRASOUND_THRESHOLD = 0.5  # minimum detector probability for an image to count as a scan

IMG_SIZE = (128, 128)
CLASS_NAMES = ["Infected", "Not Infected"]  # same (sorted) order used in training/train.py
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

# static_url_path="" makes frontend/src/... and frontend/public/... reachable at /src/... and /public/...
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB, matches the frontend limit
CORS(app)  # still allows the frontend to be hosted separately (e.g. Vercel)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
if not os.path.exists(CHECK_MODEL_PATH):
    raise SystemExit(f"Ultrasound detector not found at {CHECK_MODEL_PATH}. "
                     "Create it with: python training/train_ultrasound_check.py")
check_model = tf.keras.models.load_model(CHECK_MODEL_PATH, compile=False)


NOT_ULTRASOUND_MSG = (
    "This doesn't look like an ultrasound scan. Please upload a greyscale "
    "pelvic ultrasound image."
)


def ultrasound_probability(img_bgr):
    """Probability (0-1) from the trained detector that the image is an ultrasound scan.

    The detector sees the image the way the PCOS model does (resized to 128x128), in grey.
    """
    rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), IMG_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("float32")
    return float(check_model.predict(gray[None, ..., None], verbose=0)[0, 0])


def looks_like_ultrasound(img_bgr):
    """True only if the image passes the quick colour/brightness rules below AND the trained
    ultrasound detector (which rejects grey gradients, noise, grey photos, charts, ...).

    Rules: ultrasound scans are essentially greyscale (or one uniform tint when photographed off
    a monitor), mostly dark, and textured. This rejects colour photos, screenshots,
    charts, documents, logos and blank images. Small coloured overlays (labels,
    measurement markers) and white page borders around a pasted scan are tolerated.
    Calibrated so that all 11,784 images in "PCOS (Tarin Dataset)" pass.
    """
    original = img_bgr
    # Trim plain white page/canvas borders around a pasted scan (for the rules only)
    gray_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray_full < 230)
    if len(ys) == 0:
        return False  # entirely white
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if (y1 - y0) * (x1 - x0) >= 0.25 * gray_full.size:
        img_bgr = img_bgr[y0:y1, x0:x1]

    small = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    colorful = float(np.mean((hsv[..., 1] > 60) & (hsv[..., 2] > 50)))  # strongly coloured pixels
    color_variety = float(np.hypot(lab[..., 1].std(), lab[..., 2].std()))  # how many different colours
    near_white = float(np.mean(gray > 230))                                 # paper/screen background
    mean, std = float(gray.mean()), float(gray.std())

    # Coloured images pass only as a dark, single-tint photo of a scanner screen
    # (tinted scans: variety 6-10, brightness 85-91; photos/icons: variety 6-44, brightness 128+)
    if colorful > 0.05 and not (color_variety <= 11 and mean <= 115):
        return False
    if not (
        near_white <= 0.40        # charts/documents/logos measured 0.60-0.96
        and 15 <= mean <= 170     # not almost black, not mostly bright
        and std >= 10             # not a flat/blank image
    ):
        return False
    return ultrasound_probability(original) >= ULTRASOUND_THRESHOLD


def preprocess_image(file_storage):
    """Returns (model_input, error_message); exactly one of them is None."""
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None, "Could not read the image file"
    if not looks_like_ultrasound(img):
        return None, NOT_ULTRASOUND_MSG
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0), None


# ---------- Frontend pages ----------
@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/detection")
def detection():
    return send_from_directory(FRONTEND_DIR, "detection.html")


# ---------- API ----------
@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file type. Use JPG or PNG."}), 400

    img, error = preprocess_image(file)
    if error:
        return jsonify({"error": error}), 400

    preds = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(preds))
    return jsonify({
        "result": CLASS_NAMES[idx],
        "confidence": round(float(preds[idx]) * 100, 2),
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File size exceeds 10MB limit"}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
