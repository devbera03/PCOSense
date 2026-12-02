<div align="center">

<img src="docs/logo.png" alt="PCOSense logo" height="110">

# PCOSense

**AI-powered PCOS detection from pelvic ultrasound scans**

A Flask web app that classifies ultrasound images with a convolutional neural network and
shows the result with a confidence score, after a second trained model has confirmed that
the upload really is an ultrasound scan.

[![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Frontend](https://img.shields.io/badge/Frontend-HTML%20|%20CSS%20|%20JS-F7DF1E?logo=javascript&logoColor=black)](frontend/)
<br>
[![Test accuracy](https://img.shields.io/badge/test%20accuracy-97.5%25-2ea44f)](#-model-performance)
[![ROC AUC](https://img.shields.io/badge/ROC%20AUC-0.997-2ea44f)](#-model-performance)
[![License: MIT](https://img.shields.io/github/license/devbera03/PCOSense?color=blue)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/devbera03/PCOSense)](https://github.com/devbera03/PCOSense/commits/main)

[Features](#-features) •
[Screenshots](#-screenshots) •
[How it works](#-how-it-works) •
[Performance](#-model-performance) •
[Getting started](#-getting-started) •
[API](#-api) •
[Training](#%EF%B8%8F-training)

</div>

---

## ✨ Features

- **PCOS classification**: a CNN labels a pelvic ultrasound scan as *Infected* (PCOS indicators
  present) or *Not Infected* and returns its confidence.
- **Ultrasound-only uploads**: colour photos, screenshots, documents, charts, grey gradients,
  noise and greyscale photos are rejected with a clear message, using colour/brightness rules
  plus a second, trained detector CNN.
- **Clean web interface**: drag-and-drop or browse upload, image preview, animated progress,
  and a results page with a confidence bar, interpretation and next steps.
- **Validation on both sides**: file type and the 10 MB size limit are checked in the browser
  and again by the server.
- **One project, one command**: Flask serves both the website and the REST API, and `run.bat`
  sets up and starts everything on Windows.
- **Reproducible training**: scripts that de-duplicate the dataset, train, evaluate and save
  charts and metrics.

## 📸 Screenshots

| Home page | Upload an ultrasound scan |
|:---:|:---:|
| ![Home page](docs/screenshots/home.jpg) | ![Upload page](docs/screenshots/upload.jpg) |
| **Image preview** | **Detection result** |
| ![Image preview before analysis](docs/screenshots/preview.jpg) | ![Detection result with confidence score](docs/screenshots/result.jpg) |

## 🧠 How it works

```mermaid
flowchart TD
    A([Upload image]) --> B{File type and size OK?<br>JPG, PNG, BMP, WEBP, up to 10 MB}
    B -- yes --> C{Passes colour and<br>brightness rules?}
    C -- yes --> D{Ultrasound detector CNN:<br>is it a scan?}
    D -- yes --> E[PCOS classifier CNN]
    E --> F([Result: Infected / Not Infected<br>with confidence score])
    B -- no --> X([Error message])
    C -- no --> X
    D -- no --> X
```

| Model | File | Input | Architecture |
|---|---|---|---|
| **PCOS classifier** | `model/final_model.h5` | 128 × 128 RGB | 3 × (Conv2D + MaxPooling) with 32/64/128 filters → Flatten → Dense 128 → Dropout 0.5 → Softmax (2 classes) |
| **Ultrasound detector** | `model/ultrasound_check.h5` | 128 × 128 greyscale | 4 × (Conv2D + BatchNorm + MaxPooling) with 32/64/128/128 filters → Flatten → Dropout 0.4 → Dense 64 → Sigmoid |

## 📊 Model performance

### PCOS classifier

Trained on the de-duplicated dataset (3,985 unique scans) with a stratified **70 / 15 / 15**
train / validation / test split, class weighting, data augmentation and early stopping.
Results on the **598 held-out test scans**:

| Metric | Score |
|---|---|
| Accuracy | **97.49 %** |
| ROC AUC | **0.9965** |
| PR AUC | **0.9991** |

| Class | Precision | Recall | F1-score | Test scans |
|---|---|---|---|---|
| Infected | 0.989 | 0.979 | 0.984 | 477 |
| Not Infected | 0.921 | 0.959 | 0.939 | 121 |

<p align="center">
  <img src="training/figures/Figure_1.png" alt="Training and validation accuracy and loss" width="62%">
  <img src="training/figures/Figure_2.png" alt="Confusion matrix on the test set" width="36%">
</p>

More charts (precision-recall and ROC curves) are in [`training/figures/`](training/figures), and
the full report is in [`training/results.txt`](training/results.txt).

### Ultrasound detector

Tested on scans it never saw (half of them rotated) and on non-ultrasound images, with photo
crops taken from photos held out of training:

| Test set | Result |
|---|---|
| 798 unseen ultrasound scans | **100 %** accepted |
| 2,000 non-ultrasound images | **99.9 %** rejected |
| All 11,784 dataset files | 11,782 accepted |

Details: [`training/ultrasound_check_results.txt`](training/ultrasound_check_results.txt).

## 🚀 Getting started

### Requirements

- **Python 3.10, 3.11 or 3.12.** TensorFlow 2.19 does not support Python 3.13 or newer.
  On Windows: `winget install Python.Python.3.11`
- About 2 GB of disk space for the dependencies.

### Windows (one click)

```bash
git clone https://github.com/devbera03/PCOSense.git
cd PCOSense
run.bat
```

The first run creates a virtual environment and installs the dependencies, which takes a few
minutes. Later runs start in seconds. Then open **http://127.0.0.1:5000**.

### Any OS (manual)

```bash
git clone https://github.com/devbera03/PCOSense.git
cd PCOSense
python3.11 -m venv venv           # Windows: py -3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Optional environment variables: `PORT` (default `5000`), `FLASK_DEBUG=1`, and `MODEL_PATH` /
`CHECK_MODEL_PATH` to load the models from other locations.

> [!NOTE]
> The server listens on all network interfaces, so other devices on the same network can
> open the app at `http://<your-computer's-IP>:5000`.

## 🔌 API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Home page |
| `GET` | `/detection` | Detection page |
| `GET` | `/health` | Health check → `{"status": "ok"}` |
| `POST` | `/predict` | Classify an image sent as the form field `file` |

**Example**

```bash
curl -X POST -F "file=@scan.jpg" http://127.0.0.1:5000/predict
```

```json
{ "result": "Not Infected", "confidence": 99.95 }
```

`result` is `"Infected"` or `"Not Infected"`; `confidence` is the model's probability for that
result, in percent.

**Errors**

| Status | When | `error` message |
|---|---|---|
| `400` | No file sent / empty file name | `No file uploaded` / `No selected file` |
| `400` | Extension is not jpg, jpeg, png, bmp or webp | `Unsupported file type. Use JPG or PNG.` |
| `400` | File is not a readable image | `Could not read the image file` |
| `400` | Image is not an ultrasound scan | `This doesn't look like an ultrasound scan. ...` |
| `413` | File larger than 10 MB | `File size exceeds 10MB limit` |

## 🏋️ Training

Install the extra training dependencies first:

```bash
pip install -r training/requirements.txt
```

### Dataset

`PCOS (Tarin Dataset)/` holds **11,784 images** in two folders: `Infected` (6,784) and
`Non - Infected` (5,000). About two-thirds are copies of the same scans, so the training scripts
keep one image per scan, leaving **3,985 unique scans** (3,175 infected, 810 not infected).

### PCOS classifier

```bash
python training/train.py                          # uses "PCOS (Tarin Dataset)"
python training/train.py --data-dir path/to/data  # any folder with an infected and a non-infected sub-folder
```

Options: `--epochs` (default 40, with early stopping) and `--batch-size` (default 32).
Takes about 5 minutes on a CPU. On success it overwrites `model/final_model.h5`, the charts in
`training/figures/` and `training/results.txt`.

### Ultrasound detector

```bash
python training/train_ultrasound_check.py
```

Learns from the dataset's scans (positives) and 12,000 generated non-scans (negatives): grey
gradients, noise and speckle textures, patterns, text, fan shapes and crops of photos found on
the computer. Takes about 1.5 hours on a CPU and overwrites `model/ultrasound_check.h5` and
`training/ultrasound_check_results.txt`.

Restart the app after retraining so it loads the new models.

## 📁 Project structure

```
PCOSense/
├── app.py                          # Flask server: website + /predict API
├── run.bat                         # One-click start on Windows
├── requirements.txt                # Runtime dependencies
├── LICENSE                         # MIT License
├── model/
│   ├── final_model.h5              # PCOS classifier
│   └── ultrasound_check.h5         # Ultrasound detector
├── frontend/
│   ├── index.html                  # Home page
│   ├── detection.html              # Upload and results page
│   ├── src/css/                    # styles.css, detection.css
│   ├── src/js/                     # main.js, detection.js
│   └── public/assets/              # Images
├── training/
│   ├── train.py                    # Trains the PCOS classifier
│   ├── train_ultrasound_check.py   # Trains the ultrasound detector
│   ├── requirements.txt            # Training-only dependencies
│   ├── results.txt                 # Classifier test results
│   ├── ultrasound_check_results.txt  # Detector test results
│   └── figures/                    # Accuracy/loss, confusion matrix, PR and ROC charts
├── docs/                           # README images
└── PCOS (Tarin Dataset)/           # Training images (Infected, Non - Infected)
```

## 🛠️ Tech stack

| Area | Tools |
|---|---|
| Deep learning | TensorFlow 2.19, Keras 3 |
| Image processing | OpenCV, NumPy |
| Backend | Flask, Flask-CORS |
| Frontend | HTML5, CSS3, vanilla JavaScript |
| Training and evaluation | scikit-learn, Matplotlib, Seaborn, Pillow |

## ⚠️ Limitations

- **Dataset source bias.** The two classes in this dataset appear to come from different
  sources: their image sizes never overlap, and image size alone predicts the class about as
  well as the model does. The high test score may therefore partly reflect *where* an image came
  from rather than PCOS itself. A trustworthy evaluation needs infected and non-infected scans
  from the same machines.
- **Unfamiliar scanners.** Both models only know scans like those in this dataset; scans from
  very different ultrasound machines may be misclassified or rejected.
- **Two classes only.** The model does not grade severity or detect other conditions.

## 🩺 Disclaimer

PCOSense is an educational project. It is **not a medical device** and must not be used to
diagnose, treat or rule out any condition. Always consult a qualified healthcare professional.

## 👤 Author

**Dev Bera** · GitHub [@devbera03](https://github.com/devbera03)

## 📄 License

The source code and trained models are released under the [MIT License](LICENSE).
The images in `PCOS (Tarin Dataset)` are not covered by this license; they remain under the
terms of their original source.
