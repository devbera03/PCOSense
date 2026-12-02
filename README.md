# PCOSense – PCOS Detection

A web app that detects PCOS indicators in ultrasound images using a CNN (TensorFlow/Keras).

**Author:** Dev Bera

The frontend (website) and backend (Flask API + model) live in **one project** and run with **one command**.

## Screenshots

| Home page | Upload an ultrasound scan |
|---|---|
| ![Home page](docs/screenshots/home.jpg) | ![Upload page](docs/screenshots/upload.jpg) |
| **Image preview** | **Detection result** |
| ![Image preview before analysis](docs/screenshots/preview.jpg) | ![Detection result with confidence score](docs/screenshots/result.jpg) |

## Project structure

```
PCOSense/
├── app.py                  # Flask server: serves the website AND the /predict API
├── requirements.txt        # Runtime dependencies
├── LICENSE                 # MIT License
├── run.bat                 # One-click local start (creates venv, installs, runs)
├── docs/screenshots/       # Screenshots used in this README
├── model/
│   ├── final_model.h5      # Trained PCOS model
│   └── ultrasound_check.h5 # Trained detector that rejects non-ultrasound images
├── frontend/
│   ├── index.html          # Home page
│   ├── detection.html      # Upload + detection page
│   ├── src/css/            # styles.css, detection.css
│   ├── src/js/             # main.js, detection.js
│   └── public/assets/      # images
└── training/
    ├── train.py            # PCOS model training script
    ├── train_ultrasound_check.py  # Ultrasound detector training script
    ├── requirements.txt    # Extra training-only dependencies
    ├── results.txt         # Test-set metrics from the last training run
    ├── ultrasound_check_results.txt  # Detector test results
    └── figures/            # Training evaluation plots
```

## Requirements

- **Python 3.10, 3.11 or 3.12** (TensorFlow 2.19 does not support Python 3.13+).
  On Windows: `winget install Python.Python.3.11`

## Run locally

```bash
git clone https://github.com/devbera03/PCOSense.git
cd PCOSense
```

Then double-click `run.bat` (or run it from a terminal). The first run creates the `venv` and
installs the dependencies, which takes a few minutes.

**Manual:**
```bash
py -3.11 -m venv venv          # macOS/Linux: python3.11 -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**.

## API

| Method | Path        | Description                                       |
|--------|-------------|---------------------------------------------------|
| GET    | `/`         | Home page                                         |
| GET    | `/detection`| Detection page                                    |
| GET    | `/health`   | Health check → `{"status": "ok"}`                  |
| POST   | `/predict`  | Form field `file` (JPG/PNG, ≤10 MB) → `{"result": "Infected" \| "Not Infected", "confidence": 97.31}` |

## Retrain the model

```bash
pip install -r training/requirements.txt
python training/train.py                          # uses "PCOS (Tarin Dataset)" in the project folder
python training/train.py --data-dir path/to/data  # or any folder with "Infected" and "Non - Infected" sub-folders
```
The script removes duplicate images, trains with a 70/15/15 train/validation/test split, and on success
overwrites `model/final_model.h5`, the charts in `training/figures/` and `training/results.txt`.
Restart the app afterwards to load the new model.

### Ultrasound detector
`POST /predict` rejects images that are not ultrasound scans (HTTP 400): colour photos,
screenshots, documents and charts are caught by quick colour/brightness rules, and a small
trained detector (`model/ultrasound_check.h5`) rejects the rest, such as grey gradients, noise
and greyscale photos. Retrain it after changing the dataset:
```bash
python training/train_ultrasound_check.py
```
It learns from the dataset's scans (positives) and from generated gradients, noise, patterns,
text and crops of photos found on the computer (negatives), then overwrites
`model/ultrasound_check.h5` and `training/ultrasound_check_results.txt`.
It only knows scans like those in the dataset; scans from very different machines may need
to be added to the dataset.

## Disclaimer

For educational purposes only. Not a substitute for professional medical diagnosis.

## Author

Dev Bera

## License

The source code and trained models are released under the [MIT License](LICENSE).
The images in `PCOS (Tarin Dataset)` are not covered by this license; they remain under the
terms of their original source.
