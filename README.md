# AI Skin Disease Identification System

An end-to-end AI web app that predicts possible skin disease classes from an uploaded image.

## Features
- CNN-based image classification using TensorFlow/Keras
- Role-based authentication (Patient, Doctor, Admin)
- Flask REST APIs for prediction, auth, and consultation workflow
- Frontend UI with login/register and role-specific panels
- Prediction output with confidence percentage
- Disease descriptions + root causes
- Suggested treatment guidance + doctor recommendation
- MongoDB persistence for users, predictions, and consultation requests

## Project Structure
```text
skin-disease-ai/
|
|-- dataset/
|-- model/
|   |-- prepare_dataset.py
|   |-- train_model.py
|   |-- skin_disease_model.h5          # generated after training
|   `-- class_names.json               # generated after training
|
|-- app/
|   |-- app.py
|   |-- templates/
|   |   `-- index.html
|   `-- static/
|       `-- style.css
|
|-- requirements.txt
`-- README.md
```

## Dataset Format
Place images in class folders under `dataset/`:

```text
dataset/
|-- Acne/
|-- Eczema/
|-- Psoriasis/
|-- Melanoma/
`-- Normal/
```

Each folder should contain many image files (`.jpg`, `.jpeg`, `.png`).

## Auto Dataset Preparation
If your source dataset is not already in the target 5-folder structure, use:

### A) From generic labeled folders
```powershell
cd model
python prepare_dataset.py from-folders --source_dir "C:\path\to\raw_dataset" --target_dir ../dataset
```

This scans subfolders/files and keyword-maps to:
- Acne
- Eczema
- Psoriasis
- Melanoma
- Normal

Example for your downloaded `archive.zip` (after extraction to `dataset_raw/`):
```powershell
cd model
python prepare_dataset.py from-folders --source_dir ../dataset_raw --target_dir ../dataset_prepared
python train_model.py --dataset_dir ../dataset_prepared --epochs 20
```

### B) From HAM10000 metadata + images
```powershell
cd model
python prepare_dataset.py from-ham10000 --metadata_csv "C:\path\HAM10000_metadata.csv" --images_dir "C:\path\HAM10000_images" --target_dir ../dataset
```

Note: HAM10000 directly maps best to `Melanoma` and `Normal` for this project label set.  
You still need additional Acne/Eczema/Psoriasis images for full 5-class training.

## Setup and Run
Python requirement: use Python `3.10`, `3.11`, or `3.12` (TensorFlow does not support Python `3.14` for this project).

1. Open terminal in `skin-disease-ai/`.
2. (If needed) install Python 3.11 on Windows:
   ```powershell
   winget install -e --id Python.Python.3.11
   ```
3. Create and activate virtual environment with Python 3.11:
   - Windows:
     ```powershell
     py -3.11 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
5. Train the model:
   ```powershell
   cd model
   python train_model.py --dataset_dir ../dataset --epochs 20
   cd ..
   ```
6. Start Flask app:
   ```powershell
   cd app
   python app.py
   ```
7. Open browser: `http://127.0.0.1:5000`

If you want temporary training with a reduced class set (example: HAM10000-only):
```powershell
cd model
python train_model.py --dataset_dir ../dataset --class_names Melanoma,Normal --epochs 10
```

## MongoDB Setup (Required for Auth/History/Consultation)
Create a `.env` file in project root (`skin-disease-ai/.env`) before running `app.py`:

```powershell
SECRET_KEY=change-this-secret-key
MONGO_URI=mongodb://127.0.0.1:27017
MONGO_DB_NAME=skin_disease_ai
MONGO_PRED_COLLECTION=predictions
MONGO_USER_COLLECTION=users
MONGO_CONSULT_COLLECTION=consultations
```

For MongoDB Atlas:

```text
MONGO_URI=mongodb+srv://<username>:<url-encoded-password>@<cluster-url>/?retryWrites=true&w=majority
MONGO_TLS=true
# Optional explicit CA bundle path (recommended on some Windows setups):
# MONGO_TLS_CA_FILE=C:\path\to\cacert.pem
```

After updating `.env`, restart Flask.

If Atlas connection shows TLS handshake errors, check:
- Atlas Network Access allow list includes your current IP.
- Password in `MONGO_URI` is URL-encoded.
- `certifi` is installed and `MONGO_TLS_CA_FILE` is configured if needed.

## Role Workflow
- Patient:
  - Register/Login
  - Upload image and get disease analysis
  - View root causes and suggested treatment
  - Request doctor consultation and view own responses
- Doctor:
  - Login
  - View pending consultation queue
  - Submit consultation responses
- Admin:
  - Login
  - View consultation queue
  - View registered users list

## Brief Code Explanation
- `model/train_model.py`
  - Validates required class folders.
  - Applies preprocessing: resizing, normalization, augmentation.
  - Builds and trains a CNN classifier.
  - Saves trained model to `.h5` and class metadata JSON.
- `app/app.py`
  - Loads trained model and class labels.
  - Handles auth endpoints (`/api/register`, `/api/login`, `/api/logout`, `/api/me`) with role-based access.
  - `/predict` accepts image upload, preprocesses image, returns analysis, root causes, and treatment suggestions.
  - Stores users, predictions, and consultation requests/responses in MongoDB.
  - Includes role-specific APIs for patient consultation requests, doctor responses, and admin users.
- `app/templates/index.html`
  - Role-based UI for auth, prediction, consultation, and admin panel.
  - Displays disease analysis, confidence, root causes, treatment suggestions, and history.
- `app/static/style.css`
  - Responsive styling for multi-panel role-based UI.
<img width="1600" height="765" alt="image" src="https://github.com/user-attachments/assets/07b5644d-f0d6-42fa-8775-2d7c4850dc97" />

## Important Note
This tool is for educational support only, not a medical diagnosis system. Always consult a licensed dermatologist for medical decisions.
