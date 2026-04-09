# Human Faces Generation using DCGAN

A Django web application that uses a trained **DCGAN (Deep Convolutional GAN)** to generate synthetic human faces, and the **Hugging Face Inference API** (Stable Diffusion / FLUX) to generate images from text descriptions.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Features](#2-features)
3. [System Requirements](#3-system-requirements)
4. [Software to Install](#4-software-to-install)
5. [Project Setup (Step-by-Step)](#5-project-setup-step-by-step)
6. [Hugging Face Token Setup](#6-hugging-face-token-setup)
7. [Running the Application](#7-running-the-application)
8. [Application Pages](#8-application-pages)
9. [Project Structure](#9-project-structure)
10. [Tech Stack](#10-tech-stack)

---

## 1. Project Overview

This project demonstrates AI-powered face generation using two pipelines:

- **Image → Face (DCGAN)**: Upload a real face photo → the trained DCGAN generator produces 4 synthetic faces derived from it.
- **Text → Image (Hugging Face API)**: Type a text description → Stable Diffusion / FLUX generates a matching image on Hugging Face servers (no local GPU needed).

The system also includes:
- **Dataset Statistics**: Visual breakdown of the CelebDataset by age group
- **Model Info**: DCGAN training charts and performance comparison

---

## 2. Features

| Feature | Description |
|---------|-------------|
| Image → Face | Upload a face photo, get 4 AI-generated synthetic variants |
| Text → Image | Type a description, get an AI-generated image via Hugging Face API |
| Dataset Stats | Age distribution charts from CelebDataset (3,113 images) |
| Model Info | DCGAN training history and performance comparison charts |
| Admin Login | Protected access to all features |

---

## 3. System Requirements

| Component | Requirement |
|-----------|-------------|
| OS | Windows 10/11, Ubuntu 20.04+, or macOS 12+ |
| Python | **3.10.x** (recommended — tested on 3.10) |
| RAM | Minimum 8 GB (16 GB recommended) |
| Disk Space | ~5 GB (models + dataset + virtualenv) |
| Internet | Required for Text → Image (calls Hugging Face API) |
| GPU | Optional — DCGAN runs on CPU. GPU speeds up DDPM fallback. |

---

## 4. Software to Install

### 4.1 Python 3.10

Download from: https://www.python.org/downloads/release/python-3100/

- During installation, check **"Add Python to PATH"**
- Verify installation:
  ```bash
  python --version
  # Should show: Python 3.10.x
  ```

### 4.2 Git

Download from: https://git-scm.com/downloads

- Verify:
  ```bash
  git --version
  ```

### 4.3 pip (comes with Python)

Verify:
```bash
pip --version
```

### 4.4 Visual C++ Build Tools (Windows only)

Required for some Python packages (OpenCV, TensorFlow).

Download: https://visualstudio.microsoft.com/visual-cpp-build-tools/

Install **"Desktop development with C++"** workload.

---

## 5. Project Setup (Step-by-Step)

### Step 1 — Clone the Repository

```bash
git clone https://github.com/projectmatrixsolutions/DCGAN-PROJECT.git
cd DCGAN-PROJECT
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .env
```

Activate it:

- **Windows:**
  ```bash
  .env\Scripts\activate
  ```
- **Mac/Linux:**
  ```bash
  source .env/bin/activate
  ```

You should see `(.env)` at the start of your terminal prompt.

### Step 3 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** This may take 10–20 minutes depending on your internet speed.
> Total download size: ~2–3 GB

### Step 4 — Install PyTorch

**CPU only (no GPU):**
```bash
pip install torch torchvision
```

**GPU (CUDA 11.8):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**GPU (CUDA 12.1):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Step 5 — Install TensorFlow

```bash
pip install tensorflow==2.10.0
```

> TensorFlow 2.10.0 is the last version with native Windows GPU support.
> For CPU-only on Windows, this version works well.

### Step 6 — Download NLTK Data (one-time)

Run in Python:
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### Step 7 — Verify Model Files Exist

The following files must be present (they are included in the repository):

```
model/
├── dcgan/
│   ├── dcgan.model-399999.meta
│   ├── dcgan.model-399999.index
│   └── dcgan.model-399999.data-00000-of-00001
├── face_cache.npz
├── cnn_weights.hdf5
├── cnn_history.pckl
├── X.npy
└── Y.npy
```

If the `model/` folder is missing, contact the project maintainer.

### Step 8 — Configure the Hugging Face Token

Open `Image/settings.py` and replace the token:

```python
HF_TOKEN = os.environ.get('HF_TOKEN', 'your_hf_token_here')
```

See [Section 6](#6-hugging-face-token-setup) for how to get a free token.

### Step 9 — Apply Database Migrations

```bash
python manage.py migrate
```

---

## 6. Hugging Face Token Setup

The **Text → Image** feature calls the Hugging Face Inference API. A free token is required.

### Get a Free Token

1. Go to https://huggingface.co/join and create a free account
2. Go to https://huggingface.co/settings/tokens
3. Click **"New token"**
4. Give it any name (e.g. `dcgan-project`)
5. Select **"Read"** role
6. Enable **"Make calls to the serverless Inference API"**
7. Click **Generate** and copy the token (starts with `hf_...`)

### Add Token to the Project

Open `Image/settings.py`:

```python
HF_TOKEN = os.environ.get('HF_TOKEN', 'hf_your_token_here')
```

Replace `hf_your_token_here` with your actual token.

---

## 7. Running the Application

### Start the Server

```bash
# Make sure your virtual environment is activated
.env\Scripts\activate       # Windows
source .env/bin/activate    # Mac/Linux

python manage.py runserver
```

You will see:
```
[DCGAN] Generator loaded — inference ready
Starting development server at http://127.0.0.1:8000/
```

### Open in Browser

```
http://127.0.0.1:8000/
```

### Login Credentials

| Field | Value |
|-------|-------|
| Username | `admin` |
| Password | `admin` |

### Stop the Server

Press `Ctrl + C` in the terminal.

---

## 8. Application Pages

| URL | Page | Description |
|-----|------|-------------|
| `/` | Login | Admin login page |
| `/TrainModel` | Model Info | DCGAN training charts and performance metrics |
| `/DatasetStats` | Dataset Statistics | Age group distribution charts |
| `/HumanFaces` | Image → Face | Upload a face photo, generate 4 synthetic faces |
| `/HumanFacesAction` | (POST) | Processes the uploaded image |
| `/TexttoImage` | Text → Image | Enter a text prompt, generate an image via HF API |
| `/TexttoImageAction` | (POST) | Calls Hugging Face API and displays result |

### How to Use — Image → Face

1. Click **"Image → Face"** in the menu
2. Click **"Choose File"** and select a JPG or PNG photo with a face
3. Click **"Generate"**
4. Wait ~10–30 seconds (DCGAN runs on CPU)
5. You will see your uploaded image (Real) and 4 AI-generated synthetic variants (Fake)

### How to Use — Text → Image

1. Click **"Text → Image"** in the menu
2. The HF Token field will be auto-filled if configured in settings.py
3. Type a description in the **Text Prompt** field
   - Example: `a young woman with curly hair smiling outdoors`
   - Example: `an elderly man with white beard in a library`
4. Click **"Generate Image"**
5. Wait ~15–30 seconds (runs on Hugging Face servers)
6. The generated image will appear with a download button

---

## 9. Project Structure

```
DCGAN-PROJECT/
│
├── manage.py                    # Django entry point
├── requirements.txt             # Python dependencies
├── run.bat                      # Windows quick-start script
├── samples_input_text.txt       # Sample prompts for Text → Image
│
├── Image/                       # Django project settings
│   ├── settings.py              # ← Add HF_TOKEN here
│   ├── urls.py
│   └── wsgi.py
│
├── ImageApp/                    # Main application
│   ├── views.py                 # All ML logic + Django views
│   ├── urls.py                  # URL routing
│   ├── models.py
│   ├── static/
│   │   ├── style.css
│   │   ├── images/
│   │   └── generated/           # AI-generated images saved here
│   └── templates/
│       ├── index.html           # Login page
│       ├── AdminLogin.html
│       ├── AdminScreen.html
│       ├── DatasetStats.html
│       ├── HumanFaces.html      # Image → Face form
│       ├── FaceResult.html      # Image → Face result
│       ├── TexttoImage.html     # Text → Image form
│       └── TextResult.html      # Text → Image result
│
├── model/                       # Pre-trained model files
│   ├── dcgan/
│   │   └── dcgan.model-399999.* # Trained DCGAN weights (TF checkpoint)
│   ├── face_cache.npz           # 750 verified celebrity face crops
│   ├── cnn_weights.hdf5         # CNN text encoder weights
│   ├── cnn_history.pckl         # CNN training history (for charts)
│   ├── X.npy                    # Source face pool (300 faces)
│   └── Y.npy                    # Face label array
│
├── CelebDataset/                # Training dataset
│   ├── 00/  *.jpg               # Child faces (age 0–12)
│   ├── 01/  *.jpg               # Young Adult faces (age 13–30)
│   ├── 02/  *.jpg               # Middle Age faces (age 31–50)
│   ├── 03/  *.jpg               # Senior faces (age 51–70)
│   └── 04/  *.jpg               # Elder faces (age 71+)
│
├── Dataset/                     # Additional dataset files
├── tools/                       # Utility scripts
├── build_face_cache.py          # Rebuilds model/face_cache.npz
├── build_clip_index.py          # Builds CLIP semantic index
└── DCGAN.py                     # DCGAN model architecture (TensorFlow)
```

---

## 10. Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Web Framework | Django | 2.1.7 |
| GAN Model | TensorFlow / DCGAN | 2.10.0 |
| Text → Image API | Hugging Face Inference API (FLUX.1-schnell) | — |
| Diffusion (fallback) | Diffusers / DDPM | 0.37.x |
| Face Detection | OpenCV Haar Cascade | 4.8.x |
| Image Processing | OpenCV, Pillow | — |
| Deep Learning (PyTorch) | Diffusers backend | 2.0+ |
| NLP | NLTK, scikit-learn TF-IDF | — |
| Semantic Search | sentence-transformers (CLIP) | — |
| Charts | Matplotlib (Agg backend) | 3.7+ |
| API Client | huggingface_hub InferenceClient | 1.8.0 |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: tensorflow` | Run `pip install tensorflow==2.10.0` |
| `DCGAN model not loaded` | Check that `model/dcgan/dcgan.model-399999.*` files exist |
| `HF Authentication failed` | Check your token in `Image/settings.py` — must start with `hf_` |
| `HF API 404 error` | Token needs "Inference API" permission — regenerate at huggingface.co/settings/tokens |
| Blue tint in generated faces | Restart the server — fix is applied in latest code |
| Page loads but no images | Check `ImageApp/static/generated/` folder exists (created automatically) |
| `nltk stopwords not found` | Run `python -c "import nltk; nltk.download('stopwords')"` |
| Server port already in use | Run `python manage.py runserver 8080` and open `http://127.0.0.1:8080/` |

---

## Quick Start (Summary)

```bash
git clone https://github.com/projectmatrixsolutions/DCGAN-PROJECT.git
cd DCGAN-PROJECT
python -m venv .env
.env\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision
pip install tensorflow==2.10.0
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000/ — login with `admin` / `admin`
