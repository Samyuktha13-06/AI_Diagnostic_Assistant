# AI-Powered Alzheimer's Disease Detection & Diagnostic Assistant

An advanced, AI-driven medical diagnostic assistant for Alzheimer's Disease detection based on Brain MRI (Magnetic Resonance Imaging) scans. This system utilizes a deep learning classification pipeline combined with LLM-powered clinical report generation to assist clinicians and medical professionals.

---

## 📷 Screenshots

### 1. Home Page
![Home Screen](assets/home.png)

### 2. Sidebar Navigation & Session History
![Sidebar](assets/sidebar.png)

### 3. MRI Upload & Automated Validation
![Upload MRI Scan](assets/upload_mri.png)

### 4. Diagnostic Dashboard & Class Probabilities
![Diagnosis Dashboard](assets/diagnosis_dashboard.png)

### 5. AI Clinical Neurological Summary & Next Steps
![Clinical Summary Part 1](assets/clinical_summary1.png)

![Clinical Summary Part 2](assets/clinical_summary2.png)

### 6. PDF Clinical Report Generation & Download
![Report Download](assets/report_download.png)

---

## Key Features

- **Brain MRI Validation**: Integrated with the Gemini API to analyze and validate uploaded files. The app checks if the uploaded image is actually a human brain MRI scan before performing any diagnostics.
- **Deep Learning Classification**: Powered by a custom-trained **ConvNeXt-Tiny** PyTorch model that classifies brain MRI scans into four distinct diagnostic stages:
  - 🟢 **Non Demented**
  - 🟡 **Very Mild Demented**
  - 🟠 **Mild Demented**
  - 🔴 **Moderate Demented**
- **AI Clinical Summary**: Generates structured, professional clinical neurological summaries using the **Gemini** model. Summaries contain diagnosis overviews, literature-linked neuroimaging markers (e.g., hippocampal atrophy, cortical thinning), lifestyle/care advice, and recommended next steps.
- **PDF Report Compiler**: Compiles high-quality, professional PDF clinical reports including probability distribution charts, Patient/MRI details, and clinical summaries.
- **Session History Track**: A built-in history panel tracking recent MRI uploads and diagnostic results.

---

## Project Structure

```text
AI_medical_diagnostic_assistant/
├── .streamlit/
│   ├── config.toml              # Streamlit configuration (Port 8502)
│   └── secrets.toml             # Streamlit secrets (Gemini API Key)
├── assets/                      # UI screenshots and visual assets
│   ├── clinical_summary1.png
│   ├── clinical_summary2.png
│   ├── diagnosis_dashboard.png
│   ├── home.png
│   ├── report_download.png
│   ├── sidebar.png
│   └── upload_mri.png
├── history/                     # Contains diagnostic prediction history
│   └── prediction_history.json
├── models/                      # Saved PyTorch model weights
│   └── best_convnext_tiny.pth
├── pages/
│   └── 1_Diagnosis_report.py    # Main diagnosis page
├── reports/                     # Output directory for generated PDF reports
├── uploads/                     # Temporary directory for uploaded MRI images
├── utils/
│   ├── gemini_helper.py         # Gemini API integration (validation & summary)
│   ├── history.py               # History JSON read/write helper
│   ├── image_utils.py           # Image loading and conversion
│   ├── model_loader.py          # ConvNeXt model initialization & weights loader
│   └── report_generator.py      # ReportLab PDF generator & matplotlib plotter
├── app1.py                      # Main entrypoint application (Upload UI)
├── predict.py                   # PyTorch inference script
├── preprocessing.py             # Transforms (Normalize, Resize, Data Augmentation)
└── requirements.txt             # Project package requirements
```

---

## Setup & Installation

### 1. Prerequisites
- **Python 3.10+** installed on your system.
- An active **Google Gemini API Key**.

### 2. Clone and Initialize Environment
Navigate to the project root directory and create a virtual environment:

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\Activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
Install all required packages:
```powershell
pip install -r requirements.txt
```

### 4. Configure Gemini API Key
Create or edit `.streamlit/secrets.toml` and add your Google Gemini API key:
```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY_HERE"
```
*Alternatively, you can set it as an environment variable (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).*


### 5. Upload trained ConvNeXt-Tiny model to the models folder

Filename:
best_convnext_tiny.pth

---

## 💻 Running the Application

Start the Streamlit application using:
```powershell
streamlit run app1.py
```
The app will initialize and host on **`http://localhost:8502`** 

---

## Model Architecture & Deep Learning Details

The diagnostic classifier uses the **ConvNeXt-Tiny** architecture, adapted for 4-class medical image classification.

- **Input Dimension**: `224x224` pixels.
- **Channels**: 3 (RGB).
- **Preprocessing (test_transform)**:
  1. Resize to `(224, 224)`
  2. Convert to RGB
  3. Normalize to tensor space with Mean `[0.5, 0.5, 0.5]` and Std `[0.5, 0.5, 0.5]`.
- **Classification Output**: Softmax probability scores across the 4 stages of cognitive impairment.

---

## Disclaimer

This application is built as an **AI-powered diagnostic assistant** for educational purposes. The classifications and clinical summaries generated by the AI models do **NOT** constitute medical advice or official diagnoses. All findings should be reviewed and verified by a qualified medical professional or neurologist.