# 🛡️ AegisMed AI — Universal Multimodal Clinical Intelligence & Medical Coding Platform

**AegisMed AI** is an end-to-end healthcare AI platform that processes **Chest X-Rays, MRIs, CT Scans, and Pathology Lab Reports (Image/PDF)** to provide explainable visual diagnostics, HIPAA-compliant privacy protection, autonomous ICD-10 medical coding, and live hospital SQL analytics.

## 🏗️ System Architecture
`Patient Scan / Lab Report (JPG/PNG/PDF)` ➔ `Auto-OCR (RapidOCR + PyMuPDF)` ➔ `HIPAA Privacy Shield (Microsoft Presidio)` ➔ `Multimodal Vision AI (PyTorch DenseNet121 + Grad-CAM & Gemini)` ➔ `ICD-10 RAG Coding Agent` ➔ `Hospital PDF Audit Report & SQLite Analytics`

## ✨ Key Features
* **Universal Multimodal Intake:** Supports Chest X-Rays, MRIs, CT scans, and blood/pathology reports via automatic OCR text extraction.
* **Zero-Leak HIPAA Privacy Guardrail:** Automatically masks patient names, phone numbers, dates, and sensitive PHI using **Microsoft Presidio** before LLM processing.
* **Explainable Computer Vision (Grad-CAM):** Uses **PyTorch (`torchxrayvision` DenseNet121)** and **Grad-CAM** to generate visual attention heatmaps alongside top-5 condition probability charts.
* **Autonomous ICD-10 Coding & Claim Risk Audit:** Matches imaging and clinical notes against ICD-10 guidelines to assign billing codes, estimate insurance claim denial risk, and export official hospital PDF reports.
* **Interactive Clinical Co-Pilot & SQL Analytics:** Includes a context-aware clinical chat assistant and a live **SQLite** operations dashboard with an interactive SQL query console.

## 🚀 Local Setup
```bash
git clone https://github.com
cd Aegismed-AI-
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard.py
