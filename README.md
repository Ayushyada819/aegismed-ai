# 🛡️ AegisMed AI — Universal Multimodal Clinical Intelligence & Medical Coding Platform

**AegisMed AI** is an end-to-end healthcare AI platform that processes **Chest X-Rays, MRIs, CT Scans, and Blood/Pathology Lab Reports (Image & PDF)** to deliver explainable visual diagnostics, HIPAA-compliant privacy protection, autonomous ICD-10 medical coding, and live hospital SQL analytics.

---

## 🎯 Problem Statement
Hospitals and healthcare revenue-cycle teams face two major bottlenecks:
1. **Manual Medical Coding Errors:** Incorrect ICD-10 billing codes and missing clinical documentation cause millions of insurance claim rejections every year.
2. **Patient Data Privacy Risks:** Sending raw doctor notes containing names, phone numbers, and IDs directly to external LLMs violates healthcare privacy standards (HIPAA).

**AegisMed AI** solves both by redacting sensitive patient data locally, analyzing multimodal scans with visual proof, and autonomously verifying ICD-10 codes before claim submission.

---

## 🏗️ System Architecture & Workflow

```text
Patient Scan / Lab Report (JPG, PNG, PDF)
       │
       ▼
1. Auto-OCR & Document Parser (RapidOCR + PyMuPDF)
       │
       ▼
2. HIPAA Privacy Guardrail (Microsoft Presidio PHI/PII Redaction)
       │
       ▼
3. Universal Multimodal Vision AI (PyTorch DenseNet121 + Grad-CAM & Gemini Vision)
       │
       ▼
4. Autonomous ICD-10 Coding & Claim Risk Agent (RAG + LLM)
       │
       ▼
5. Outputs: Grad-CAM Heatmap | Official PDF Audit Report | Clinical Co-Pilot Chat | SQLite Analytics
