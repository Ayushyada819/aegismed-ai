import fitz  # PyMuPDF
import numpy as np
from PIL import Image
import io
from rapidocr_onnxruntime import RapidOCR
from fpdf import FPDF

ocr_engine = RapidOCR()

def extract_text_from_report(file_bytes: bytes, filename: str) -> str:
    if filename.lower().endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text = "\n".join([page.get_text() for page in doc])
        return text.strip() or "No readable text found in PDF."
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        result, _ = ocr_engine(np.array(img))
        if not result:
            return "No readable text detected in image."
        return " ".join([line[1] for line in result])

def generate_pdf_audit_report(case_id: str, safe_notes: str, vision_res: dict, coding_res: dict) -> bytes:
    pdf = FPDF()
    pdf.add_page()

    # Header
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 28, 'F')
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, "AEGISMED AI - CLINICAL & INSURANCE AUDIT REPORT", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Case ID: {case_id.upper()}  |  HIPAA Privacy-Verified Output", ln=True, align="C")

    pdf.ln(12)
    pdf.set_text_color(0, 0, 0)

    # Section 1: Redacted Clinical Notes
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Privacy-Protected Clinical Notes (PHI Redacted)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    clean_notes = safe_notes.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, clean_notes)
    pdf.ln(4)

    # Section 2: Vision Findings + Heatmap Image
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Explainable Vision AI Findings", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Primary Finding: {vision_res['primary_finding']} (Confidence: {round(vision_res['confidence_score']*100, 1)}%)", ln=True)
    pdf.ln(2)
    if vision_res.get("heatmap_saved_at"):
        pdf.image(vision_res["heatmap_saved_at"], x=15, w=70)
        pdf.ln(4)

    # Section 3: ICD-10 Coding & Claim Audit
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Autonomous ICD-10 Medical Coding & Claim Risk", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Primary ICD-10 Code: {coding_res.get('primary_icd10_code', 'N/A')} - {coding_res.get('icd10_description', '')}", ln=True)
    pdf.cell(0, 6, f"Insurance Claim Denial Risk: {coding_res.get('claim_denial_risk', 'LOW')}", ln=True)
    justification = coding_res.get("clinical_justification", "").encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, f"Clinical Justification: {justification}")

    return bytes(pdf.output())
