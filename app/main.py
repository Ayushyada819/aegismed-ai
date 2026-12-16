from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from app.services.pii_guard import redact_patient_pii
from app.services.vision_service import analyze_xray_image
from app.services.coding_agent import generate_medical_coding
import uuid

app = FastAPI(
    title="AegisMed AI",
    description="Multimodal Clinical Decision & Autonomous Medical Coding System",
    version="1.0.0"
)

class PatientReport(BaseModel):
    case_id: str
    filename: str
    redacted_notes: str
    vision_findings: dict
    medical_coding: dict
    status: str

@app.get("/")
async def root():
    return {"message": "AegisMed AI Backend is Live!"}

@app.post("/api/v1/upload-case", response_model=PatientReport)
async def upload_case(
    xray_image: UploadFile = File(...),
    clinical_notes: str = Form(...)
):
    if not xray_image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid X-Ray image.")

    case_id = str(uuid.uuid4())[:8]
    image_bytes = await xray_image.read()

    # Pipeline: Privacy Shield -> Vision AI + Grad-CAM -> ICD-10 Coding Agent
    safe_notes = redact_patient_pii(clinical_notes)
    vision_result = analyze_xray_image(image_bytes, case_id)
    coding_result = generate_medical_coding(vision_result, safe_notes)

    return PatientReport(
        case_id=case_id,
        filename=xray_image.filename,
        redacted_notes=safe_notes,
        vision_findings=vision_result,
        medical_coding=coding_result,
        status="Completed Full Multimodal Pipeline"
    )
