import streamlit as st
from PIL import Image, ImageDraw
import pandas as pd
import fitz
import uuid
import time
import io
import os
from pathlib import Path
from google import genai
from dotenv import load_dotenv
from app.services.database import init_db, log_case_to_db, fetch_all_cases_df, run_custom_sql

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

os.makedirs("static", exist_ok=True)
init_db()
st.set_page_config(page_title="AegisMed AI | Universal Medical AI", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_ai_services():
    from app.services.pii_guard import redact_patient_pii
    from app.services.vision_service import analyze_any_medical_file
    from app.services.coding_agent import generate_medical_coding
    from app.services.report_utils import extract_text_from_report, generate_pdf_audit_report
    return redact_patient_pii, analyze_any_medical_file, generate_medical_coding, extract_text_from_report, generate_pdf_audit_report

def convert_upload_to_image_bytes(file_bytes: bytes, filename: str) -> bytes:
    if filename.lower().endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pix = doc[0].get_pixmap(dpi=150)
        return pix.tobytes("png")
    return file_bytes

def create_demo_xray():
    img = Image.new("L", (224, 224), color=30)
    draw = ImageDraw.Draw(img)
    draw.ellipse([40, 40, 105, 180], fill=130)
    draw.ellipse([120, 40, 185, 180], fill=175)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

st.markdown("""
<div style="background: linear-gradient(90deg, #0f172a 0%, #1e3a8a 100%); padding: 20px; border-radius: 12px; color: white; margin-bottom: 16px;">
    <h1 style="margin:0;">🛡️ AegisMed AI — Universal Clinical Intelligence</h1>
    <p style="margin:5px 0 0 0; font-size:15px; opacity:0.95;">Supports All X-Rays, MRI, CT Scans, Blood & Pathology Lab Reports (Image & PDF)</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("🎯 Quick Demo Presets")
    demo_choice = st.selectbox(
        "Select a sample patient case:",
        ["Custom Upload", "Demo Case 1: Chest Pain & Fever", "Demo Case 2: Breathing Difficulty"]
    )
    st.divider()
    st.header("⚙️ Supported Modalities")
    st.success("🩻 All X-Rays (Chest, Bone, Spine)")
    st.success("🧠 MRI & CT Scans")
    st.success("🩸 Blood & Pathology Reports (PDF/JPG)")
    st.success("🔒 Presidio HIPAA Privacy Shield")
    st.success("🗄️ SQLite Clinical Audit DB")

tab1, tab2 = st.tabs(["🩺 Universal Medical AI Diagnosis", "📊 Hospital SQL & MLOps Analytics"])

with tab1:
    default_notes = "Patient Rahul Sharma (Phone: 9876543210) visited on 16 Dec 2026 for diagnostic evaluation."
    if demo_choice == "Demo Case 2: Breathing Difficulty":
        default_notes = "Patient Ananya Verma (Phone: 9123456789) reports shortness of breath, cough, and fatigue for 4 days."

    col1, col2 = st.columns([1, 1.35], gap="large")

    with col1:
        st.subheader("📋 Step 1: Patient Intake")
        scan_category = st.selectbox(
            "Select Scan / Report Type (or keep Auto-Detect):",
            ["Auto-Detect", "Chest X-Ray", "MRI / CT Scan", "Orthopedic / Body X-Ray", "Blood / Pathology Lab Report"]
        )
        uploaded_file = st.file_uploader(
            "Upload Any Medical Scan or Lab Report (JPG, PNG, PDF)",
            type=["jpg", "jpeg", "png", "pdf"]
        )

        use_demo_img = False
        if uploaded_file is not None:
            _, _, _, extract_text_from_report, _ = load_ai_services()
            with st.spinner("📄 Auto-extracting text via OCR..."):
                extracted = extract_text_from_report(uploaded_file.getvalue(), uploaded_file.name)
                if len(extracted) > 15 and "No readable text" not in extracted:
                    default_notes = extracted
                    st.success("✅ Text auto-extracted from uploaded report!")
        elif demo_choice != "Custom Upload":
            st.caption("✅ Using built-in sample X-Ray for quick demo.")
            use_demo_img = True

        clinical_notes = st.text_area("Clinical Notes / Extracted Report Text", value=default_notes, height=140)
        analyze_btn = st.button("🚀 Analyze Any Scan or Report", type="primary", use_container_width=True)

    if analyze_btn:
        if uploaded_file is None and not use_demo_img:
            st.warning("⚠️ Please upload any X-Ray, MRI, CT Scan, or Lab Report (JPG/PNG/PDF).")
        else:
            start_time = time.time()
            raw_bytes = uploaded_file.getvalue() if uploaded_file else create_demo_xray()
            fname = uploaded_file.name if uploaded_file else "demo_xray.png"
            image_bytes = convert_upload_to_image_bytes(raw_bytes, fname)

            with st.status("Running Universal AegisMed AI Pipeline...", expanded=True) as status:
                redact_patient_pii, analyze_any_medical_file, generate_medical_coding, _, generate_pdf_audit_report = load_ai_services()
                st.write("🔒 Step 1/3: Masking sensitive patient details (HIPAA Shield)...")
                safe_notes = redact_patient_pii(clinical_notes)

                st.write("🔬 Step 2/3: Running Universal Vision & Lab Report AI...")
                case_id = str(uuid.uuid4())[:8]
                vision_res = analyze_any_medical_file(image_bytes, fname, case_id, scan_category)

                st.write("🏥 Step 3/3: Matching ICD-10 guidelines & saving to SQL DB...")
                combined_context = f"{safe_notes}\nAI Scan Observations: {vision_res.get('detailed_observations', '')}"
                coding_res = generate_medical_coding(vision_res, combined_context)
                pdf_bytes = generate_pdf_audit_report(case_id, safe_notes, vision_res, coding_res)

                latency_ms = (time.time() - start_time) * 1000
                log_case_to_db(
                    case_id=case_id,
                    finding=vision_res["primary_finding"],
                    confidence=vision_res["confidence_score"],
                    icd10_code=coding_res.get("primary_icd10_code", "N/A"),
                    claim_risk=coding_res.get("claim_denial_risk", "LOW"),
                    latency_ms=latency_ms
                )

                st.session_state["latest_report"] = {
                    "case_id": case_id,
                    "image_bytes": image_bytes,
                    "safe_notes": safe_notes,
                    "vision_res": vision_res,
                    "coding_res": coding_res,
                    "pdf_bytes": pdf_bytes
                }
                st.session_state["chat_history"] = []
                status.update(label=f"✅ Complete ({vision_res['detected_modality']}) in {round(latency_ms/1000, 2)}s!", state="complete", expanded=False)

    if "latest_report" in st.session_state:
        rep = st.session_state["latest_report"]
        with col2:
            st.subheader("📊 Step 2: Universal Diagnostic & Insurance Report")
            st.caption(f"**Detected Modality:** {rep['vision_res']['detected_modality']}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Primary Finding", rep["vision_res"]["primary_finding"], f"{round(rep['vision_res']['confidence_score']*100, 1)}% Conf.")
            m2.metric("ICD-10 Code", rep["coding_res"].get("primary_icd10_code", "N/A"))
            risk = rep["coding_res"].get("claim_denial_risk", "LOW")
            m3.metric("Claim Denial Risk", f"{'🟢' if risk=='LOW' else '🔴'} {risk}")

            st.markdown("#### 🔒 1. Privacy-Protected Notes / Extracted Report")
            st.info(rep["safe_notes"])

            st.markdown("#### 🔬 2. Visual Scan & AI Clinical Observations")
            if rep["vision_res"].get("detailed_observations"):
                st.write(f"**AI Scan Summary:** {rep['vision_res']['detailed_observations']}")

            img_c1, img_c2 = st.columns(2)
            with img_c1:
                st.image(rep["image_bytes"], caption="Uploaded Scan / Report", use_container_width=True)
            with img_c2:
                st.image(Image.open(rep["vision_res"]["heatmap_saved_at"]), caption="AI Focus Heatmap", use_container_width=True)

            prob_df = pd.DataFrame({
                "Marker / Condition": list(rep["vision_res"]["top_5_probabilities"].keys()),
                "Score": list(rep["vision_res"]["top_5_probabilities"].values())
            }).set_index("Marker / Condition")
            st.bar_chart(prob_df)

            st.markdown("#### 🏥 3. ICD-10 Medical Coding & Insurance Summary")
            st.success(f"**Diagnosis:** {rep['coding_res'].get('icd10_description', '')}\n\n**Justification:** {rep['coding_res'].get('clinical_justification', '')}")

            st.download_button(
                label="📥 Download Official Hospital PDF Report",
                data=rep["pdf_bytes"],
                file_name=f"AegisMed_Audit_{rep['case_id']}.pdf",
                mime="application/pdf",
                type="primary"
            )

            st.divider()
            st.markdown("#### 💬 4. Ask AegisMed Clinical Co-Pilot")
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

            user_q = st.chat_input("Ask about lab values, MRI/X-Ray findings, or ICD-10 billing...")
            if user_q:
                st.session_state["chat_history"].append({"role": "user", "content": user_q})
                with st.chat_message("user"):
                    st.write(user_q)

                try:
                    gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
                    context_prompt = f"Answer concisely in 2-3 sentences based on this case. Notes: {rep['safe_notes']}. Scan: {rep['vision_res']['primary_finding']}. ICD-10: {rep['coding_res']}. Question: {user_q}"
                    ans = gemini_client.models.generate_content(model="gemini-3.5-flash-lite", contents=context_prompt).text
                except Exception:
                    ans = f"Based on the diagnostic finding ({rep['vision_res']['primary_finding']}) and ICD-10 code {rep['coding_res'].get('primary_icd10_code', 'R91.8')}, clinical correlation and physician sign-off are recommended before insurance claim submission."

                st.session_state["chat_history"].append({"role": "assistant", "content": ans})
                with st.chat_message("assistant"):
                    st.write(ans)

with tab2:
    st.subheader("📊 Hospital Operations & MLOps SQL Dashboard")
    df_logs = fetch_all_cases_df()
    if df_logs.empty:
        st.info("No cases logged yet! Run at least 1 analysis in Tab 1 to populate the SQL database.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Cases Audited", len(df_logs))
        k2.metric("Flagged Claims", len(df_logs[df_logs["claim_risk"] != "LOW"]))
        k3.metric("Avg Model Confidence", f"{round(df_logs['confidence'].mean(), 1)}%")
        k4.metric("Avg Pipeline Latency", f"{round(df_logs['latency_ms'].mean(), 0)} ms")

        st.dataframe(df_logs, use_container_width=True)
        sql_input = st.text_area(
            "Run any SELECT query on `diagnostic_logs`:",
            value="SELECT primary_finding, COUNT(*) AS total_cases, ROUND(AVG(confidence), 1) AS avg_conf FROM diagnostic_logs GROUP BY primary_finding ORDER BY total_cases DESC;",
            height=85
        )
        if st.button("▶️ Execute SQL Query"):
            if sql_input.strip().lower().startswith("select"):
                st.dataframe(run_custom_sql(sql_input), use_container_width=True)
