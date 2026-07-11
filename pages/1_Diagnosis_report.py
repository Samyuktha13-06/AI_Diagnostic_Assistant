import streamlit as st
from pathlib import Path
from PIL import Image
import time
import pandas as pd

from utils.history import update_prediction
from utils.gemini_helper import get_api_key, generate_clinical_summary
from utils.report_generator import generate_pdf_report
from predict import predict_image

# Initialize session state variables if page is accessed/refreshed directly
defaults = {
    "uploaded": False,
    "predicted": False,
    "summary_generated": False,
    "report_ready": False,
    "uploaded_file_path": None,
    "uploaded_filename": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Diagnosis Report",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("🧠 AI Diagnostic Assistant")
    st.markdown("---")
    
    # Back navigation button
    if st.button("◀ Upload New MRI", use_container_width=True):
        st.session_state.uploaded = False
        st.session_state.predicted = False
        st.session_state.summary_generated = False
        st.session_state.report_ready = False
        st.session_state.uploaded_file_path = None
        st.session_state.uploaded_filename = None
        st.session_state.gemini_summary = None
        st.switch_page("app1.py")
        
    st.markdown("---")
    st.subheader("Workflow")
    
    # Workflow steps
    if st.session_state.uploaded:
        st.success("✅ MRI Uploaded")
    else:
        st.info("⬜ Upload MRI")
        
    if st.session_state.predicted:
        st.success("✅ AI Analysis")
    else:
        st.info("⬜ AI Analysis")
        
    if st.session_state.predicted:
        st.success("✅ Diagnosis Report")
    else:
        st.info("⬜ Diagnosis Report")
        
    if st.session_state.summary_generated:
        st.success("✅ Clinical Summary")
    else:
        st.info("⬜ Clinical Summary")
        
    if st.session_state.report_ready:
        st.success("✅ Download Report")
    else:
        st.info("⬜ Download Report")
        
    st.markdown("---")
    st.caption("Version 1.0")

st.markdown("""
<style>

.report-card{

background:white;

padding:28px;

border-radius:18px;

box-shadow:0px 8px 20px rgba(0,0,0,0.08);

border:1px solid #E5E7EB;

margin-top:10px;

}

.report-title{

font-size:28px;

font-weight:bold;

color:#0F4C81;

margin-bottom:20px;

}

.info-title{

font-size:15px;

color:#6B7280;

margin-bottom:2px;

}

.info-value{

font-size:24px;

font-weight:bold;

margin-bottom:18px;

}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# CHECK SESSION
# --------------------------------------------------

image_path = st.session_state.uploaded_file_path

if image_path is None:
    st.warning("⚠️ No active session found. Please upload a brain MRI scan first to view the diagnosis report.")
    if st.button("Go to Upload Page", type="primary", use_container_width=True):
        st.switch_page("app1.py")
    st.stop()

st.markdown("""
# 🩺 AI Diagnosis Report

Upload completed successfully.

The uploaded MRI scan is ready for AI analysis.
""")   

image = Image.open(image_path)

if not st.session_state.predicted:
    left, right = st.columns([1,1])

    with left:
        st.subheader("🖼 Uploaded MRI Scan")
        st.image(
            image,
            use_container_width=True
        )

    with right:
        st.subheader("AI Analysis")
        analyze = st.button(
            "🧠 Analyze MRI",
            use_container_width=True,
            type="primary"
        )

        if analyze:
            with st.spinner("Running AI Model..."):
                start = time.time()
                result = predict_image(image_path)
                end = time.time()

            st.session_state.result = result
            st.session_state.predicted = True
            st.session_state.inference_time = end - start
            st.rerun()

else:
    result = st.session_state.result
    prediction = result["prediction"]
    confidence = result["confidence"]

    update_prediction(
        st.session_state.uploaded_filename,
        prediction,
        confidence
    )

    inference_time = st.session_state.inference_time

    diagnosis_color = {
        "NonDemented": "#10B981",
        "VeryMildDemented": "#FBBF24",
        "MildDemented": "#F97316",
        "ModerateDemented": "#EF4444"
    }

    diagnosis_icon = {
        "NonDemented":"🟢",
        "VeryMildDemented":"🟡",
        "MildDemented":"🟠",
        "ModerateDemented":"🔴"
    }

    st.success("✅ Analysis Completed")

    # Create Tabs
    tab1, tab2, tab3 = st.tabs([
        "📋 Diagnosis Report",
        "🧠 AI Clinical Summary",
        "📥 Download Report"
    ])

    with tab1:
        col_left, col_right = st.columns([1, 2])
        with col_left:
            st.subheader("🖼 Uploaded MRI Scan")
            st.image(
                image,
                use_container_width=True
            )
        with col_right:
            col_card, col_chart = st.columns([1, 1.3])
            with col_card:
                st.markdown(f"""
<div class="report-card">

<div class="report-title">

🩺 AI Diagnosis Summary

</div>

<div class="info-title">

Diagnosis

</div>

<div class="info-value" style="color:{diagnosis_color[prediction]};">

{diagnosis_icon[prediction]} {prediction}

</div>

<div class="info-title">

Status

</div>

<div class="info-value" style="color:#10B981;">

✔ Analysis Completed

</div>

</div>

""", unsafe_allow_html=True)

            with col_chart:
                st.markdown("### 📊 Probability Distribution")
                probs = result["probabilities"]
                df_probs = pd.DataFrame(list(probs.items()), columns=["Diagnosis Class", "Probability (%)"])
                df_probs = df_probs.set_index("Diagnosis Class")
                st.bar_chart(df_probs)

    with tab2:
        st.subheader("🧠 AI Clinical Summary")
        st.write(
            """
This section provides a clinical explanation and educational details based on the predicted Alzheimer's disease stage.
"""
        )

        # Standard baseline reference (rule-based fallback)
        st.markdown("### Standard Reference")
        clinical_summary = {
            "NonDemented": {
                "title": "Non Demented",
                "summary": "The uploaded MRI scan has been classified as Non Demented. No significant signs associated with Alzheimer's disease were detected by the AI model. Regular health checkups and a healthy lifestyle are recommended."
            },
            "VeryMildDemented": {
                "title": "Very Mild Demented",
                "summary": "The uploaded MRI scan has been classified as Very Mild Demented. This stage may be associated with subtle cognitive changes. Further clinical evaluation by a neurologist is recommended."
            },
            "MildDemented": {
                "title": "Mild Demented",
                "summary": "The MRI scan has been classified as Mild Demented. The AI model detected imaging features commonly associated with mild Alzheimer's disease. Professional medical consultation is advised."
            },
            "ModerateDemented": {
                "title": "Moderate Demented",
                "summary": "The MRI scan has been classified as Moderate Demented. The detected imaging characteristics are consistent with more advanced Alzheimer's disease. Immediate specialist consultation is strongly recommended."
            }
        }
        summary = clinical_summary[prediction]
        st.info(f"**{summary['title']}**: {summary['summary']}")

        st.markdown("---")
        st.markdown("### Gemini Deep Analysis")

        # Gemini AI generation
        api_key = get_api_key()
            
        if not api_key:
            st.warning("Gemini API key is missing. Please configure the `GEMINI_API_KEY` environment variable or define it in `.streamlit/secrets.toml` to unlock AI-generated summaries.")
        else:
            if st.session_state.get("gemini_summary") is None:
                if st.button("🧠 Generate AI Clinical Summary", type="primary", use_container_width=True):
                    with st.spinner("Generating clinical summary with Gemini..."):
                        summary_res = generate_clinical_summary(prediction, confidence)
                        if summary_res["success"]:
                            st.session_state.gemini_summary = summary_res["text"]
                            st.session_state.summary_generated = True
                            st.rerun()
                        else:
                            st.error(summary_res["error"])
            else:
                st.markdown(st.session_state.gemini_summary)
                
                st.warning(
                    """
⚠ Disclaimer

This clinical summary has been generated using Artificial Intelligence.

It should NOT be considered a medical diagnosis.

Always consult a qualified neurologist or healthcare professional.
"""
                )
                
                if st.button(" Regenerate Summary", use_container_width=True):
                    st.session_state.gemini_summary = None
                    st.session_state.summary_generated = False
                    st.rerun()

    with tab3:
        st.subheader(" Download Clinical Report")
        st.write("Generate a comprehensive PDF diagnostic report containing patient information, MRI image, probability distributions, and the AI clinical summary.")
        
        pdf_filename = f"Alzheimers_Diagnosis_Report_{st.session_state.uploaded_filename.split('.')[0]}.pdf"
        pdf_path = Path("reports") / pdf_filename

        # Generate report button if not already generated
        if not st.session_state.get("report_ready") or not pdf_path.exists():
            if st.button("Compile PDF Report", type="primary", use_container_width=True):
                with st.spinner("Generating professional PDF report..."):
                    # Get gemini summary if it exists, otherwise pass None
                    gemini_text = st.session_state.get("gemini_summary")
                    
                    res = generate_pdf_report(
                        image_path=image_path,
                        prediction=prediction,
                        confidence=confidence,
                        probabilities=result["probabilities"],
                        inference_time=inference_time,
                        gemini_summary=gemini_text,
                        output_pdf_path=str(pdf_path)
                    )
                    
                    if res["success"]:
                        st.session_state.report_ready = True
                        st.session_state.report_pdf_path = res["path"]
                        st.rerun()
                    else:
                        st.error(f"Failed to generate report: {res['error']}")
        else:
            st.success(" Report compiled successfully!")
            
            # Read PDF bytes to serve in download button
            with open(st.session_state.report_pdf_path, "rb") as f:
                pdf_bytes = f.read()
                
            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_bytes,
                file_name=pdf_filename,
                mime="application/pdf",
                use_container_width=True
            )
            
            if st.button(" Recompile Report", use_container_width=True):
                st.session_state.report_ready = False
                st.session_state.report_pdf_path = None
                st.rerun()