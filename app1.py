import streamlit as st
from pathlib import Path
import json
import shutil
import time
from datetime import datetime

# -----------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------

st.set_page_config(
    page_title="AI Powered Alzheimer's Disease Detection and Diagnostic Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------
# SESSION STATE
# -----------------------------------------------------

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

# -----------------------------------------------------
# CREATE REQUIRED FOLDERS
# -----------------------------------------------------

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

HISTORY_DIR = Path("history")
HISTORY_DIR.mkdir(exist_ok=True)

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------
# CUSTOM CSS
# -----------------------------------------------------

st.markdown("""
<style>

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

header{
background:transparent;
}

/* Background */

.stApp{

background:#000000;

color:#FFFFFF;

}

.stApp, .block-container, .card, .stMarkdown, .stText, .stFileUploader, .stSidebar {

color:#FFFFFF !important;

}

.hero, .hero * {

color:white !important;

}

/* Main */

.block-container{

padding-top:2rem;

padding-left:2rem;

padding-right:2rem;

}

/* Hero */

.hero{

background:#111111;

padding:40px;

border-radius:20px;

color:white;

margin-bottom:30px;

box-shadow:0 10px 25px rgba(255,255,255,.05);

}

/* Cards */

.card{

background:#111111;

border-radius:18px;

padding:25px;

box-shadow:0 8px 20px rgba(255,255,255,.05);

border:1px solid #222222;

}

/* Upload */

[data-testid="stFileUploader"]{

background:#121212;

border:2px dashed #FFFFFF;

border-radius:15px;

padding:15px;

color:#FFFFFF;

}

/* Sidebar */

[data-testid="stSidebar"]{

background:#000000;

color:#FFFFFF;

}

/* Hide Streamlit multipage navigator items in sidebar */

[data-testid="stSidebar"] div[role="listbox"],
[data-testid="stSidebar"] div[role="tablist"],
[data-testid="stSidebar"] div[role="listbox"] *,
[data-testid="stSidebar"] div[role="tablist"] * {

display:none !important;

}

</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------
# SIDEBAR
# -----------------------------------------------------

with st.sidebar:

    st.title("🧠 AI Diagnostic Assistant")

    st.markdown("---")

    st.subheader("Workflow")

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

# -----------------------------------------------------
# HERO
# -----------------------------------------------------

st.markdown("""
<div class="hero">

<h1 style="color:white;">
AI Powered Alzheimer's Disease Detection
and Diagnostic Assistant
</h1>



</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------
# CONTENT LAYOUT
# -----------------------------------------------------

right = st.columns([1])[0]

# -----------------------------------------------------
# MAIN CONTENT
# -----------------------------------------------------

with right:

    st.markdown("""
<div class="card">

<h2 align="center">
 Upload Brain MRI Scan
</h2>

<p align="center">

Upload a brain MRI image to begin AI analysis.

</p>

</div>
""", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose MRI Image",
        type=["jpg","jpeg","png"]
    )

    # -----------------------------------------------------
    # HANDLE MRI UPLOAD & VALIDATION
    # -----------------------------------------------------
    if uploaded_file is not None:
        # Save image
        save_path = UPLOAD_DIR / uploaded_file.name

        with open(save_path, "wb") as f:
            shutil.copyfileobj(uploaded_file, f)

        from utils.gemini_helper import validate_mri_image
        with st.spinner("Validating image..."):
            validation = validate_mri_image(str(save_path))

        if not validation.get("is_mri", True):
            st.error(f"❌ Cannot Diagnose: {validation.get('reason', 'The uploaded image is not recognized as a brain MRI scan.')}")
        else:
            # Update session state
            st.session_state.uploaded = True
            st.session_state.predicted = False
            st.session_state.summary_generated = False
            st.session_state.report_ready = False

            st.session_state.uploaded_filename = uploaded_file.name
            st.session_state.uploaded_file_path = str(save_path)

            st.success("✅ MRI uploaded and validated successfully!")
            st.info("Redirecting to Diagnosis Page...")

            # -----------------------------------------------------
            # UPDATE HISTORY
            # -----------------------------------------------------
            history_file = HISTORY_DIR / "prediction_history.json"
            history = []
            if history_file.exists():
                try:
                    with open(history_file, "r") as f:
                        history = json.load(f)
                        if not isinstance(history, list):
                            history = []
                except (json.JSONDecodeError, ValueError):
                    history = []

            history.append({
                "id": len(history) + 1,
                "filename": uploaded_file.name,
                "upload_time": datetime.now().strftime("%d-%m-%Y %H:%M"),
                "prediction": "",
                "confidence": "",
                "summary": "",
                "report": ""
            })

            try:
                with open(history_file, "w") as f:
                    json.dump(history, f, indent=4)
            except Exception:
                pass

            time.sleep(1.5)
            st.switch_page("pages/1_Diagnosis_report.py")

    st.markdown("---")

    st.subheader("🕒 Recent Uploads")

    history_file = HISTORY_DIR / "prediction_history.json"

    history = []

    if history_file.exists():

        try:

            with open(history_file, "r") as f:

                history = json.load(f)

                if not isinstance(history, list):

                    history = []

        except (json.JSONDecodeError, ValueError):

            history = []

    if len(history) == 0:

        st.info("No uploads yet.")

    else:

        for item in history[::-1][:5]:
            st.markdown(
                f"""
📄 **{item['filename']}**
🕒 {item['upload_time']}

---
"""
            )