import os
import streamlit as st
import google.generativeai as genai

def get_api_key():
    # 1. Try environment variables
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if api_key and api_key.strip():
        return api_key.strip()
    
    # 2. Try streamlit secrets
    try:
        # Check keys robustly, ignoring potential UTF-8 BOM prefix (\ufeff)
        for secret_key in list(st.secrets.keys()):
            clean_key = secret_key.replace("\ufeff", "").strip()
            if clean_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                key = st.secrets[secret_key]
                if key and key.strip():
                    return key.strip()
    except Exception:
        pass
        
    # 3. Try streamlit session state
    if "gemini_api_key" in st.session_state and st.session_state.gemini_api_key:
        key = st.session_state.gemini_api_key
        if key and key.strip():
            return key.strip()
        
    return None

def generate_clinical_summary(prediction, confidence):
    api_key = get_api_key()
    if not api_key:
        return {
            "success": False,
            "error": "Gemini API key is not configured. Please set the GEMINI_API_KEY environment variable or enter it in the sidebar settings."
        }
        
    try:
        genai.configure(api_key=api_key)
        # Use gemini-3.1-flash-lite as it is fast and suitable for summaries
        model = genai.GenerativeModel("gemini-3.1-flash-lite")
        
        prompt = f"""
You are an expert AI clinical neurologist. Analyze the following classification result from an AI model that predicts Alzheimer's Disease stage based on brain MRI scans.

Diagnostic Classification: {prediction}
Confidence: {confidence:.2f}%

Please generate a professional, structured clinical summary containing:
1. **Diagnosis Overview**: Explain what "{prediction}" means in the context of Alzheimer's disease progression (from non-demented to moderate dementia).
2. **Clinical Explanation**: Describe what neuroimaging markers (e.g., hippocampal atrophy, ventricular enlargement, cortical thinning) are typically associated with this stage in clinical literature.
3. **Educational Insights & Advice**: Provide actionable guidance, cognitive activities, lifestyle recommendations, and care planning advice for patients and their families at this stage.
4. **Suggested Next Steps**: Detail what further diagnostic tests, specialist consults (e.g., neurologist, neuropsychologist), or cognitive monitoring should be considered.

Write in a compassionate, professional, and clear medical tone. Format the output with clear markdown headings, bullet points, and bold text. Do not provide diagnostic codes (like ICD-10) unless highly relevant, but do format using clean Markdown structure.
"""
        
        response = model.generate_content(prompt)
        return {
            "success": True,
            "text": response.text
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to generate summary: {str(e)}"
        }

def validate_mri_image(image_path):
    api_key = get_api_key()
    if not api_key:
        return {
            "success": True,
            "is_mri": True,
            "reason": "API Key not configured, validation bypassed."
        }
        
    try:
        from PIL import Image
        img = Image.open(image_path)
        # Create a low-resolution thumbnail to minimize network upload payload and reduce latency
        img = img.copy()
        img.thumbnail((256, 256))
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-3.1-flash-lite")
        
        prompt = (
            "You are a medical image validation assistant. Analyze the uploaded image. "
            "Determine if it is a human brain MRI (Magnetic Resonance Imaging) scan. "
            "Respond with exactly one word: 'YES' if it is a brain MRI scan, or 'NO' if it is anything else (e.g. a normal photo, a dog, a chart, a chest X-ray, CT of another body part, etc.)."
        )
        
        response = model.generate_content([prompt, img])
        text = response.text.strip().upper()
        
        is_mri = "YES" in text
        return {
            "success": True,
            "is_mri": is_mri,
            "reason": "The uploaded image does not appear to be a human brain MRI scan." if not is_mri else ""
        }
    except Exception as e:
        return {
            "success": False,
            "is_mri": True,
            "error": str(e)
        }
