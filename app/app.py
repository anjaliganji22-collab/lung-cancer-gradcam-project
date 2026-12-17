import io
import os
import time
import tempfile
import datetime
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from fpdf import FPDF

st.set_page_config(
    page_title="Explainable AI Lung Cancer Detection",
    page_icon="🫁",
    layout="wide",
)

# ---------- Session State Setup ----------
if "users" not in st.session_state:
    st.session_state.users = {
        "doctor": hashlib.sha256("doctor123".encode()).hexdigest()
    }
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "history" not in st.session_state:
    st.session_state.history = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


# ---------- Helper Functions ----------
def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()


@st.cache_resource
def load_model(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(ckpt_path):
        import urllib.request
        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
        url = "https://huggingface.co/..."
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, open(ckpt_path, "wb") as f:
            while True:
                chunk = r.read(8192)
                if not chunk:
                    break
                f.write(chunk)
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt = torch.load(ckpt_path, map_location=device)
    arch = ckpt.get("arch", "efficientnet_b0" if "efficientnet" in ckpt_path.lower() else "resnet50")
    class_names = ckpt.get("classes", ["Benign", "Malignant", "Normal"])
    val_acc = ckpt.get("val_acc", None)

    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
        target_layers = [model.features[-1]]
    elif arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(class_names))
        target_layers = [model.layer4[-1]]
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()
    return model, class_names, target_layers, device, arch, val_acc


def load_dicom_as_pil(file_bytes: bytes):
    import pydicom
    ds = pydicom.dcmread(io.BytesIO(file_bytes))
    arr = ds.pixel_array.astype(np.float32)
    arr = arr - arr.min()
    if arr.max() > 0:
        arr = (arr / arr.max()) * 255.0
    img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    meta = {
        "PatientID": str(getattr(ds, "PatientID", "N/A")),
        "Modality": str(getattr(ds, "Modality", "CT")),
        "SliceThickness": str(getattr(ds, "SliceThickness", "N/A")),
    }
    return img, meta


def read_uploaded_image(uploaded_file):
    file_bytes = uploaded_file.read()
    meta = {"Modality": "Standard Image"}
    if uploaded_file.name.lower().endswith(".dcm"):
        pil_img, meta = load_dicom_as_pil(file_bytes)
    else:
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return pil_img, meta


def preprocess_image(pil_img: Image.Image):
    img_resized = pil_img.convert("RGB").resize((224, 224))
    rgb_float = np.asarray(img_resized, dtype=np.float32) / 255.0
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensor = tf(img_resized).unsqueeze(0)
    return img_resized, rgb_float, tensor


def predict_single(model, tensor, device, class_names):
    t0 = time.time()
    with torch.no_grad():
        probs = torch.softmax(model(tensor.to(device)), dim=1)[0].cpu().numpy()
    elapsed_ms = (time.time() - t0) * 1000
    pred_idx = int(np.argmax(probs))
    return pred_idx, class_names[pred_idx], float(probs[pred_idx] * 100), probs, elapsed_ms


def generate_xai_overlay(model, target_layers, tensor, rgb_float, pred_idx, method="Grad-CAM"):
    targets = [ClassifierOutputTarget(pred_idx)]
    if method == "Grad-CAM":
        cam_cls = GradCAM
    elif method == "Grad-CAM++":
        cam_cls = GradCAMPlusPlus
    else:
        cam_cls = ScoreCAM

    with cam_cls(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]
    return show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)


def compute_risk(age, smoking, years_smoking, family_history):
    pts = 0
    if age >= 55:
        pts += 2
    elif age >= 40:
        pts += 1
    if smoking == "Yes":
        pts += 2
    if years_smoking >= 20:
        pts += 2
    elif years_smoking >= 5:
        pts += 1
    if family_history == "Yes":
        pts += 2

    if pts >= 5:
        return "High", pts
    elif pts >= 2:
        return "Medium", pts
    return "Low", pts


def build_pdf_report(patient_name, age, risk_label, risk_pts, pred_class, confidence, model_name, suggestion, orig_img, heatmap_img):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Lung Cancer XAI Diagnostic Summary Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Model: {model_name}", ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Patient Information & Baseline Risk", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"Patient Name: {patient_name}", ln=True)
    pdf.cell(0, 7, f"Age: {age} years", ln=True)
    pdf.cell(0, 7, f"Baseline Clinical Risk: {risk_label} ({risk_pts} points)", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "AI Prediction Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"Predicted Class: {pred_class}", ln=True)
    pdf.cell(0, 7, f"Confidence Score: {confidence:.2f}%", ln=True)
    pdf.ln(3)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f1, tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f2:
        orig_img.save(f1.name)
        Image.fromarray(heatmap_img).save(f2.name)
        pdf.image(f1.name, x=15, y=pdf.get_y(), w=80)
        pdf.image(f2.name, x=110, y=pdf.get_y(), w=80)
        pdf.ln(85)
        os.remove(f1.name)
        os.remove(f2.name)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Doctor's Suggestion / Notes", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6, suggestion or "No additional notes entered.")
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, "Disclaimer: Educational research prototype only. Not a standalone clinical diagnostic system.")
    return bytes(pdf.output())


def chatbot_answer(query: str, lang: str) -> str:
    q = query.lower()
    kb = {
        "English": {
            "malignant": "Malignant means the CT scan shows patterns associated with cancerous nodules. Further biopsy and consultation with an oncologist or pulmonologist are required.",
            "benign": "Benign means the nodule looks non-cancerous. A doctor may recommend follow-up CT scans to monitor it over time.",
            "normal": "Normal means no suspicious lung nodules were detected by the model on this CT slice.",
            "grad-cam": "Grad-CAM highlights the regions of the CT scan that influenced the AI model's decision the most using red/yellow heatmap colors.",
            "score-cam": "Score-CAM is a gradient-free explainability method that measures how strongly each feature map changes the prediction score.",
            "adenocarcinoma": "Adenocarcinoma is the most common subtype of non-small cell lung cancer, usually starting in the outer regions of the lungs.",
            "default": "I can explain terms like Malignant, Benign, Normal, Grad-CAM, Score-CAM, and Adenocarcinoma. This prototype is for educational use only.",
        },
        "Kannada": {
            "malignant": "Malignant (ಮಾರಕ) ಎಂದರೆ CT ಸ್ಕ್ಯಾನ್‌ನಲ್ಲಿ ಕ್ಯಾನ್ಸರ್ ಲಕ್ಷಣಗಳಿರುವ ಗಡ್ಡೆಗಳು ಕಂಡುಬಂದಿವೆ. ದೃಢೀಕರಣಕ್ಕಾಗಿ ವೈದ್ಯರ ಸಲಹೆ ಮತ್ತು ಬಯಾಪ್ಸಿ ಅಗತ್ಯ.",
            "benign": "Benign (ಸೌಮ್ಯ) ಎಂದರೆ ಗಡ್ಡೆ ಕ್ಯಾನ್ಸರ್ ಅಲ್ಲದಿರುವ ಸಾಧ್ಯತೆ ಹೆಚ್ಚು. ವೈದ್ಯರು ನಿಯಮಿತ CT ಸ್ಕ್ಯಾನ್ ಮೂಲಕ ಗಮನಿಸಲು ಸೂಚಿಸಬಹುದು.",
            "normal": "Normal (ಸಾಮಾನ್ಯ) ಎಂದರೆ ಈ CT ಸ್ಕ್ಯಾನ್‌ನಲ್ಲಿ ಯಾವುದೇ ಅನುಮಾನಾಸ್ಪದ ಗಡ್ಡೆ ಕಂಡುಬಂದಿಲ್ಲ.",
            "grad-cam": "Grad-CAM ಎನ್ನುವುದು AI ಮಾದರಿ ತನ್ನ ನಿರ್ಧಾರಕ್ಕೆ CT ಸ್ಕ್ಯಾನ್‌ನ ಯಾವ ಭಾಗವನ್ನು ನೋಡಿದೆ ಎಂಬುದನ್ನು ಕೆಂಪು/ಹಳದಿ ಬಣ್ಣಗಳಲ್ಲಿ ತೋರಿಸುವ ತಂತ್ರವಾಗಿದೆ.",
            "score-cam": "Score-CAM ಗ್ರೇಡಿಯಂಟ್ ಇಲ್ಲದೆ AI ನ ಗಮನ ಪ್ರದೇಶಗಳನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ತೋರಿಸುವ XAI ವಿಧಾನವಾಗಿದೆ.",
            "adenocarcinoma": "Adenocarcinoma (ಅಡೆನೊಕಾರ್ಸಿನೋಮಾ) ಶ್ವಾಸಕೋಶದ ಕ್ಯಾನ್ಸರ್‌ನ ಸಾಮಾನ್ಯ ವಿಧವಾಗಿದೆ, ಇದು ಸಾಮಾನ್ಯವಾಗಿ ಶ್ವಾಸಕೋಶದ ಹೊರಭಾಗದಲ್ಲಿ ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತದೆ.",
            "default": "ನಾನು Malignant, Benign, Normal, Grad-CAM, Score-CAM, ಮತ್ತು Adenocarcinoma ಬಗ್ಗೆ ಸರಳವಾಗಿ ವಿವರಿಸಬಲ್ಲೆ.",
        },
        "Hindi": {
            "malignant": "Malignant (घातक) का अर्थ है कि CT स्कैन में कैंसर से जुड़े संदिग्ध नोड्यूल के संकेत मिले हैं। डॉक्टर से सलाह और बायोप्सी ज़रूरी है।",
            "benign": "Benign (सौम्य) का अर्थ है कि नोड्यूल गैर-कैंसरयुक्त दिख रहा है। डॉक्टर समय के साथ फॉलो-अप स्कैन की सलाह दे सकते हैं।",
            "normal": "Normal (सामान्य) का अर्थ है कि इस CT स्लाइस में कोई संदिग्ध नोड्यूल नहीं मिला है।",
            "grad-cam": "Grad-CAM एक तकनीक है जो लाल/पीले रंग के हीटमैप से दिखाती है कि AI मॉडल ने CT स्कैन के किस हिस्से के आधार पर निर्णय लिया।",
            "score-cam": "Score-CAM एक ग्रेडिएंट-फ्री XAI तरीका है जो फीचर मैप्स के प्रभाव से महत्वपूर्ण क्षेत्रों को हाईलाइट करता है।",
            "adenocarcinoma": "Adenocarcinoma फेफड़ों के कैंसर का सबसे सामान्य प्रकार है, जो आमतौर पर फेफड़ों के बाहरी हिस्सों में शुरू होता है।",
            "default": "मैं Malignant, Benign, Normal, Grad-CAM, Score-CAM और Adenocarcinoma जैसे शब्दों को सरल भाषा में समझा सकता हूँ।",
        },
    }
    lang_kb = kb.get(lang, kb["English"])
    for key, val in lang_kb.items():
        if key in q:
            return val
    return lang_kb["default"]


# ---------- Authentication Gate ----------
if not st.session_state.logged_in:
    st.title("🫁 Explainable AI for Lung Cancer Detection")
    st.caption("Doctor / Researcher Portal — Educational Research Prototype")

    tab_login, tab_reg = st.tabs(["Login", "Register"])
    with tab_login:
        u = st.text_input("Username", value="doctor")
        p = st.text_input("Password", type="password", value="doctor123")
        if st.button("Login", type="primary"):
            if u in st.session_state.users and st.session_state.users[u] == hash_pw(p):
                st.session_state.logged_in = True
                st.session_state.username = u
                st.rerun()
            else:
                st.error("Invalid username or password.")
        st.info("Demo login: username `doctor` | password `doctor123`")

    with tab_reg:
        new_u = st.text_input("New Username")
        new_p = st.text_input("New Password", type="password")
        if st.button("Create Account"):
            if new_u and new_p:
                if new_u in st.session_state.users:
                    st.warning("Username already exists.")
                else:
                    st.session_state.users[new_u] = hash_pw(new_p)
                    st.success("Account created! Switch to Login tab.")
            else:
                st.warning("Enter both username and password.")
    st.stop()


# ---------- Available Models ----------
available_models = ["resnet50_best.pth"]


# ---------- Sidebar: Patient Risk & Navigation ----------
with st.sidebar:
    st.markdown(f"**Logged in as:** `{st.session_state.username}`")
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

    st.divider()
    st.subheader("Patient Risk Calculator")
    patient_name = st.text_input("Patient Name", value="Patient_01")
    age = st.number_input("Age", min_value=1, max_value=120, value=45)
    smoking = st.selectbox("Smoking Status", ["No", "Yes"])
    years_smoking = st.number_input("Years of Smoking", min_value=0, max_value=80, value=0)
    family_history = st.selectbox("Family History of Lung Cancer", ["No", "Yes"])

    risk_label, risk_pts = compute_risk(age, smoking, years_smoking, family_history)
    r_color = "red" if risk_label == "High" else ("orange" if risk_label == "Medium" else "green")
    st.markdown(f"**Baseline Risk:** :{r_color}[**{risk_label}**] ({risk_pts} pts)")

    st.divider()
    selected_model_file = st.selectbox("Primary Model", available_models)
    st.caption("Educational prototype — not for clinical diagnosis.")

model, class_names, target_layers, device, arch, val_acc = load_model(selected_model_file)

st.title("🫁 Explainable AI for Lung Cancer Detection Using Grad-CAM")

tabs = st.tabs([
    "Single Scan & 3-Method XAI",
    "Batch CT Upload",
    "Multi-Slice Viewer",
    "Model Comparison",
    "Doctor Dashboard & History",
    "Multilingual Chatbot",
])

# ---------- Tab 1: Single Scan, 3-Method XAI & PDF ----------
with tabs[0]:
    st.subheader("Upload Single CT Scan (JPG / PNG / DICOM .dcm)")
    xai_methods = st.multiselect(
        "Select XAI Methods to Compare Side-by-Side",
        ["Grad-CAM", "Grad-CAM++", "Score-CAM"],
        default=["Grad-CAM", "Grad-CAM++", "Score-CAM"],
    )
    single_file = st.file_uploader("Choose CT Scan", type=["jpg", "jpeg", "png", "dcm"], key="single")

    if single_file is not None:
        pil_img, meta = read_uploaded_image(single_file)
        img_resized, rgb_float, tensor = preprocess_image(pil_img)
        pred_idx, pred_class, confidence, probs, elapsed_ms = predict_single(model, tensor, device, class_names)

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Predicted Class", pred_class)
            st.metric("Confidence", f"{confidence:.2f}%")
            st.write(f"**Model:** `{arch}` | **Inference:** `{elapsed_ms:.1f} ms` | **Modality:** `{meta.get('Modality', 'CT')}`")
            st.write(f"**Patient Baseline Risk:** {risk_label} ({risk_pts} pts)")
            for c_name, p in zip(class_names, probs):
                st.progress(float(p), text=f"{c_name}: {p*100:.2f}%")
        with c2:
            st.image(img_resized, caption="Original CT Scan (224×224)", use_container_width=True)

        st.divider()
        st.subheader("3-Method XAI Heatmap Comparison")
        overlays = {}
        if xai_methods:
            cols = st.columns(len(xai_methods))
            for col, method in zip(cols, xai_methods):
                with col:
                    with st.spinner(f"Running {method}..."):
                        ov = generate_xai_overlay(model, target_layers, tensor.to(device), rgb_float, pred_idx, method=method)
                        overlays[method] = ov
                    st.image(ov, caption=f"{method} — {pred_class}", use_container_width=True)

        st.divider()
        suggestion = st.text_area("Doctor's Suggestion / Clinical Note", value="Recommend follow-up review with radiologist.")
        col_save, col_pdf = st.columns(2)

        with col_save:
            if st.button("Save Result to Doctor Dashboard"):
                st.session_state.history.append({
                    "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Patient": patient_name,
                    "Age": age,
                    "Risk": risk_label,
                    "Model": arch,
                    "Prediction": pred_class,
                    "Confidence %": round(confidence, 2),
                    "File": single_file.name,
                })
                st.success("Saved to Doctor Dashboard & History!")

        with col_pdf:
            rep_heatmap = overlays.get("Grad-CAM")
            if rep_heatmap is None and overlays:
                rep_heatmap = list(overlays.values())[0]
            if rep_heatmap is not None:
                pdf_bytes = build_pdf_report(
                    patient_name, age, risk_label, risk_pts,
                    pred_class, confidence, arch, suggestion, img_resized, rep_heatmap
                )
                st.download_button(
                    "Download Hospital PDF Report",
                    data=pdf_bytes,
                    file_name=f"{patient_name}_lung_report.pdf",
                    mime="application/pdf",
                )

# ---------- Tab 2: Batch CT Upload ----------
with tabs[1]:
    st.subheader("Batch CT Upload (5–10+ Scans at Once)")
    batch_files = st.file_uploader(
        "Upload multiple CT scans (JPG / PNG / DCM)",
        type=["jpg", "jpeg", "png", "dcm"],
        accept_multiple_files=True,
        key="batch",
    )
    if batch_files:
        rows = []
        for f in batch_files:
            pil_img, _ = read_uploaded_image(f)
            _, _, tensor = preprocess_image(pil_img)
            _, pred_class, conf, _, ms = predict_single(model, tensor, device, class_names)
            rows.append({
                "Filename": f.name,
                "Model": arch,
                "Prediction": pred_class,
                "Confidence (%)": round(conf, 2),
                "Flag": "Review Needed" if pred_class != "Normal" else "Clear",
                "Time (ms)": round(ms, 1),
            })
        df_batch = pd.DataFrame(rows)
        st.dataframe(df_batch, use_container_width=True)

# ---------- Tab 3: Multi-Slice CT Viewer ----------
with tabs[2]:
    st.subheader("3D / Multi-Slice CT Slice Viewer")
    slice_files = st.file_uploader(
        "Upload sequential axial CT slices (JPG / PNG / DCM)",
        type=["jpg", "jpeg", "png", "dcm"],
        accept_multiple_files=True,
        key="slices",
    )
    if slice_files:
        slice_files = sorted(slice_files, key=lambda x: x.name)
        idx = st.slider("Scroll Axial Slice", min_value=1, max_value=len(slice_files), value=1) - 1
        cur_file = slice_files[idx]
        cur_file.seek(0)
        pil_img, _ = read_uploaded_image(cur_file)
        img_resized, rgb_float, tensor = preprocess_image(pil_img)
        pred_idx, pred_class, conf, _, _ = predict_single(model, tensor, device, class_names)
        ov = generate_xai_overlay(model, target_layers, tensor.to(device), rgb_float, pred_idx, method="Grad-CAM")

        s1, s2 = st.columns(2)
        with s1:
            st.image(img_resized, caption=f"Slice {idx+1}/{len(slice_files)}: {cur_file.name}", use_container_width=True)
        with s2:
            st.image(ov, caption=f"Grad-CAM: {pred_class} ({conf:.2f}%)", use_container_width=True)

# ---------- Tab 4: Model Comparison ----------
with tabs[3]:
    st.subheader("CNN Model Comparison (EfficientNet-B0 vs ResNet50)")
    comp_file = st.file_uploader("Upload a CT scan to compare models", type=["jpg", "jpeg", "png", "dcm"], key="comp")
    if comp_file is not None:
        pil_img, _ = read_uploaded_image(comp_file)
        _, _, tensor = preprocess_image(pil_img)
        comp_rows = []
        for m_file in available_models:
            m, c_names, _, dev, m_arch, m_val = load_model(m_file)
            _, p_cls, conf, _, ms = predict_single(m, tensor, dev, c_names)
            comp_rows.append({
                "Model File": m_file,
                "Architecture": m_arch,
                "Saved Val Acc": f"{m_val*100:.2f}%" if m_val else "N/A",
                "Prediction": p_cls,
                "Confidence (%)": round(conf, 2),
                "Inference (ms)": round(ms, 2),
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)
    else:
        st.info(f"Detected models in repo: {', '.join(available_models)}")
