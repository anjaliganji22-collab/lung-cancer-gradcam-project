"""Streamlit Lung CT Screening & Explainable AI (XAI) Research Workspace."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
APP_DIR = Path(__file__).resolve().parent
for path_entry in (str(PROJECT_ROOT), str(SRC_DIR), str(APP_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from batch_compare import compare_models
from chatbot_utils import DISCLAIMERS, QUICK_PROMPTS, SUPPORTED_LANGUAGES, answer_question
from dicom_utils import load_dicom_file, load_dicom_series, load_image_or_dicom
from history_utils import append_history_entry, clear_history, load_history
from report_utils import build_pdf_report
from risk_calc import calculate_patient_risk
from xai import (
    capture_activations_and_grads,
    compute_gradcam,
    compute_gradcam_pp,
    compute_scorecam,
    create_overlay_panel,
    load_model,
    predict,
    preprocess_pil_image,
    render_comparison_image,
)

MODELS_DIR = PROJECT_ROOT / "models"
DATA_TEST_DIR = PROJECT_ROOT / "data" / "test"
HISTORY_PATH = PROJECT_ROOT / "outputs" / "scan_history.json"

DEMO_USERS: dict[str, dict[str, Any]] = {
    "dr.sharma": {
        "password": "pulmo2026",
        "name": "Dr. A. Sharma",
        "role": "Pulmonologist",
        "can_edit_notes": True,
    },
    "dr.ananya": {
        "password": "rad2026",
        "name": "Dr. Ananya Rao",
        "role": "Radiologist",
        "can_edit_notes": True,
    },
    "researcher": {
        "password": "demo123",
        "name": "Research Demo",
        "role": "Researcher",
        "can_edit_notes": False,
    },
}

CT_WINDOWS: dict[str, tuple[float | None, float | None]] = {
    "Lung Window (WL -600, WW 1500)": (-600.0, 1500.0),
    "Mediastinal Window (WL 40, WW 400)": (40.0, 400.0),
    "Auto Min-Max": (None, None),
}

PORTALS: tuple[dict[str, str], ...] = (
    {
        "key": "clinician",
        "title": "🩺 Clinician Portal",
        "description": (
            "Upload CT or multi-slice DICOM scans, inspect Grad-CAM / Grad-CAM++ / Score-CAM "
            "heatmaps, review scan history, and download PDF reports."
        ),
        "default_user": "dr.sharma",
    },
    {
        "key": "patient_qa",
        "title": "💬 Patient Risk & Q&A Portal",
        "description": (
            "Calculate baseline lung screening risk and ask questions about scan results, "
            "terms, and heatmaps in English, Kannada, and Hindi."
        ),
        "default_user": "dr.ananya",
    },
    {
        "key": "model_batch",
        "title": "📊 Model & Batch Portal",
        "description": (
            "Compare ResNet50 vs. EfficientNet-B0 on batch CT uploads with confidence scores, "
            "inference speed, and risk flags."
        ),
        "default_user": "researcher",
    },
)


@st.cache_resource(show_spinner="Loading PyTorch checkpoint...")
def get_cached_model(model_key: str) -> tuple[torch.nn.Module, list[str], torch.nn.Module, str]:
    """Load and cache ResNet50 or EfficientNet-B0 checkpoint."""
    ckpt_name = "resnet50_lung.pth" if model_key == "ResNet50" else "efficientnet_lung.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_model(MODELS_DIR / ckpt_name, device=device)


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "user": None,
        "active_portal": "clinician",
        "latest_analysis": None,
        "sample_image_path": None,
        "chat_messages": [],
        "doctor_notes": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.dialog("ℹ️ Lung Cancer Detection Using Grad-CAM — Prototype Info")
def show_prototype_info_dialog() -> None:
    """Display prototype architecture, benchmark highlights, and educational disclaimer."""
    st.markdown(
        """
        **Lung Cancer Detection Using Grad-CAM** is an educational and research prototype built on
        the **IQ-OTH/NCCD** lung CT dataset (`1,097` scans across `Normal`, `Benign`, and `Malignant`).

        **Key Capabilities:**
        - **Dual Backbones:** Pretrained `ResNet50` (`92.73%` test accuracy) and `EfficientNet-B0` (`100.00%` test accuracy, `~21.9 ms/image` on CPU).
        - **3-Method XAI:** Side-by-side `Grad-CAM`, `Grad-CAM++`, and `Score-CAM` visual attribution overlays.
        - **DICOM & Clinical Workflow:** CT windowing, multi-slice DICOM slider, baseline risk scoring, batch triage, scan history, PDF reporting, and English / Kannada / Hindi Q&A.
        """
    )
    st.warning(
        "⚠️ Educational Research Prototype Disclaimer: Not intended for clinical diagnosis or "
        "medical decision-making without evaluation by a qualified radiologist or pulmonologist."
    )


def _sign_in_user(username: str, portal_key: str) -> None:
    """Activate a demo user session for the chosen portal."""
    user_rec = DEMO_USERS[username]
    st.session_state.user = {"username": username, **user_rec}
    st.session_state.active_portal = portal_key


def render_login_screen() -> None:
    """Render default Streamlit welcome screen with portal selection and clinician sign-in."""
    hdr_left, hdr_right = st.columns([4.5, 1.5], vertical_alignment="center")
    with hdr_left:
        st.title("🫁 Lung Cancer Detection Using Grad-CAM")
        st.caption("Select your portal or sign in with clinician credentials to continue.")
    with hdr_right:
        if st.button("ℹ️ Prototype Info", key="prototype_info_btn", use_container_width=True):
            show_prototype_info_dialog()

    st.warning(
        "⚠️ **Educational Research Prototype Disclaimer:** Lung Cancer Detection Using Grad-CAM is "
        "for academic and explainable-AI demonstration only. Outputs are not a clinical diagnosis."
    )

    card_cols = st.columns(3)
    for col, portal in zip(card_cols, PORTALS):
        with col:
            with st.container(border=True):
                st.subheader(portal["title"])
                st.write(portal["description"])
                if st.button(
                    "Continue →",
                    key=f"portal_continue_{portal['key']}",
                    type="primary",
                    use_container_width=True,
                ):
                    _sign_in_user(portal["default_user"], portal["key"])
                    st.rerun()

    with st.expander("🔐 Clinician / Role Sign-In with Custom Credentials"):
        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            with st.form("login_form"):
                username = st.text_input("Username", value="dr.sharma")
                password = st.text_input("Password", type="password", value="pulmo2026")
                portal_sel = st.selectbox(
                    "Target Portal",
                    options=[p["key"] for p in PORTALS],
                    format_func=lambda k: next(p["title"] for p in PORTALS if p["key"] == k),
                )
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submitted:
                user_key = username.strip().lower()
                user_rec = DEMO_USERS.get(user_key)
                if user_rec and password == user_rec["password"]:
                    _sign_in_user(user_key, portal_sel)
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        with c_right:
            st.markdown(
                """
                **Demo Accounts**

                | Username | Password | Role |
                | :--- | :--- | :--- |
                | `dr.sharma` | `pulmo2026` | Pulmonologist |
                | `dr.ananya` | `rad2026` | Radiologist |
                | `researcher` | `demo123` | Researcher |
                """
            )


def render_sidebar_profile_and_risk() -> tuple[dict[str, Any], dict[str, Any]]:
    """Render clinician session info and Patient Risk Calculator in the sidebar."""
    user = st.session_state.user
    st.sidebar.markdown(f"### 👤 Signed In: {user['name']}")
    st.sidebar.caption(f"Role: **{user['role']}** (`{user['username']}`)")
    if st.sidebar.button("🚪 Sign Out", use_container_width=True):
        st.session_state.user = None
        st.session_state.latest_analysis = None
        st.rerun()

    st.sidebar.divider()
    st.sidebar.header("🩺 Patient Risk Calculator")
    patient_id = st.sidebar.text_input("Patient ID / Name", value="PT-1001")
    age = st.sidebar.number_input("Age (years)", min_value=0, max_value=120, value=58, step=1)
    smoker_choice = st.sidebar.radio("Smoking Status", options=["No", "Yes"], index=1, horizontal=True)
    is_smoker = smoker_choice == "Yes"
    max_smoke = max(int(age), 0)
    default_smoke = min(20, max_smoke) if is_smoker else 0
    smoking_years = st.sidebar.slider(
        "Years of Smoking",
        min_value=0,
        max_value=max(max_smoke, 1),
        value=default_smoke,
        disabled=(max_smoke == 0),
    )
    if max_smoke == 0:
        smoking_years = 0
    family_choice = st.sidebar.radio(
        "Family History of Lung Cancer", options=["No", "Yes"], index=0, horizontal=True
    )
    family_history = family_choice == "Yes"

    risk_result = calculate_patient_risk(
        age=int(age),
        is_smoker=is_smoker,
        smoking_years=int(smoking_years),
        family_history=family_history,
    )

    level = risk_result["risk_level"]
    score = risk_result["risk_score"]
    if level == "High":
        st.sidebar.error(f"🔴 Baseline Risk: **{level}** ({score}/100)")
    elif level == "Medium":
        st.sidebar.warning(f"🟡 Baseline Risk: **{level}** ({score}/100)")
    else:
        st.sidebar.success(f"🟢 Baseline Risk: **{level}** ({score}/100)")

    with st.sidebar.expander("Risk Factors Breakdown"):
        for factor in risk_result["factors"]:
            st.markdown(f"- {factor}")

    patient_info = {
        "patient_id": patient_id.strip() or "PT-1001",
        "age": int(age),
        "is_smoker": is_smoker,
        "smoking_years": int(smoking_years),
        "family_history": family_history,
    }
    return patient_info, risk_result


def load_uploaded_slices(
    uploaded_files: list[Any],
    sample_path: Path | None,
    window_center: float | None,
    window_width: float | None,
) -> tuple[list[Image.Image], list[dict[str, Any]], str]:
    """Load uploaded .jpg/.png/.dcm files (single or multi-slice) or a selected sample test image."""
    if uploaded_files:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            saved_paths: list[Path] = []
            for idx, uf in enumerate(uploaded_files):
                target = tmp_root / f"{idx:03d}_{uf.name}"
                target.write_bytes(uf.getvalue())
                saved_paths.append(target)

            dcm_paths = [p for p in saved_paths if p.suffix.lower() == ".dcm"]
            if len(dcm_paths) > 1:
                slices, metas = load_dicom_series(
                    tmp_root, window_center=window_center, window_width=window_width
                )
                return slices, metas, f"{len(dcm_paths)} DICOM slices"

            slices, metas = load_image_or_dicom(
                saved_paths[0], window_center=window_center, window_width=window_width
            )
            return slices, metas, uploaded_files[0].name

    if sample_path is not None and sample_path.exists():
        slices, metas = load_image_or_dicom(
            sample_path, window_center=window_center, window_width=window_width
        )
        return slices, metas, sample_path.name

    return [], [], ""


def run_single_model_xai(
    model_key: str,
    pil_slice: Image.Image,
    image_name: str,
) -> dict[str, Any]:
    """Run prediction and Grad-CAM, Grad-CAM++, Score-CAM on one PIL slice."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, target_layer, arch = get_cached_model(model_key)
    input_tensor, orig_bgr = preprocess_pil_image(pil_slice)

    pred_idx, pred_label, prob_map = predict(model, input_tensor, classes, device)
    activations, grads = capture_activations_and_grads(
        model=model,
        target_layer=target_layer,
        input_tensor=input_tensor,
        class_idx=pred_idx,
        device=device,
    )

    gradcam = compute_gradcam(activations, grads)
    gradcam_pp = compute_gradcam_pp(activations, grads)
    scorecam, scorecam_label = compute_scorecam(
        model=model,
        target_layer=target_layer,
        input_tensor=input_tensor,
        class_idx=pred_idx,
        device=device,
    )

    panels = [
        ("Grad-CAM", gradcam),
        ("Grad-CAM++", gradcam_pp),
        (scorecam_label, scorecam),
    ]
    overlay_images: list[tuple[str, Image.Image]] = []
    for title, cam in panels:
        panel_bgr = create_overlay_panel(orig_bgr, cam, title, panel_size=320)
        panel_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
        overlay_images.append((title, Image.fromarray(panel_rgb)))

    comparison_bgr = render_comparison_image(
        orig_bgr=orig_bgr,
        panels=panels,
        pred_label=pred_label,
        prob_map=prob_map,
        arch=arch,
        image_name=image_name,
    )
    comparison_pil = Image.fromarray(cv2.cvtColor(comparison_bgr, cv2.COLOR_BGR2RGB))

    return {
        "model_key": model_key,
        "arch": arch,
        "predicted_class": pred_label,
        "confidence": prob_map[pred_label],
        "prob_map": prob_map,
        "overlay_images": overlay_images,
        "comparison_pil": comparison_pil,
    }


def compute_risk_flag(pred_class: str, agree: bool, baseline_risk: str) -> str:
    """Compute a concise triage priority flag for batch CT scans."""
    if pred_class == "Malignant" or baseline_risk == "High":
        return "HIGH PRIORITY"
    if not agree or pred_class == "Benign" or baseline_risk == "Medium":
        return "REVIEW"
    return "ROUTINE"


def render_single_scan_tab(patient_info: dict[str, Any], risk_result: dict[str, Any]) -> None:
    """Render Feature 3, 4, and 8: Single CT / Multi-Slice DICOM + 3-Method XAI + PDF download."""
    st.subheader("🩻 Single CT Scan & 3-Method XAI Viewer")

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.4, 1.1, 1.0])
    with ctrl_col1:
        uploaded_files = st.file_uploader(
            "📤 Upload CT image (.jpg, .png) or DICOM slice(s) (.dcm)",
            type=["jpg", "jpeg", "png", "dcm"],
            accept_multiple_files=True,
        )
    with ctrl_col2:
        model_choice = st.selectbox(
            "Model Selection",
            options=["EfficientNet-B0", "ResNet50", "Compare Both (ResNet50 vs EfficientNet-B0)"],
        )
    with ctrl_col3:
        window_choice = st.selectbox("CT Window (for DICOM)", options=list(CT_WINDOWS.keys()))

    sample_cols = st.columns(4)
    for idx, cls_name in enumerate(("Malignant", "Benign", "Normal")):
        cls_dir = DATA_TEST_DIR / cls_name
        sample_files = sorted(cls_dir.glob("*.jpg")) if cls_dir.is_dir() else []
        if sample_files and sample_cols[idx].button(f"Sample {cls_name} CT", use_container_width=True):
            st.session_state.sample_image_path = sample_files[0]
    if sample_cols[3].button("Clear Sample", use_container_width=True):
        st.session_state.sample_image_path = None

    wc, ww = CT_WINDOWS[window_choice]
    slices, metas, scan_label = load_uploaded_slices(
        uploaded_files=uploaded_files or [],
        sample_path=st.session_state.sample_image_path,
        window_center=wc,
        window_width=ww,
    )

    if not slices:
        st.info("Upload a `.jpg`, `.png`, or `.dcm` file (or click a sample CT button above) to begin.")
        return

    slice_idx = 0
    if len(slices) > 1:
        slice_idx = (
            st.slider(
                f"Multi-Slice DICOM Viewer ({len(slices)} slices)",
                min_value=1,
                max_value=len(slices),
                value=1,
            )
            - 1
        )
        scan_display_name = f"{scan_label} [Slice {slice_idx + 1}/{len(slices)}]"
    else:
        scan_display_name = scan_label

    active_slice = slices[slice_idx]
    active_meta = metas[slice_idx]

    preview_col, meta_col = st.columns([1, 1.4])
    with preview_col:
        st.image(active_slice, caption=f"Input CT: {scan_display_name}", use_container_width=True)
    with meta_col:
        st.markdown("**Patient & Risk Summary**")
        st.write(
            f"Patient: `{patient_info['patient_id']}` | Age: `{patient_info['age']}` | "
            f"Baseline Risk: **{risk_result['risk_level']}** ({risk_result['risk_score']}/100)"
        )
        with st.expander("Image / DICOM Metadata", expanded=(active_meta.get("source_type") == "dicom")):
            st.json(active_meta)

        run_clicked = st.button("🔍 Run Prediction & 3-Method XAI", type="primary", use_container_width=True)

    if run_clicked:
        with st.spinner("Running classification and generating Grad-CAM, Grad-CAM++, Score-CAM..."):
            if model_choice == "Compare Both (ResNet50 vs EfficientNet-B0)":
                eff_res = run_single_model_xai("EfficientNet-B0", active_slice, scan_display_name)
                res_res = run_single_model_xai("ResNet50", active_slice, scan_display_name)
                analysis_bundle = {
                    "mode": "compare",
                    "primary": eff_res,
                    "secondary": res_res,
                    "scan_name": scan_display_name,
                    "ct_image": active_slice,
                    "patient_info": patient_info,
                    "risk_result": risk_result,
                }
                model_logged = "ResNet50 + EfficientNet-B0"
            else:
                primary_res = run_single_model_xai(model_choice, active_slice, scan_display_name)
                analysis_bundle = {
                    "mode": "single",
                    "primary": primary_res,
                    "secondary": None,
                    "scan_name": scan_display_name,
                    "ct_image": active_slice,
                    "patient_info": patient_info,
                    "risk_result": risk_result,
                }
                model_logged = model_choice

            st.session_state.doctor_notes = ""
            st.session_state.latest_analysis = analysis_bundle
            append_history_entry(
                HISTORY_PATH,
                {
                    "clinician": st.session_state.user["name"],
                    "role": st.session_state.user["role"],
                    "patient_id": patient_info["patient_id"],
                    "age": patient_info["age"],
                    "risk_level": risk_result["risk_level"],
                    "risk_score": risk_result["risk_score"],
                    "scan_name": scan_display_name,
                    "model": model_logged,
                    "predicted_class": analysis_bundle["primary"]["predicted_class"],
                    "confidence": round(analysis_bundle["primary"]["confidence"] * 100.0, 2),
                    "notes": st.session_state.doctor_notes.strip(),
                },
            )

    bundle = st.session_state.latest_analysis
    if not bundle:
        return

    st.divider()
    primary = bundle["primary"]
    secondary = bundle["secondary"]

    if bundle["mode"] == "compare" and secondary is not None:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"### EfficientNet-B0: **{primary['predicted_class']}** ({primary['confidence'] * 100:.2f}%)")
            st.bar_chart(pd.Series(primary["prob_map"], name="Probability"))
        with c2:
            st.markdown(f"### ResNet50: **{secondary['predicted_class']}** ({secondary['confidence'] * 100:.2f}%)")
            st.bar_chart(pd.Series(secondary["prob_map"], name="Probability"))

        xai_tab1, xai_tab2 = st.tabs(["EfficientNet-B0 XAI Overlays", "ResNet50 XAI Overlays"])
        with xai_tab1:
            cols = st.columns(3)
            for col, (title, img) in zip(cols, primary["overlay_images"]):
                col.image(img, caption=title, use_container_width=True)
        with xai_tab2:
            cols = st.columns(3)
            for col, (title, img) in zip(cols, secondary["overlay_images"]):
                col.image(img, caption=title, use_container_width=True)
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Model", primary["model_key"])
        m2.metric("Predicted Class", primary["predicted_class"])
        m3.metric("Confidence", f"{primary['confidence'] * 100:.2f}%")
        st.bar_chart(pd.Series(primary["prob_map"], name="Class Probabilities"))

        st.markdown("### 🔥 3-Method Explainable AI (XAI) Overlays")
        cols = st.columns(3)
        for col, (title, img) in zip(cols, primary["overlay_images"]):
            col.image(img, caption=title, use_container_width=True)

    st.divider()
    st.markdown("### 📝 Clinician Notes & One-Click PDF Report")
    can_edit = st.session_state.user["can_edit_notes"]
    default_suggestion = (
        f"AI prototype predicted {primary['predicted_class']} ({primary['confidence'] * 100:.1f}% confidence). "
        f"Baseline patient risk is {risk_result['risk_level']} ({risk_result['risk_score']}/100). "
        "Correlate with radiologist review and clinical history."
    )
    notes_val = st.text_area(
        "Doctor's Notes / Clinical Suggestion",
        value=st.session_state.doctor_notes or default_suggestion,
        height=90,
        disabled=not can_edit,
    )
    if can_edit:
        st.session_state.doctor_notes = notes_val

    pdf_bytes = build_pdf_report(
        clinician_name=st.session_state.user["name"],
        clinician_role=st.session_state.user["role"],
        patient_info=bundle["patient_info"],
        risk_result=bundle["risk_result"],
        scan_name=bundle["scan_name"],
        model_label=primary["model_key"],
        predicted_class=primary["predicted_class"],
        confidence=primary["confidence"],
        prob_map=primary["prob_map"],
        ct_image=bundle["ct_image"],
        xai_image=primary["comparison_pil"],
        doctor_notes=notes_val,
    )
    st.download_button(
        label="📄 Download PDF Report",
        data=pdf_bytes,
        file_name=f"lung_ct_report_{bundle['patient_info']['patient_id']}.pdf",
        mime="application/pdf",
        type="primary",
    )


def render_batch_tab(risk_result: dict[str, Any]) -> None:
    """Render Feature 5: Batch CT upload and ResNet50 vs EfficientNet comparison."""
    st.subheader("📦 Batch CT Upload & Model Comparison")
    batch_uploads = st.file_uploader(
        "📤 Upload multiple CT scans (5-10+ .jpg, .png, or .dcm files)",
        type=["jpg", "jpeg", "png", "dcm"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    use_samples = st.button("🧪 Run Batch Demo on 6 Sample Test Scans (2 per class)")

    if not batch_uploads and not use_samples:
        st.info("Upload multiple CT scans above or click the sample batch button to compare ResNet50 vs EfficientNet-B0.")
        return

    with st.spinner("Running batched ResNet50 and EfficientNet-B0 inference..."):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            staged_paths: list[Path] = []

            if batch_uploads:
                for idx, uf in enumerate(batch_uploads):
                    raw_path = tmp_root / f"{idx:03d}_{uf.name}"
                    raw_path.write_bytes(uf.getvalue())
                    if raw_path.suffix.lower() == ".dcm":
                        slices, _ = load_dicom_file(raw_path)
                        png_path = tmp_root / f"{idx:03d}_{Path(uf.name).stem}.png"
                        slices[0].save(png_path)
                        staged_paths.append(png_path)
                    else:
                        staged_paths.append(raw_path)
            else:
                for cls_name in ("Benign", "Malignant", "Normal"):
                    cls_dir = DATA_TEST_DIR / cls_name
                    if cls_dir.is_dir():
                        staged_paths.extend(sorted(cls_dir.glob("*.jpg"))[:2])

            if not staged_paths:
                st.warning("No valid images found for batch inference.")
                return

            summary = compare_models(staged_paths)

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Model Agreement",
        f"{summary['agreement_count']}/{summary['total_images']} ({summary['agreement_rate'] * 100:.1f}%)",
    )
    c2.metric(
        "ResNet50 Avg Inference",
        f"{summary['resnet50']['avg_inference_ms']:.2f} ms/img",
        delta=f"Conf: {summary['resnet50']['avg_confidence'] * 100:.1f}%",
    )
    c3.metric(
        "EfficientNet-B0 Avg Inference",
        f"{summary['efficientnet_b0']['avg_inference_ms']:.2f} ms/img",
        delta=f"Conf: {summary['efficientnet_b0']['avg_confidence'] * 100:.1f}%",
    )

    rows = []
    for item in summary["per_image"]:
        flag = compute_risk_flag(
            pred_class=item["efficientnet_pred"],
            agree=item["agree"],
            baseline_risk=risk_result["risk_level"],
        )
        rows.append(
            {
                "Scan": item["image"],
                "ResNet50 Pred": item["resnet50_pred"],
                "ResNet50 Conf (%)": round(item["resnet50_conf"] * 100, 2),
                "EfficientNet Pred": item["efficientnet_pred"],
                "EfficientNet Conf (%)": round(item["efficientnet_conf"] * 100, 2),
                "Agree": "Yes" if item["agree"] else "No",
                "Risk Flag": flag,
            }
        )

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "⬇️ Download Batch Summary CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="batch_ct_comparison.csv",
        mime="text/csv",
    )


def render_history_tab() -> None:
    """Render Feature 6: Doctor Dashboard & Scan History."""
    st.subheader("📚 Doctor Dashboard & Scan History")
    entries = load_history(HISTORY_PATH)
    if not entries:
        st.info("No scans have been logged yet. Run a scan in the Single CT + XAI tab to record history.")
        return

    df = pd.DataFrame(entries)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Analyzed Scans", len(df))
    m2.metric("Malignant Predictions", int((df["predicted_class"] == "Malignant").sum()))
    m3.metric("High-Risk Patients", int((df["risk_level"] == "High").sum()))
    m4.metric("Unique Patients", int(df["patient_id"].nunique()))

    f1, f2 = st.columns(2)
    class_filter = f1.multiselect(
        "Filter by Predicted Class",
        options=sorted(df["predicted_class"].unique().tolist()),
        default=sorted(df["predicted_class"].unique().tolist()),
    )
    risk_filter = f2.multiselect(
        "Filter by Patient Risk Level",
        options=sorted(df["risk_level"].unique().tolist()),
        default=sorted(df["risk_level"].unique().tolist()),
    )
    filtered = df[df["predicted_class"].isin(class_filter) & df["risk_level"].isin(risk_filter)]
    st.dataframe(filtered, use_container_width=True)

    btn1, btn2 = st.columns([1, 4])
    btn1.download_button(
        "⬇️ Export History CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="scan_history.csv",
        mime="text/csv",
    )
    if btn2.button("🗑️ Clear Saved History"):
        clear_history(HISTORY_PATH)
        st.rerun()


def render_chatbot_tab(patient_info: dict[str, Any], risk_result: dict[str, Any]) -> None:
    """Render Feature 7: Patient Risk summary + Multilingual Report Chatbot (EN/KN/HI)."""
    st.subheader("💬 Patient Risk Summary & Multilingual Q&A (English / ಕನ್ನಡ / हिन्दी)")
    r1, r2, r3 = st.columns(3)
    r1.metric("Patient ID", patient_info["patient_id"])
    r2.metric("Baseline Risk Level", risk_result["risk_level"])
    r3.metric("Baseline Risk Score", f"{risk_result['risk_score']}/100")
    st.caption(f"Contributing factors: {risk_result['factors_summary']} (adjust inputs in the sidebar)")
    st.divider()

    language = st.selectbox("🌐 Select Language", options=list(SUPPORTED_LANGUAGES))
    st.warning(f"⚠️ {DISCLAIMERS[language]}")

    bundle = st.session_state.latest_analysis
    scan_context = None
    if bundle:
        scan_context = {
            "scan_name": bundle["scan_name"],
            "model_label": bundle["primary"]["model_key"],
            "predicted_class": bundle["primary"]["predicted_class"],
            "confidence": bundle["primary"]["confidence"],
            "risk_level": bundle["risk_result"]["risk_level"],
            "risk_score": bundle["risk_result"]["risk_score"],
        }

    st.caption("Quick Questions:")
    q_cols = st.columns(2)
    chosen_prompt: str | None = None
    for idx, prompt_text in enumerate(QUICK_PROMPTS[language]):
        if q_cols[idx % 2].button(prompt_text, key=f"quick_q_{language}_{idx}", use_container_width=True):
            chosen_prompt = prompt_text

    user_prompt = st.chat_input("Ask about scan results, Normal/Benign/Malignant, subtypes, or XAI heatmaps...")
    prompt = chosen_prompt or user_prompt

    if prompt:
        reply = answer_question(prompt, language=language, scan_context=scan_context)
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def main() -> None:
    """Main Streamlit entrypoint."""
    st.set_page_config(
        page_title="Lung Cancer Detection Using Grad-CAM",
        page_icon="🫁",
        layout="wide",
    )
    init_session_state()

    if st.session_state.user is None:
        render_login_screen()
        return

    patient_info, risk_result = render_sidebar_profile_and_risk()

    st.title("🫁 Lung Cancer Detection Using Grad-CAM")
    st.caption(
        "⚠️ Educational & Research Prototype — Combines ResNet50 / EfficientNet-B0, Grad-CAM / "
        "Grad-CAM++ / Score-CAM, DICOM windowing, and baseline risk scoring. Not for clinical diagnosis."
    )

    tab_order_by_portal = {
        "clinician": [
            "🩻 Single CT + XAI & DICOM",
            "📚 Doctor Dashboard & History",
            "📦 Batch CT Upload",
            "💬 Patient Risk & Multilingual Q&A",
        ],
        "patient_qa": [
            "💬 Patient Risk & Multilingual Q&A",
            "🩻 Single CT + XAI & DICOM",
            "📚 Doctor Dashboard & History",
            "📦 Batch CT Upload",
        ],
        "model_batch": [
            "📦 Batch CT Upload",
            "🩻 Single CT + XAI & DICOM",
            "📚 Doctor Dashboard & History",
            "💬 Patient Risk & Multilingual Q&A",
        ],
    }
    ordered_labels = tab_order_by_portal.get(
        st.session_state.active_portal, tab_order_by_portal["clinician"]
    )
    tab_objects = st.tabs(ordered_labels)
    tab_map = dict(zip(ordered_labels, tab_objects))

    with tab_map["🩻 Single CT + XAI & DICOM"]:
        render_single_scan_tab(patient_info, risk_result)
    with tab_map["📦 Batch CT Upload"]:
        render_batch_tab(risk_result)
    with tab_map["📚 Doctor Dashboard & History"]:
        render_history_tab()
    with tab_map["💬 Patient Risk & Multilingual Q&A"]:
        render_chatbot_tab(patient_info, risk_result)


if __name__ == "__main__":
    main()
