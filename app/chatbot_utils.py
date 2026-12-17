"""Multilingual report assistant supporting English, Kannada, and Hindi."""

from __future__ import annotations

from typing import Any

SUPPORTED_LANGUAGES = ("English", "Kannada (ಕನ್ನಡ)", "Hindi (हिन्दी)")

DISCLAIMERS = {
    "English": (
        "Educational Research Prototype Disclaimer: This AI assistant and CT analysis tool are "
        "designed strictly for research and educational demonstration. Predictions and heatmaps "
        "are not a clinical diagnosis—always consult a qualified pulmonologist or radiologist."
    ),
    "Kannada (ಕನ್ನಡ)": (
        "ಶೈಕ್ಷಣಿಕ ಸಂಶೋಧನಾ ಹಕ್ಕುತ್ಯಾಗ: ಈ AI ಸಹಾಯಕ ಮತ್ತು CT ವಿಶ್ಲೇಷಣಾ ಸಾಧನವು ಕೇವಲ ಸಂಶೋಧನೆ ಮತ್ತು "
        "ಶೈಕ್ಷಣಿಕ ಉದ್ದೇಶಗಳಿಗಾಗಿ ಮಾತ್ರ. ಇದರ ಫಲಿತಾಂಶಗಳು ವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯವಲ್ಲ—ದಯವಿಟ್ಟು ಅರ್ಹ "
        "ವೈದ್ಯರು ಅಥವಾ ರೇಡಿಯಾಲಜಿಸ್ಟ್ ಅವರನ್ನು ಸಂಪರ್ಕಿಸಿ."
    ),
    "Hindi (हिन्दी)": (
        "शैक्षणिक अनुसंधान अस्वीकरण: यह AI सहायक और CT विश्लेषण उपकरण केवल शोध और शैक्षणिक "
        "प्रदर्शन के लिए है। इसके परिणाम चिकित्सीय निदान नहीं हैं—कृपया हमेशा योग्य चिकित्सक या "
        "रेडियोलॉजिस्ट से परामर्श लें।"
    ),
}

QUICK_PROMPTS = {
    "English": [
        "Explain my current scan result and risk level",
        "What do Normal, Benign, and Malignant mean?",
        "What are the main lung cancer subtypes?",
        "How do Grad-CAM, Grad-CAM++, and Score-CAM heatmaps work?",
    ],
    "Kannada (ಕನ್ನಡ)": [
        "ನನ್ನ ಪ್ರಸ್ತುತ ಸ್ಕ್ಯಾನ್ ಫಲಿತಾಂಶವನ್ನು ವಿವರಿಸಿ",
        "Normal, Benign ಮತ್ತು Malignant ಎಂದರೇನು?",
        "ಶ್ವಾಸಕೋಶದ ಕ್ಯಾನ್ಸರ್ ಉಪವಿಧಗಳು ಯಾವುವು?",
        "Grad-CAM ಹೀಟ್‌ಮ್ಯಾಪ್ ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ?",
    ],
    "Hindi (हिन्दी)": [
        "मेरे वर्तमान स्कैन परिणाम को समझाएं",
        "Normal, Benign और Malignant का क्या अर्थ है?",
        "फेफड़ों के कैंसर के मुख्य उपप्रकार क्या हैं?",
        "Grad-CAM हीटमैप कैसे काम करते हैं?",
    ],
}


def _format_current_scan_english(ctx: dict[str, Any] | None) -> str:
    if not ctx:
        return (
            "No CT scan has been analyzed in this session yet. Upload a `.jpg`/`.png` or `.dcm` scan "
            "in the **Single CT + XAI** tab to get scan-specific explanations."
        )
    return (
        f"**Current Scan Summary (`{ctx.get('scan_name', 'CT Scan')}`):**\n"
        f"- **Model:** `{ctx.get('model_label', 'N/A')}`\n"
        f"- **Predicted Class:** **{ctx.get('predicted_class', 'N/A')}** "
        f"({ctx.get('confidence', 0.0) * 100:.2f}% confidence)\n"
        f"- **Patient Baseline Risk:** **{ctx.get('risk_level', 'N/A')}** "
        f"(Score: {ctx.get('risk_score', 'N/A')}/100)\n"
        f"- **Next Step:** Review the highlighted lung regions in the XAI overlays alongside clinical history."
    )


def _format_current_scan_kannada(ctx: dict[str, Any] | None) -> str:
    if not ctx:
        return (
            "ಈ ಸೆಷನ್‌ನಲ್ಲಿ ಇನ್ನೂ ಯಾವುದೇ CT ಸ್ಕ್ಯಾನ್ ವಿಶ್ಲೇಷಿಸಲಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು **Single CT + XAI** ಟ್ಯಾಬ್‌ನಲ್ಲಿ "
            "ಸ್ಕ್ಯಾನ್ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ."
        )
    return (
        f"**ಪ್ರಸ್ತುತ ಸ್ಕ್ಯಾನ್ ಸಾರಾಂಶ (`{ctx.get('scan_name', 'CT Scan')}`):**\n"
        f"- **ಮಾದರಿ (Model):** `{ctx.get('model_label', 'N/A')}`\n"
        f"- **ಅಂದಾಜು ವರ್ಗ:** **{ctx.get('predicted_class', 'N/A')}** "
        f"({ctx.get('confidence', 0.0) * 100:.2f}% ವಿಶ್ವಾಸಾರ್ಹತೆ)\n"
        f"- **ರೋಗಿಯ ಅಪಾಯ ಮಟ್ಟ:** **{ctx.get('risk_level', 'N/A')}** "
        f"(ಅಂಕ: {ctx.get('risk_score', 'N/A')}/100)\n"
        f"- **ಸಲಹೆ:** ಹೀಟ್‌ಮ್ಯಾಪ್‌ನಲ್ಲಿ ಹೈಲೈಟ್ ಆದ ಶ್ವಾಸಕೋಶದ ಭಾಗಗಳನ್ನು ವೈದ್ಯರೊಂದಿಗೆ ಪರಿಶೀಲಿಸಿ."
    )


def _format_current_scan_hindi(ctx: dict[str, Any] | None) -> str:
    if not ctx:
        return (
            "इस सत्र में अभी तक कोई CT स्कैन विश्लेषित नहीं किया गया है। कृपया **Single CT + XAI** टैब में "
            "एक स्कैन अपलोड करें।"
        )
    return (
        f"**वर्तमान स्कैन सारांश (`{ctx.get('scan_name', 'CT Scan')}`):**\n"
        f"- **मॉडल:** `{ctx.get('model_label', 'N/A')}`\n"
        f"- **अनुमानित वर्ग:** **{ctx.get('predicted_class', 'N/A')}** "
        f"({ctx.get('confidence', 0.0) * 100:.2f}% विश्वास)\n"
        f"- **रोगी का बेसलाइन जोखिम:** **{ctx.get('risk_level', 'N/A')}** "
        f"(स्कोर: {ctx.get('risk_score', 'N/A')}/100)\n"
        f"- **सुझाव:** XAI हीटमैप में दिखाए गए फेफड़ों के क्षेत्रों को चिकित्सकीय इतिहास के साथ देखें।"
    )


def answer_question(
    question: str,
    language: str,
    scan_context: dict[str, Any] | None = None,
) -> str:
    """Return an educational explanation in English, Kannada, or Hindi."""
    q = question.lower()
    is_scan_q = any(
        kw in q
        for kw in (
            "result",
            "current",
            "my scan",
            "score",
            "risk",
            "prediction",
            "ಪ್ರಸ್ತುತ",
            "ಫಲಿತಾಂಶ",
            "ಸ್ಕ್ಯಾನ್",
            "वर्तमान",
            "परिणाम",
            "स्कैन",
        )
    )
    is_class_q = any(
        kw in q
        for kw in (
            "normal",
            "benign",
            "malignant",
            "mean",
            "class",
            "ಎಂದರೇನು",
            "सामान्य",
            "अर्थ",
        )
    )
    is_subtype_q = any(
        kw in q
        for kw in (
            "subtype",
            "adenocarcinoma",
            "squamous",
            "small cell",
            "nsclc",
            "sclc",
            "ಉಪವಿಧ",
            "उपप्रकार",
            "प्रकार",
        )
    )
    is_xai_q = any(
        kw in q
        for kw in (
            "grad-cam",
            "gradcam",
            "score-cam",
            "heatmap",
            "overlay",
            "xai",
            "red",
            "ಹೀಟ್",
            "हीटमैप",
        )
    )

    if language == "Kannada (ಕನ್ನಡ)":
        parts: list[str] = []
        if is_scan_q:
            parts.append(_format_current_scan_kannada(scan_context))
        if is_class_q:
            parts.append(
                "**ವರ್ಗಗಳ ಅರ್ಥ:**\n"
                "- **Normal (ಸಾಮಾನ್ಯ):** ಶ್ವಾಸಕೋಶದ CT ಸ್ಕ್ಯಾನ್‌ನಲ್ಲಿ ಅನುಮಾನಾಸ್ಪದ ಗಡ್ಡೆ ಅಥವಾ ಅಸಾಮಾನ್ಯ ಬದಲಾವಣೆ ಕಾಣಿಸದಿರುವುದು.\n"
                "- **Benign (ಸೌಮ್ಯ/ಕ್ಯಾನ್ಸರ್ ರಹಿತ):** ಕ್ಯಾನ್ಸರ್ ಅಲ್ಲದ ಗಡ್ಡೆ ಅಥವಾ ಉರಿಯೂತದಂತಹ ಬದಲಾವಣೆ; ವೈದ್ಯಕೀಯ ಮೇಲ್ವಿಚಾರಣೆ ಅಗತ್ಯವಿರಬಹುದು.\n"
                "- **Malignant (ಮಾರಕ/ಕ್ಯಾನ್ಸರ್ ಸಾಧ್ಯತೆ):** ಕ್ಯಾನ್ಸರ್ ಲಕ್ಷಣಗಳನ್ನು ಸೂಚಿಸುವ ಅಸಾಮಾನ್ಯ ಗಡ್ಡೆ; ಬಯಾಪ್ಸಿ ಮತ್ತು ತಜ್ಞರ ಪರೀಕ್ಷೆ ಅಗತ್ಯ."
            )
        if is_subtype_q:
            parts.append(
                "**ಶ್ವಾಸಕೋಶದ ಕ್ಯಾನ್ಸರ್ ಮುಖ್ಯ ಉಪವಿಧಗಳು:**\n"
                "1. **NSCLC (Non-Small Cell Lung Cancer, ~85%):** Adenocarcinoma, Squamous Cell Carcinoma, ಮತ್ತು Large Cell Carcinoma.\n"
                "2. **SCLC (Small Cell Lung Cancer, ~15%):** ವೇಗವಾಗಿ ಬೆಳೆಯುವ ಉಪವಿಧ.\n"
                "*ಗಮನಿಸಿ: ಈ CT ಮಾದರಿಯು ಕೇವಲ Normal / Benign / Malignant ವರ್ಗೀಕರಣ ಮಾಡುತ್ತದೆ; ನಿಖರ ಉಪವಿಧವನ್ನು ಬಯಾಪ್ಸಿಯಿಂದ ಮಾತ್ರ ನಿರ್ಧರಿಸಬಹುದು.*"
            )
        if is_xai_q:
            parts.append(
                "**XAI ಹೀಟ್‌ಮ್ಯಾಪ್‌ಗಳ ಅರ್ಥ (Grad-CAM, Grad-CAM++, Score-CAM):**\n"
                "- **ಕೆಂಪು / ಹಳದಿ ಬಣ್ಣ:** ಮಾದರಿಯು ನಿರ್ಧಾರ ತೆಗೆದುಕೊಳ್ಳಲು ಹೆಚ್ಚು ಗಮನಿಸಿದ CT ಭಾಗಗಳು.\n"
                "- **ನೀಲಿ ಬಣ್ಣ:** ಕಡಿಮೆ ಪ್ರಭಾವ ಬೀರಿದ ಭಾಗಗಳು.\n"
                "- **Grad-CAM / Grad-CAM++:** ಗ್ರೇಡಿಯಂಟ್ ಆಧಾರಿತ ದೃಶ್ಯ ವಿವರಣೆ.\n"
                "- **Score-CAM:** ಮಾಸ್ಕಿಂಗ್ ಆಧಾರಿತ, ಗ್ರೇಡಿಯಂಟ್ ರಹಿತ ವಿವರಣೆ."
            )
        if not parts:
            parts.append(
                _format_current_scan_kannada(scan_context)
                + "\n\nನೀವು ಸ್ಕ್ಯಾನ್ ಫಲಿತಾಂಶ, `Normal`/`Benign`/`Malignant`, ಕ್ಯಾನ್ಸರ್ ಉಪವಿಧಗಳು ಅಥವಾ `Grad-CAM` ಹೀಟ್‌ಮ್ಯಾಪ್‌ಗಳ ಬಗ್ಗೆ ಕೇಳಬಹುದು."
            )
        return "\n\n".join(parts) + f"\n\n> *{DISCLAIMERS[language]}*"

    if language == "Hindi (हिन्दी)":
        parts = []
        if is_scan_q:
            parts.append(_format_current_scan_hindi(scan_context))
        if is_class_q:
            parts.append(
                "**वर्गों का अर्थ:**\n"
                "- **Normal (सामान्य):** CT स्कैन में कोई संदिग्ध गांठ या असामान्यता नहीं दिखी।\n"
                "- **Benign (सौम्य / गैर-कैंसर):** गैर-कैंसर गांठ या सूजन जैसा बदलाव; डॉक्टर की निगरानी आवश्यक हो सकती है।\n"
                "- **Malignant (घातक / कैंसर संभावित):** कैंसर के संकेत वाली असामान्य गांठ; पुष्टि के लिए बायोप्सी और विशेषज्ञ जांच आवश्यक है।"
            )
        if is_subtype_q:
            parts.append(
                "**फेफड़ों के कैंसर के मुख्य उपप्रकार:**\n"
                "1. **NSCLC (नॉन-स्मॉल सेल लंग कैंसर, ~85%):** Adenocarcinoma, Squamous Cell Carcinoma, और Large Cell Carcinoma।\n"
                "2. **SCLC (स्मॉल सेल लंग कैंसर, ~15%):** तेजी से बढ़ने वाला उपप्रकार।\n"
                "*नोट: यह CT मॉडल केवल Normal / Benign / Malignant बताता है; सटीक उपप्रकार केवल बायोप्सी से तय होता है।*"
            )
        if is_xai_q:
            parts.append(
                "**XAI हीटमैप (Grad-CAM, Grad-CAM++, Score-CAM):**\n"
                "- **लाल / पीला रंग:** वे CT हिस्से जिन पर मॉडल ने निर्णय लेते समय सबसे अधिक ध्यान दिया।\n"
                "- **नीला रंग:** कम प्रभाव वाले क्षेत्र।\n"
                "- **Grad-CAM / Grad-CAM++:** ग्रेडिएंट आधारित विज़ुअल व्याख्या।\n"
                "- **Score-CAM:** मास्किंग आधारित, ग्रेडिएंट-मुक्त व्याख्या।"
            )
        if not parts:
            parts.append(
                _format_current_scan_hindi(scan_context)
                + "\n\nआप स्कैन परिणाम, `Normal`/`Benign`/`Malignant`, कैंसर के उपप्रकार या `Grad-CAM` हीटमैप के बारे में पूछ सकते हैं।"
            )
        return "\n\n".join(parts) + f"\n\n> *{DISCLAIMERS[language]}*"

    # English default
    parts = []
    if is_scan_q:
        parts.append(_format_current_scan_english(scan_context))
    if is_class_q:
        parts.append(
            "**Scan Class Definitions:**\n"
            "- **Normal:** No suspicious pulmonary nodule or mass detected in the CT slice.\n"
            "- **Benign:** Non-cancerous abnormality (such as a benign granuloma or hamartoma); clinical follow-up may still be advised.\n"
            "- **Malignant:** Features suspicious for lung cancer; requires specialist evaluation and tissue biopsy for definitive diagnosis."
        )
    if is_subtype_q:
        parts.append(
            "**Major Lung Cancer Subtypes:**\n"
            "1. **Non-Small Cell Lung Cancer (NSCLC, ~85%):** Includes *Adenocarcinoma* (often peripheral), "
            "*Squamous Cell Carcinoma* (often central), and *Large Cell Carcinoma*.\n"
            "2. **Small Cell Lung Cancer (SCLC, ~15%):** Fast-growing neuroendocrine subtype strongly associated with smoking.\n"
            "*Note: Our CT model classifies Normal / Benign / Malignant only—histologic subtyping requires pathology/biopsy.*"
        )
    if is_xai_q:
        parts.append(
            "**Understanding the 3 XAI Heatmaps:**\n"
            "- **Red / Yellow zones:** Regions that contributed most strongly to the predicted class.\n"
            "- **Blue zones:** Regions with minimal influence on the prediction.\n"
            "- **Grad-CAM:** Uses average feature-map gradients for fast coarse localization.\n"
            "- **Grad-CAM++:** Uses higher-order gradient weighting for sharper multi-region focus.\n"
            "- **Score-CAM:** Masks activation channels directly without gradients to verify feature importance."
        )
    if not parts:
        parts.append(
            _format_current_scan_english(scan_context)
            + "\n\nAsk about your current scan result, `Normal`/`Benign`/`Malignant`, lung cancer subtypes, or `Grad-CAM`/`Grad-CAM++`/`Score-CAM` heatmaps."
        )

    return "\n\n".join(parts) + f"\n\n> *{DISCLAIMERS['English']}*"
