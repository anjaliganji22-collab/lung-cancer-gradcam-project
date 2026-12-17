# Lung Cancer Detection Using Grad-CAM

An educational and research prototype for lung CT classification (`Normal`, `Benign`, `Malignant`) using **ResNet50** and **EfficientNet-B0**, 3-method Explainable AI (**Grad-CAM**, **Grad-CAM++**, **Score-CAM**), DICOM CT windowing, clinical baseline risk scoring, and a Streamlit clinician/research workspace.

> **Disclaimer:** Strictly for academic and research demonstration. Not a clinical diagnosis.

## Project Structure

- `src/prepare_data.py` — Prepares stratified 70% / 15% / 15% train/val/test splits from the extracted IQ-OTH/NCCD dataset.
- `src/train_resnet50.py` — Trains a pretrained ResNet50 classifier and saves the best checkpoint to `models/resnet50_lung.pth`.
- `src/train_efficientnet.py` — Trains a pretrained EfficientNet-B0 classifier, saves `models/efficientnet_lung.pth`, and reports per-class accuracy & average inference time.
- `src/xai.py` — Runs prediction and generates side-by-side Grad-CAM, Grad-CAM++, and Score-CAM overlays (`outputs/xai_sample.png`).
- `src/risk_calc.py` — Computes baseline patient risk (`Low`, `Medium`, `High`) from age, smoking history, and family history.
- `src/dicom_utils.py` — Loads single `.dcm` files, sorted multi-slice DICOM series with CT windowing, and `.jpg`/`.png` fallback images.
- `src/batch_compare.py` — Benchmarks ResNet50 vs. EfficientNet-B0 across batches of CT scans.
- `app/app.py` — Streamlit web application combining clinician login, single CT + 3-method XAI, multi-slice DICOM viewer, batch upload, scan history dashboard, multilingual Q&A (English / Kannada / Hindi), and one-click PDF reports.

## Quick Start

```bash
pip install -r requirements.txt
python src/prepare_data.py
python src/train_resnet50.py --epochs 5
python src/train_efficientnet.py --epochs 5
python src/xai.py
streamlit run app/app.py
```
