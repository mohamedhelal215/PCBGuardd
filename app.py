import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st

from src.features.edge_features import edge_maps
from src.pipeline.main_pipeline import inspect
from src.preprocessing.dataset_loader import DeepPCBDataset
from src.preprocessing.enhancement import METHODS

ROOT = Path(__file__).parent
MODELS = {
    "Random Forest": "pcb_rf_model.joblib",
    "Random Forest + edge": "pcb_rf_v2_model.joblib",
    "SVM": "pcb_svm_model.joblib",
    "XGBoost": "pcb_xgb_model.joblib",
}
available = {name: ROOT / "models" / file for name, file in MODELS.items()
             if (ROOT / "models" / file).exists()}
# The model chosen by cross-validation is listed first, so it is the default.
best_file = ROOT / "models" / "best.txt"
if best_file.exists():
    best = {"RandomForest": "Random Forest + edge"}.get(best_file.read_text(), best_file.read_text())
    available = dict(sorted(available.items(), key=lambda item: item[0] != best))

st.set_page_config(page_title="PCBGuard", layout="wide")
st.title("PCBGuard — PCB Defect Inspection")


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def read_upload(file):
    return cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)


if not available:
    st.error("Model not found. Train it first (see README).")
    st.stop()

with st.sidebar:
    mode = st.radio("Source", ["Upload Pair", "DeepPCB Dataset"])
    min_area = st.slider("Min defect area (px)", 1, 500, 15)
    model_name = st.selectbox("Model", list(available))
    method = st.selectbox("Enhancement", METHODS)

template = test = None
image_id = "uploaded"

if mode == "Upload Pair":
    c1, c2 = st.columns(2)
    tpl = c1.file_uploader("Template image", type=["png", "jpg", "jpeg", "bmp"])
    tst = c2.file_uploader("Test image", type=["png", "jpg", "jpeg", "bmp"])
    if tpl and tst:
        template, test, image_id = read_upload(tpl), read_upload(tst), Path(tst.name).stem
else:
    try:
        dataset = DeepPCBDataset(ROOT / "Dataset" / "raw" / "PCBData")
        records = {r["image_id"]: r for r in dataset.load_split("test")}
        image_id = st.selectbox("Test-split image", list(records))
        sample = dataset.load_sample(records[image_id])
        template, test = sample["template"], sample["test"]
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))

if template is not None and test is not None:
    if template.shape != test.shape:
        st.error("Template and test images must have the same size.")
        st.stop()

    result = inspect(template, test, load_model(available[model_name]), image_id,
                     min_area, method=method)
    st.metric("Defects", len(result["defects"]))

    c1, c2, c3 = st.columns(3)
    c1.image(template, channels="BGR", caption="Template")
    c2.image(test, channels="BGR", caption="Test")
    c3.image(result["output"], channels="BGR", caption="Result")
    c1.image(result["difference"], caption="Difference")
    c2.image(result["mask"], caption="Mask")

    magnitude, canny = edge_maps(cv2.cvtColor(test, cv2.COLOR_BGR2GRAY))
    with st.expander("Edge detection (test image)"):
        e1, e2 = st.columns(2)
        e1.image(cv2.convertScaleAbs(magnitude), caption="Sobel")
        e2.image(canny, caption="Canny")

    if result["defects"]:
        keys = ["class", "confidence", "x1", "y1", "x2", "y2", "area"]
        st.dataframe([{k: d[k] for k in keys} for d in result["defects"]])

    st.download_button(
        "Export JSON report",
        json.dumps({"image_id": image_id, "defects": result["defects"]}, indent=2),
        file_name=f"{image_id}_report.json", mime="application/json")
