import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# LOAD MODEL
@st.cache_resource
def load_model():
    model = joblib.load("model_svm_glcm.pkl")
    le = joblib.load("label_encoder.pkl")
    return model, le

model, le = load_model()

# PREPROCESSING & GLCM
def crop_to_content(img, padding=5):
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(th)
    if coords is None: return img
    x, y, w, h = cv2.boundingRect(coords)
    x0, y0 = max(0, x - padding), max(0, y - padding)
    x1, y1 = min(img.shape[1], x + w + padding), min(img.shape[0], y + h + padding)
    return img[y0:y1, x0:x1]

def preprocess_glcm(img, max_size=(512, 128)):
    img = crop_to_content(img, padding=5)
    h, w = img.shape
    mw, mh = max_size
    s = min(mw / w, mh / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

def extract_glcm(img_gray):
    GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    q = (img_gray // (256 // 32)).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1, 2, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=32, symmetric=True, normed=True)
    return np.concatenate([graycoprops(glcm, p).ravel() for p in GLCM_PROPS])

# UI STREAMLIT
st.set_page_config(page_title="Writer Identification", page_icon="", layout="centered")
st.title("WRITTER IDENTIFICATION")
st.write("Used **SVM + GLCM**")

uploaded_file = st.file_uploader("Choose the Image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    col1, col2 = st.columns(2)
    col1, col2 = st.columns(2)
    with col1:
        st.image(img_bgr, caption="Uploaded Image", channels="BGR", width="stretch")
    
    with col2:
        if st.button("Identify", use_container_width=True):
            with st.spinner("Extracting GLCM & Predicting..."):
                img_prep = preprocess_glcm(img_gray)
                fitur = extract_glcm(img_prep).reshape(1, -1)
                
                proba = model.predict_proba(fitur)[0]
                
                top3_idx = np.argsort(proba)[-3:][::-1]
                top3_labels = le.inverse_transform(top3_idx)
                top3_probas = proba[top3_idx]
                
                st.success("Identified! (Top 3 Predictions)")
                
                for i in range(3):
                    st.markdown(f"**Rank {i+1}: {top3_labels[i]}**")
                    st.progress(float(top3_probas[i]))
                    st.write(f"Confidence: **{top3_probas[i]*100:.2f}%**")
                    if i < 2: st.divider()