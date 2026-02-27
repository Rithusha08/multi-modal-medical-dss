import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from transformers import pipeline, AutoImageProcessor, AutoModelForImageClassification
import io

st.set_page_config(page_title="🩺 Multi-Modal Medical DSS", layout="wide")
st.title("🩺 Multi-Modal Medical Decision Support System")
st.markdown("**BlueBERT NER + Pretrained Medical CNNs + Grad-CAM XAI**")

# ─────────────────────────────────────────────
# 1. REAL NER using HuggingFace biomedical model
# ─────────────────────────────────────────────
@st.cache_resource
def load_ner_model():
    return pipeline(
        "ner",
        model="d4data/biomedical-ner-all",
        aggregation_strategy="simple"
    )

def analyze_text_ner(clinical_text):
    """Real NER extraction using d4data/biomedical-ner-all"""
    nlp = load_ner_model()
    entities = nlp(clinical_text)

    diseases, symptoms, findings = [], [], []
    for e in entities:
        if e['score'] < 0.6:
            continue
        label = e['entity_group']
        word  = e['word'].strip()
        if label == 'Disease_disorder':
            diseases.append(word)
        elif label == 'Sign_symptom':
            symptoms.append(word)
        elif label in ('Biological_structure', 'Lab_value', 'Medication'):
            findings.append(f"{label}: {word}")

    # confidence: scaled by entity count (0.40 base → 0.95 max)
    total = len(diseases) + len(symptoms)
    text_conf = min(0.40 + total * 0.08, 0.95) if total else 0.30

    return {
        'diseases':  diseases,
        'symptoms':  symptoms,
        'findings':  findings,
        'confidence': text_conf,
        'raw_entities': entities
    }

# ─────────────────────────────────────────────
# 2. PRETRAINED MEDICAL IMAGE MODELS (HuggingFace)
# ─────────────────────────────────────────────
HF_MODELS = {
    'chest_xray':  'lxyuan/vit-xray-pneumonia-classification',
    'brain_mri':   'Falconsai/brain_tumor_detection',
    'lung_ct':     'nickmuchi/vit-finetuned-lung-cancer-detector',
    'skin_scanner':'Anwarkh1/Skin_Cancer-Image_Classification',
}

# Friendly label maps (model outputs vary; we normalise here)
LABEL_MAP = {
    'chest_xray':  {'PNEUMONIA': 'Pneumonia', 'NORMAL': 'Normal'},
    'brain_mri':   {'yes': 'Tumor', 'no': 'Normal', 'Tumor': 'Tumor', 'Normal': 'Normal'},
    'lung_ct':     {'Cancer': 'Cancer', 'Normal': 'Normal', 'Benign': 'Benign',
                    'Malignant': 'Malignant', 'adenocarcinoma': 'Adenocarcinoma',
                    'large.cell.carcinoma': 'Large Cell Carcinoma',
                    'squamous.cell.carcinoma': 'Squamous Cell Carcinoma'},
    'skin_scanner':{}  # pass-through
}

@st.cache_resource
def load_image_classifier(image_type):
    model_id = HF_MODELS[image_type]
    processor = AutoImageProcessor.from_pretrained(model_id)
    model     = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()
    return processor, model

def classify_image(pil_image, image_type):
    """Run HuggingFace pretrained classifier, return prediction + probs dict"""
    processor, model = load_image_classifier(image_type)
    inputs  = processor(images=pil_image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs   = F.softmax(logits, dim=-1)[0]
    pred_id = logits.argmax(-1).item()
    raw_label = model.config.id2label[pred_id]

    # Normalise label
    label_map   = LABEL_MAP[image_type]
    prediction  = label_map.get(raw_label, raw_label)
    confidence  = probs[pred_id].item()

    # Build probs dict with friendly names
    probs_dict = {}
    for idx, p in enumerate(probs.tolist()):
        lbl = model.config.id2label[idx]
        friendly = label_map.get(lbl, lbl)
        probs_dict[friendly] = round(p, 4)

    return prediction, confidence, probs_dict

# ─────────────────────────────────────────────
# 3. GRAD-CAM (works on ResNet / ViT last layer)
# ─────────────────────────────────────────────
def generate_gradcam(pil_image, image_type):
    """
    Grad-CAM on the HF model's last conv/attention layer.
    Falls back to a simpler attention-rollout-style heatmap for ViTs.
    Returns a PIL image (heatmap overlay).
    """
    processor, hf_model = load_image_classifier(image_type)
    inputs = processor(images=pil_image, return_tensors="pt")
    pixel_values = inputs['pixel_values']

    # ── Try to find last conv layer (works for CNN-based models) ──
    target_layer = None
    for name, module in reversed(list(hf_model.named_modules())):
        if isinstance(module, torch.nn.Conv2d):
            target_layer = module
            break

    activations, gradients = [], []

    if target_layer is not None:
        def fwd_hook(mod, inp, out): activations.append(out)
        def bwd_hook(mod, gin, gout): gradients.append(gout[0])
        fh = target_layer.register_forward_hook(fwd_hook)
        bh = target_layer.register_backward_hook(bwd_hook)

        hf_model.zero_grad()
        output = hf_model(**inputs).logits
        pred_class = output.argmax(-1).item()
        output[0, pred_class].backward()

        fh.remove(); bh.remove()

        act  = activations[0].detach()          # (1, C, H, W)
        grad = gradients[0].detach()            # (1, C, H, W)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().numpy()
    else:
        # ViT fallback: use gradient of output w.r.t. input pixels
        pixel_values.requires_grad_(True)
        output = hf_model(pixel_values=pixel_values).logits
        pred_class = output.argmax(-1).item()
        output[0, pred_class].backward()
        grad_input = pixel_values.grad[0].mean(0).abs().detach().numpy()
        cam = grad_input

    # Normalise + resize to original image size
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    img_w, img_h = pil_image.size
    cam_resized = cv2.resize(cam, (img_w, img_h))

    # Overlay heatmap on original image
    orig_np = np.array(pil_image.convert('RGB'), dtype=np.float32) / 255.0
    heatmap  = cm.jet(cam_resized)[:, :, :3]   # drop alpha
    overlay  = 0.55 * orig_np + 0.45 * heatmap
    overlay  = np.clip(overlay * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)

# ─────────────────────────────────────────────
# 4. FUSION LOGIC
# ─────────────────────────────────────────────
def compute_fusion(text_result, prediction, img_conf, image_type):
    """Weighted fusion + agreement check"""
    text_conf  = text_result['confidence']
    # Weighted: image model carries more weight (0.65 / 0.35)
    fusion_score = (0.65 * img_conf + 0.35 * text_conf) * 100

    # Agreement: check if text diseases mention image prediction keywords
    disease_keywords = {
        'chest_xray':  ['pneumonia', 'consolidation', 'infiltrate'],
        'brain_mri':   ['tumor', 'mass', 'lesion', 'glioma'],
        'lung_ct':     ['cancer', 'nodule', 'carcinoma', 'malignant'],
        'skin_scanner':['melanoma', 'lesion', 'dermatitis', 'eczema', 'acne']
    }
    all_text = ' '.join(text_result['diseases'] + text_result['symptoms']).lower()
    kw_match  = any(kw in all_text for kw in disease_keywords.get(image_type, []))
    agreement = kw_match or (text_conf < 0.35)   # low text conf = no text info, not a contradiction

    if fusion_score >= 75 and agreement:
        status = ("✅ HIGH CONFIDENCE — CONSISTENT", "success")
    elif fusion_score >= 55:
        status = ("⚠️ MODERATE — CLINICAL REVIEW ADVISED", "warning")
    else:
        status = ("🔴 LOW CONFIDENCE / DISCREPANCY DETECTED", "error")

    return fusion_score, agreement, status

# ─────────────────────────────────────────────
# 5.  UI
# ─────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📝 Clinical Report")
    clinical_text = st.text_area(
        "Enter clinical notes or radiology report...",
        height=220,
        placeholder="e.g. Patient presents with fever, cough and dyspnea. "
                    "Chest X-ray shows bilateral consolidation consistent with pneumonia."
    )

with col2:
    st.header("🩻 Medical Imaging")
    image_type = st.selectbox(
        "Select Scan Type:",
        list(HF_MODELS.keys()),
        format_func=lambda x: x.replace('_', ' ').title()
    )
    uploaded_file = st.file_uploader(
        f"Upload {image_type.replace('_', ' ').title()} image",
        type=['png', 'jpg', 'jpeg']
    )
    show_gradcam = st.checkbox("Show Grad-CAM heatmap", value=True)

# ─────────────────────────────────────────────
# 6.  ANALYSIS
# ─────────────────────────────────────────────
if st.button("🔬 ANALYZE", type="primary"):
    if not clinical_text:
        st.warning("Please enter clinical notes.")
    elif not uploaded_file:
        st.warning("Please upload a medical image.")
    else:
        image = Image.open(uploaded_file).convert('RGB')

        with st.spinner("Running NER on clinical text..."):
            text_result = analyze_text_ner(clinical_text)

        with st.spinner(f"Running pretrained {image_type.replace('_',' ').title()} classifier..."):
            prediction, img_conf, probs_dict = classify_image(image, image_type)

        gradcam_img = None
        if show_gradcam:
            with st.spinner("Generating Grad-CAM explanation..."):
                try:
                    gradcam_img = generate_gradcam(image, image_type)
                except Exception as e:
                    st.warning(f"Grad-CAM skipped: {e}")

        fusion_score, agreement, (status_text, status_type) = compute_fusion(
            text_result, prediction, img_conf, image_type
        )

        # ── Dashboard ──
        st.divider()
        st.header("🎯 Multi-Modal Fusion Results")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📝 Text Confidence",  f"{text_result['confidence']:.0%}")
        m2.metric("🖼️ Image Confidence", f"{img_conf:.0%}")
        m3.metric("🔗 Fusion Score",     f"{fusion_score:.0f}%")
        m4.metric("📊 Prediction",       prediction)

        if status_type == "success":
            st.success(f"**{status_text}**")
        elif status_type == "warning":
            st.warning(f"**{status_text}**")
        else:
            st.error(f"**{status_text}**")

        # ── Tabs ──
        tab1, tab2, tab3, tab4 = st.tabs([
            "📋 Clinical NER", "🖼️ Image Analysis", "🔥 Grad-CAM XAI", "🔍 Fusion Logic"
        ])

        with tab1:
            st.subheader("Extracted Medical Entities (BlueBERT NER)")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.write("**Diseases / Disorders**")
                if text_result['diseases']:
                    for d in text_result['diseases']:
                        st.error(f"🔴 {d}")
                else:
                    st.info("None detected")
            with c2:
                st.write("**Signs & Symptoms**")
                if text_result['symptoms']:
                    for s in text_result['symptoms']:
                        st.warning(f"🟡 {s}")
                else:
                    st.info("None detected")
            with c3:
                st.write("**Other Findings**")
                if text_result['findings']:
                    for f in text_result['findings']:
                        st.success(f"🟢 {f}")
                else:
                    st.info("None detected")

            with st.expander("Raw NER output"):
                for e in text_result['raw_entities']:
                    if e['score'] > 0.5:
                        st.write(f"`{e['entity_group']}` → **{e['word']}** ({e['score']:.2f})")

        with tab2:
            col_img, col_chart = st.columns([1, 1])
            with col_img:
                st.image(image, caption="Uploaded Image", use_container_width=True)
            with col_chart:
                st.write(f"**Prediction: {prediction}** ({img_conf:.0%} confidence)")
                st.bar_chart(probs_dict)

        with tab3:
            if gradcam_img:
                col_orig, col_cam = st.columns(2)
                with col_orig:
                    st.image(image, caption="Original", use_container_width=True)
                with col_cam:
                    st.image(gradcam_img, caption="Grad-CAM Heatmap (red = high influence)", use_container_width=True)
                st.info("🔴 Red regions most influenced the model's prediction. "
                        "This highlights where the CNN 'looked' to make its diagnosis.")
            else:
                st.info("Grad-CAM was not generated (checkbox unchecked or error).")

        with tab4:
            st.write("**Fusion Formula (weighted)**")
            st.latex(r"F_{score} = (0.65 \times C_{image} + 0.35 \times C_{text}) \times 100")
            st.info(f"""
**Text Confidence:** {text_result['confidence']:.0%}  
(based on {len(text_result['diseases'])} diseases + {len(text_result['symptoms'])} symptoms)

**Image Confidence:** {img_conf:.0%}  
(pretrained HuggingFace model: `{HF_MODELS[image_type]}`)

**Text-Image Agreement:** {'✅ Yes' if agreement else '⚠️ No — discrepancy detected'}

**Fusion Score:** {fusion_score:.1f}% → {status_text}
            """)
            st.caption("⚠️ This system is a research prototype. Not for clinical use.")

else:
    st.info("👆 Enter clinical notes → upload image → click **ANALYZE**")

# Sidebar
with st.sidebar:
    st.header("📋 How to Use")
    st.write("1. **Select scan type** (chest X-ray, brain MRI, etc.)")
    st.write("2. **Paste clinical notes** or radiology report")
    st.write("3. **Upload image** in PNG/JPG")
    st.write("4. **Click ANALYZE**")

    st.divider()
    st.header("🤖 Models Used")
    st.write("**Text NER:** d4data/biomedical-ner-all")
    st.write("**Chest X-ray:** lxyuan/vit-xray-pneumonia-classification")
    st.write("**Brain MRI:** Falconsai/brain_tumor_detection")
    st.write("**Lung CT:** nickmuchi/vit-finetuned-lung-cancer-detector")
    st.write("**Skin:** Anwarkh1/Skin_Disease-Image_Classification")

    st.divider()
    st.header("✅ System Features")
    st.write("- Real biomedical NER (not keyword matching)")
    st.write("- 4 HuggingFace pretrained medical CNNs")
    st.write("- Grad-CAM XAI heatmaps")
    st.write("- Weighted multi-modal fusion")
    st.write("- Agreement / discrepancy detection")
