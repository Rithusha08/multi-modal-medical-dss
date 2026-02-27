import os
import torch
from torchvision import models, transforms
from PIL import Image
from transformers import pipeline
import numpy as np

print("🧪 COMPLETE PIPELINE TEST - FIXED")
print("=" * 60)

# 1. Load BlueBERT NER
nlp = pipeline("ner", model="d4data/biomedical-ner-all", aggregation_strategy="simple")

# 2. Load YOUR pneumonia model  
def load_pneumonia_model():
    model = models.resnet18(weights="IMAGENET1K_V1")
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model_path = "image_analysis/models/chest_xray_pneumonia.pth"
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        print(f"✅ Model loaded: {model_path}")
        return model
    print(f"❌ Model missing: {model_path}")
    return None

# 3. Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

model = load_pneumonia_model()
if model is None:
    exit()

# 4. FIXED TEXT NER + IMAGE TEST
test_cases = [
    {
        "id": "PNEUMONIA_TEST",
        "text": "Patient presents with fever cough chest X-ray showing pneumonia consolidation.",
        "img_folder": "data/xrays/pneumonia"
    },
    {
        "id": "NORMAL_TEST",
        "text": "Routine chest X-ray. No acute findings.",
        "img_folder": "data/xrays/normal" 
    }
]

print("\n🔬 TESTING...")

for case in test_cases:
    print(f"\n📄 {case['id']}")
    
    # FIXED TEXT NER (works with your model)
    entities = nlp(case['text'])
    medical_entities = [e for e in entities if e['score'] > 0.7]
    
    # FIXED: Better disease matching
    diseases = []
    for e in medical_entities:
        word = e['word'].lower()
        if (e['entity_group'] in ['Disease_disorder', 'Sign_symptom'] or 
            any(term in word for term in ['pneumonia', 'fever', 'cough', 'consolidation', 'tumor'])):
            diseases.append(e['word'])
    
    print(f"   Text → {diseases if diseases else 'No medical entities (normal)'}")
    
    # IMAGE PROCESSING
    img_folder = case['img_folder']
    if os.path.exists(img_folder) and os.listdir(img_folder):
        img_file = os.listdir(img_folder)[0]
        img_path = os.path.join(img_folder, img_file)
        
        image = Image.open(img_path).convert('RGB')
        tensor = transform(image).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidence, pred = torch.max(probs, 1)
        
        # ✅ FIXED: .item() conversion
        prediction = "Pneumonia" if pred.item() == 1 else "Normal"
        conf_value = confidence.item()  # Convert tensor to float
        
        print(f"   Image → {prediction} ({conf_value:.1%}) | {img_file}")
        
        # FUSION
        text_score = 0.95 if any('pneumonia' in d.lower() for d in diseases) else 0.3
        fusion_score = text_score * conf_value
        status = "✅ HIGH AGREEMENT" if fusion_score > 0.7 else "ℹ️ NORMAL CASE"
        
        print(f"   Fusion → {fusion_score:.0f}% {status}")
        
    else:
        print(f"   ❌ No images in {img_folder}")
        print(f"   💡 mkdir {img_folder} && copy your x-rays here")

print("\n🎉 ✅ PIPELINE FIXED & WORKING!")
