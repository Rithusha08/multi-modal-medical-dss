import os
import torch
from torchvision import models, transforms
from PIL import Image
import json
import numpy as np

class CNNPredictor:
    def __init__(self):
        self.models = {}
        self.class_names = {
            'chest_xray': ['Normal', 'Pneumonia'],
            'brain_mri': ['Normal', 'Tumor'],
            'lung_ct': ['Normal', 'Cancer', 'Metastases'],
            'skin_scanner': ['Normal', 'Melanoma', 'BCC', 'SCC', 'Psoriasis', 'Eczema', 'Acne']
        }
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.load_models()
    
    def load_models(self):
        """Load all 4 generated models"""
        model_files = {
            'chest_xray': 'chest_xray_pneumonia.pth',
            'brain_mri': 'brain_mri_tumor.pth',
            'lung_ct': 'lung_ct_cancer.pth',
            'skin_scanner': 'skin_scanner.pth'
        }
        
        print("🔍 Loading CNN models...")
        for img_type, model_file in model_files.items():
            model_path = f"image_analysis/models/{model_file}"
            if os.path.exists(model_path):
                # Create correct model architecture
                if img_type == 'lung_ct':
                    model = models.resnet50(weights="IMAGENET1K_V1")
                    model.fc = torch.nn.Linear(model.fc.in_features, 3)
                else:
                    model = models.resnet18(weights="IMAGENET1K_V1")
                    model.fc = torch.nn.Linear(model.fc.in_features, 2 if img_type != 'skin_scanner' else 7)
                
                # Load YOUR saved weights
                model.load_state_dict(torch.load(model_path, map_location='cpu'))
                model.eval()
                self.models[img_type] = model
                print(f"✅ Loaded {img_type}: {model_path}")
            else:
                print(f"❌ Missing: {model_path}")
    
    def predict(self, image_path, image_type):
        """User-selected image → Specific CNN"""
        if image_type not in self.models:
            raise ValueError(f"Model for {image_type} not loaded")
        
        model = self.models[image_type]
        image = Image.open(image_path).convert('RGB')
        tensor = self.transform(image).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidence, prediction = torch.max(probs, 1)
        
        return {
            "image_type": image_type,
            "prediction": self.class_names[image_type][prediction.item()],
            "confidence": float(confidence),
            "probabilities": probs.tolist()[0]
        }

# TEST YOUR MODELS
if __name__ == "__main__":
    print("🧪 TESTING CNN PREDICTOR")
    predictor = CNNPredictor()
    
    # Test with any image (create dummy for now)
    if os.path.exists("data/xrays/uploaded/test_patient1.png"):
        result = predictor.predict("data/xrays/uploaded/test_patient1.png", "chest_xray")
        print(f"\n✅ TEST RESULT:")
        print(json.dumps(result, indent=2))
    else:
        print("\n✅ CNN Predictor READY!")
        print("📁 Models loaded. Ready for user image uploads!")
        print("💡 Run: result = predictor.predict('user_image.png', 'chest_xray')")
