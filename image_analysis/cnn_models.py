# image_analysis/cnn_models.py - COMPLETE CNN MODEL GENERATION
import torch
import torch.nn as nn
from torchvision import models
import os

class MultiModalCNNModels:
    """4 Specialized CNNs matching your project spec"""
    
    def __init__(self):
        os.makedirs("image_analysis/models", exist_ok=True)
        self.models = {}
    
    def create_all_models(self):
        """Generate ALL 4 CNN models"""
        print("🔬 Generating Disease-Specific CNN Models...")
        
        # 1. CHEST X-RAY PNEUMONIA CNN
        print("\n🫁 1. Chest X-ray Pneumonia CNN (ResNet18)")
        self.models['chest_xray'] = self._create_pneumonia_cnn()
        torch.save(self.models['chest_xray'].state_dict(), "image_analysis/models/chest_xray_pneumonia.pth")
        
        # 2. BRAIN MRI TUMOR CNN  
        print("🧠 2. Brain MRI Tumor CNN (ResNet18)")
        self.models['brain_mri'] = self._create_brain_tumor_cnn()
        torch.save(self.models['brain_mri'].state_dict(), "image_analysis/models/brain_mri_tumor.pth")
        
        # 3. LUNG CT CANCER CNN
        print("🫀 3. Lung CT Cancer CNN (ResNet50)")
        self.models['lung_ct'] = self._create_lung_cancer_cnn()
        torch.save(self.models['lung_ct'].state_dict(), "image_analysis/models/lung_ct_cancer.pth")
        
        # 4. SKIN SCANNER DERMATOLOGY CNN
        print("🩹 4. Skin Scanner CNN (ResNet18)")
        self.models['skin_scanner'] = self._create_skin_cnn()
        torch.save(self.models['skin_scanner'].state_dict(), "image_analysis/models/skin_scanner.pth")
        
        print("\n🎉 ✅ ALL 4 CNN MODELS GENERATED!")
        print("📁 Saved in: image_analysis/models/")
    
    def _create_pneumonia_cnn(self):
        """Chest X-ray: Normal (0) vs Pneumonia (1)"""
        model = models.resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model
    
    def _create_brain_tumor_cnn(self):
        """Brain MRI: Normal (0) vs Tumor (1)"""
        model = models.resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model
    
    def _create_lung_cancer_cnn(self):
        """Lung CT: Normal (0), Cancer (1), Metastases (2)"""
        model = models.resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 3)
        return model
    
    def _create_skin_cnn(self):
        """Skin: 7 dermatology conditions"""
        model = models.resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 7)  # Normal, Melanoma, BCC, SCC, Psoriasis, Eczema, Acne
        return model

# Generate ALL models
if __name__ == "__main__":
    cnn_factory = MultiModalCNNModels()
    cnn_factory.create_all_models()
