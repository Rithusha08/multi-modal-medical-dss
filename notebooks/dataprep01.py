import os
from transformers import pipeline
import json

print("📁 Creating sample clinical data...")
os.makedirs("data/clinical_sample", exist_ok=True)

# Create sample clinical notes for testing
sample_notes = [
    "Patient presents with fever, cough and chest X-ray showing pneumonia.",
    "MRI reveals brain tumor in frontal lobe with associated edema.",
    "Patient has diabetes mellitus type 2 and hypertension."
]

with open("data/clinical_sample/sample_notes.json", "w") as f:
    json.dump(sample_notes, f)

print("✅ Sample clinical notes created!")
print("Ready to test NER extraction on real medical text.")
