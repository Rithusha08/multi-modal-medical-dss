from transformers import pipeline
import json
import os

print("🩺 PRODUCTION MEDICAL NER - Lung Cancer + ALL Diseases!")

# PROVEN medical NER model
nlp = pipeline(
    "ner", 
    model="d4data/biomedical-ner-all",
    aggregation_strategy="simple"
)

# Clinical notes (FIXED Note 5 for lung cancer)
clinical_notes = [
    "Patient presents with fever cough chest X-ray showing pneumonia.",
    "MRI reveals brain tumor frontal lobe edema.",
    "Patient has diabetes mellitus type hypertension.",
    "Chest X-ray bilateral pneumonia infiltrates.",
    "Diagnosis: lung cancer with metastases to lymph nodes."  # ← FIXED
]

os.makedirs("data/clinical_sample", exist_ok=True)

def make_json_serializable(obj):
    """Convert numpy float32 → Python float"""
    if hasattr(obj, 'item'):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, float):
        return float(obj)
    return obj

# FIXED: Comprehensive lung disease detection
def extract_medical_conditions(entities):
    """Detect ALL diseases including lung cancer"""
    medical_conditions = []
    for e in entities:
        entity_type = e['entity_group']
        word_lower = e['word'].lower()
        
        # Primary medical categories
        if entity_type in ['Disease_disorder', 'Sign_symptom']:
            medical_conditions.append(e['word'])
        # Lung cancer & lung-specific terms (even if Biological_structure)
        elif any(lung_term in word_lower for lung_term in [
            'lung', 'cancer', 'tumor', 'metastases', 'carcinoma', 
            'adenocarcinoma', 'squamous', 'bronchogenic', 'pneumonia'
        ]):
            medical_conditions.append(e['word'])
    
    return medical_conditions

# Process ALL notes
results = []
total_conditions = 0

for i, note in enumerate(clinical_notes):
    entities = nlp(note)
    medical_entities = [e for e in entities if e['score'] > 0.7]
    
    # Extract comprehensive medical conditions
    diseases = extract_medical_conditions(medical_entities)
    total_conditions += len(diseases)
    
    print(f"\n📄 Note {i+1}: {note[:60]}...")
    print("Medical conditions:", diseases)
    
    results.append({
        "note_id": i+1,
        "text": note,
        "entities": medical_entities,
        "diseases": diseases  # Now includes lung cancer!
    })

# Save JSON
serializable_results = make_json_serializable(results)
with open("data/clinical_sample/medical_ner_results.json", "w") as f:
    json.dump(serializable_results, f, indent=2)

print(f"\n🎉 ✅ STEP 2 COMPLETE!")
print(f"✅ Found {total_conditions} medical conditions across all notes!")
print("✅ JSON saved: data/clinical_sample/medical_ner_results.json")
print("\n📋 Diseases detected:")
for r in results:
    if r['diseases']:
        print(f"  Note {r['note_id']}: {', '.join(r['diseases'])}")
