from transformers import pipeline
import json

def make_json_serializable(obj):
    """Convert numpy float32 to Python float for JSON"""
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(item) for item in obj]
    elif hasattr(obj, 'item'):  # numpy float32/int64
        return obj.item()
    elif isinstance(obj, float):
        return float(obj)
    return obj

print("🩺 Extracting medical entities from clinical notes...")

nlp = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

with open("data/clinical_sample/sample_notes.json") as f:
    notes = json.load(f)

results = []
for i, note in enumerate(notes):
    entities = nlp(note)
    medical_entities = [ent for ent in entities if ent['score'] > 0.5]  # Lowered threshold
    
    print(f"\n📄 Note {i+1}:")
    print(f"Text: {note[:100]}...")
    print("Entities found:")
    for ent in medical_entities:
        print(f"  🔍 '{ent['word']}' → {ent['entity_group']} (confidence: {ent['score']:.2f})")
    
    # Convert for JSON
    serializable_entities = make_json_serializable(medical_entities)
    
    results.append({
        "note_id": i+1,
        "text": note,
        "entities": serializable_entities,
        "diseases": [e['word'] for e in serializable_entities if any(term in e['word'].lower() for term in ['pneumonia', 'tumor', 'diabetes', 'hypertension'])]
    })

# Save results
with open("data/clinical_sample/ner_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n✅ STEP 2 COMPLETE!")
print("✅ JSON saved successfully!")
print("✅ Medical entities extracted and ready for fusion")
print("Next: Step 3 - CNN for chest X-rays")
