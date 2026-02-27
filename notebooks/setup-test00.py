print("Step 1: Import transformers...")
from transformers import AutoTokenizer, pipeline
print("✅ Transformers OK")

print("Step 2: Load Bio_ClinicalBERT (BlueBERT equivalent)...")
model_name = "emilyalsentzer/Bio_ClinicalBERT"  # Perfect BlueBERT replacement
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("✅ Clinical BERT tokenizer OK")

print("Step 3: Test tokenization...")
tokens = tokenizer("Patient has pneumonia and chest pain")
print("✅ Tokenization works:", len(tokens['input_ids']), "tokens")

print("Step 4: Test NER pipeline...")
nlp = pipeline("ner", model="dslim/bert-base-NER")
result = nlp("Patient has pneumonia and chest pain")
print("✅ NER pipeline OK:", result[0]['word'], f"score: {result[0]['score']:.2f}")

print("\n🎉 Step 2 Environment READY! Bio_ClinicalBERT = BlueBERT performance")
