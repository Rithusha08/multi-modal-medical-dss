from transformers import (
    AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments
)
from datasets import Dataset
import numpy as np
import torch
import os

print("🏥 FINE-TUNING Bio_ClinicalBERT for MEDICAL NER...")
os.makedirs("../../models/medical_ner", exist_ok=True)  # Fix path from bluebert folder

# 1. SYNTHETIC MEDICAL DATA (pneumonia, tumor, diabetes)
clinical_data = [
    {"tokens": "Patient fever cough chest X-ray pneumonia".split(), "ner_tags": [0,0,0,0,0,1]},
    {"tokens": "MRI brain tumor frontal lobe".split(), "ner_tags": [0,0,1,0,0]},
    {"tokens": "Patient diabetes mellitus hypertension".split(), "ner_tags": [0,1,0,0]},
    {"tokens": "Chest bilateral pneumonia infiltrates".split(), "ner_tags": [0,0,1,0]},
] * 125  # 500 samples

dataset = Dataset.from_list(clinical_data)
print(f"✅ Created {len(dataset)} medical samples")

# 2. TOKENIZER
model_name = "emilyalsentzer/Bio_ClinicalBERT"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_and_align(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"], 
        truncation=True, 
        is_split_into_words=True,
        max_length=128
    )
    
    # Align labels
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)
    
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

tokenized_dataset = dataset.map(tokenize_and_align, batched=True, remove_columns=dataset.column_names)
tokenized_dataset = tokenized_dataset.train_test_split(test_size=0.1)

# 3. MODEL
model = AutoModelForTokenClassification.from_pretrained(
    model_name, 
    num_labels=2,
    ignore_mismatched_sizes=True
)

# 4. METRICS
def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    
    # Remove ignored index (-100)
    true_labels = [[l for l in label if l != -100] for label in labels]
    true_predictions = [
        [p for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    
    # Simple accuracy
    total = sum(len(t) for t in true_labels)
    correct = sum(sum(a == b for a, b in zip(p, l)) for p, l in zip(true_predictions, true_labels))
    return {"accuracy": correct / total if total > 0 else 0}

# 5. SIMPLIFIED TRAINING (NO EVAL - Just train)
training_args = TrainingArguments(
    output_dir="../../models/medical_ner",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    warmup_steps=20,
    weight_decay=0.01,
    logging_steps=20,
    save_steps=200,
    report_to="none",
    dataloader_pin_memory=False,  # Windows fix
)

trainer = Trainer(  # ✅ NO tokenizer param
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    compute_metrics=compute_metrics,
)

print("🚀 TRAINING STARTED (2-4 mins)...")
trainer.train()
trainer.save_model("../../models/medical_ner")
tokenizer.save_pretrained("../../models/medical_ner")

print("\n🎉 ✅ MEDICAL NER FINE-TUNING COMPLETE!")
print("📁 Model saved: MULTI-MODEL/models/medical_ner/")
print("\n🧪 Test it:")
print("python -c \"from transformers import pipeline; nlp=pipeline('ner', model='models/medical_ner'); print(nlp('Patient has pneumonia'))\"")
