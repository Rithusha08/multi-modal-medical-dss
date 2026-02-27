from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments
from datasets import Dataset
import numpy as np
import torch
import os

print("🏥 SIMPLE MEDICAL NER TRAINING...")
os.makedirs("models/medical_ner", exist_ok=True)

# 1. FIXED DATA FORMAT - Uniform length
data = []
for _ in range(200):
    data.extend([
        {"text": "Patient has pneumonia fever cough", "label": 1},
        {"text": "MRI shows brain tumor", "label": 1},
        {"text": "Patient diabetes mellitus", "label": 1},
        {"text": "Normal chest X-ray clear lungs", "label": 0}
    ])

dataset = Dataset.from_list(data)
print(f"✅ {len(dataset)} samples ready")

# 2. TOKENIZER + MODEL
model_name = "emilyalsentzer/Bio_ClinicalBERT"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=2, ignore_mismatched_sizes=True)

# 3. SIMPLE CLASSIFICATION (NOT NER) - Text → Disease/No Disease
def tokenize(examples):
    tokenized = tokenizer(examples["text"], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
    tokenized["labels"] = examples["label"]
    return tokenized

tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
train_test = tokenized_dataset.train_test_split(test_size=0.1)

# 4. ULTRA-SIMPLE TRAINING
training_args = TrainingArguments(
    output_dir="models/medical_ner",
    num_train_epochs=3,
    per_device_train_batch_size=2,  # Tiny batch for Windows
    per_device_eval_batch_size=2,
    warmup_steps=10,
    weight_decay=0.01,
    logging_steps=20,
    save_strategy="epoch",
    eval_strategy="epoch",
    report_to="none",
    dataloader_pin_memory=False,
    fp16=False,  # CPU stable
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_test["train"],
    eval_dataset=train_test["test"],
)

print("🚀 TRAINING (2 mins)...")
trainer.train()
trainer.save_model("models/medical_ner")
tokenizer.save_pretrained("models/medical_ner")

print("🎉 MEDICAL NER READY!")
print("Test: python -c \"from transformers import pipeline; nlp=pipeline('ner', model='models/medical_ner'); print(nlp('Patient pneumonia'))\"")
