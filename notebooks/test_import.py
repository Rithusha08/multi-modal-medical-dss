# test_import.py
try:
    from transformers import AutoTokenizer, pipeline
    print("✅ Transformers imported successfully!")
    
    tokenizer = AutoTokenizer.from_pretrained("bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12")
    print("✅ BlueBERT tokenizer loaded!")
except Exception as e:
    print(f"❌ Error: {e}")
