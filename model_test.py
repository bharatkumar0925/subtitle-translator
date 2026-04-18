import ast
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate
from tqdm import tqdm   # 👈 ADD THIS

# Load data
df = pd.read_csv('en-hi_train.csv')
df = df[['translation']]

# Convert string -> dict
df['translation'] = df['translation'].apply(ast.literal_eval)

# Split columns
df['english'] = df['translation'].apply(lambda x: x.get('en'))
df['hindi'] = df['translation'].apply(lambda x: x.get('hi'))

df = df.drop(columns=['translation'])

# -----------------------------
# Load NLLB model
# -----------------------------
model_id = "facebook/nllb-200-distilled-600M"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_id,
    device_map="auto",
    dtype=torch.float16,
    use_safetensors=True
)

tokenizer.src_lang = "eng_Latn"
forced_bos_token_id = tokenizer.convert_tokens_to_ids("hin_Deva")

# -----------------------------
# Translate dataset
# -----------------------------
def translate_batch(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        num_beams=4,
        length_penalty=1.1,
        forced_bos_token_id=forced_bos_token_id
    )

    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

# -----------------------------
# Batching with progress
# -----------------------------
batch_size = 64
predictions = []

total_rows = len(df)

for i in tqdm(range(0, total_rows, batch_size), desc="Translating"):
    batch_texts = df['english'].iloc[i:i+batch_size].tolist()
    preds = translate_batch(batch_texts)
    predictions.extend(preds)

df['predicted_hindi'] = predictions

# -----------------------------
# Evaluation
# -----------------------------
bleu = evaluate.load("bleu")
chrf = evaluate.load("chrf")

bleu_score = bleu.compute(
    predictions=df['predicted_hindi'],
    references=[[ref] for ref in df['hindi']]
)

chrf_score = chrf.compute(
    predictions=df['predicted_hindi'],
    references=df['hindi']
)

print("BLEU:", bleu_score)
print("CHRF:", chrf_score)
