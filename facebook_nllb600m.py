import torch
print(torch.__version__)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
model_id = "facebook/nllb-200-distilled-600M"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float16   # safe for NLLB
)

text = "this is too much annoying, is not it?"

inputs = tokenizer(
    text,
    return_tensors="pt"
).to(model.device)

forced_bos_token_id = tokenizer.convert_tokens_to_ids("hin_Deva")

outputs = model.generate(
    **inputs,
    max_new_tokens=60,
    forced_bos_token_id=forced_bos_token_id
)

translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(translation)

