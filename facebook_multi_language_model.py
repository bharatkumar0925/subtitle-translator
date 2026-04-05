from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

model_name = "facebook/m2m100_418M"

tokenizer = M2M100Tokenizer.from_pretrained(model_name)
model = M2M100ForConditionalGeneration.from_pretrained(model_name)

# Set source language
tokenizer.src_lang = "en"

text = "this is too much annoying, is not it?"

inputs = tokenizer(text, return_tensors="pt")

# Force target language (Hindi)
generated_tokens = model.generate(
    **inputs,
    forced_bos_token_id=tokenizer.get_lang_id("hi"),
    max_new_tokens=50
)

translation = tokenizer.batch_decode(
    generated_tokens,
    skip_special_tokens=True
)

print(translation[0])
