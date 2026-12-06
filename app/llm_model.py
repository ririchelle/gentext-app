import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "openai-community/gpt2"


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # GPT-2 does not have a pad token by default, so we reuse its
    # end-of-text token as the pad token.
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(device="cpu"):
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    return model


def generate_text(model, tokenizer, prompt, max_new_tokens=60, device="cpu", temperature=1.0):
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return generated_text