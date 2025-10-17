import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# -----------------------------
# Model Setup
# -----------------------------
MODELS = {
    "gpt2": "gpt2",
    "qwen": "Qwen/Qwen1.5-1.8B-Chat"
}

tokenizers, models = {}, {}

for key, name in MODELS.items():
    models[key] = AutoModelForCausalLM.from_pretrained(name)
    tokenizers[key] = AutoTokenizer.from_pretrained(name)

# Cache model loading so Streamlit doesn’t reload every time


# -----------------------------
# Generation Function
# -----------------------------
def generate_playground(model_key, prompt, strategy="greedy", temperature=1.0, max_new_tokens=100):
    tok, mdl = tokenizers[model_key], models[model_key]
    inputs = tok(prompt, return_tensors="pt")

    with torch.no_grad():
        if strategy == "greedy":
            outputs = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        elif strategy == "top_k":
            outputs = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, top_k=50, temperature=temperature)
        elif strategy == "top_p":
            outputs = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, top_p=0.9, temperature=temperature)
        elif strategy == "beam":
            outputs = mdl.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=5, early_stopping=True)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    return tok.decode(outputs[0], skip_special_tokens=True)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🧠 LLM Playground (Streamlit Version)")
st.markdown("Experiment with GPT-style models using Hugging Face Transformers.")

# Sidebar for model selection
with st.sidebar:    
    st.header("⚙️ Settings")
    model_key = st.selectbox("Choose Model", list(MODELS.keys()))
    strategy = st.selectbox("Decoding Strategy", ["greedy", "top_k", "top_p", "beam"])
    temperature = st.slider("Temperature", 0.1, 2.0, 1.0, 0.1)
    max_new_tokens = st.slider("Max New Tokens", 10, 500, 100, 10)

# Main input area
prompt = st.text_area("✍️ Enter your prompt:", "Once upon a time,", height=150)

# Generate button
if st.button("🚀 Generate Text"):
    if prompt.strip():
        with st.spinner("Generating response..."):
            result = generate_playground(model_key, prompt, strategy, temperature, max_new_tokens)
        st.subheader("Generated Text:")
        st.write(result)
    else:
        st.warning("Please enter a prompt before generating.")

# Footer
st.markdown("---")
st.caption("Built with Streamlit + Hugging Face Transformers")