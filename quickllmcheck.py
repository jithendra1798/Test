import os, onnxruntime_genai as og

MODEL_DIR = os.getenv("MODEL_DIR", "models/phi3-mini-4k-instruct")

model = og.Model(MODEL_DIR)
tok = og.Tokenizer(model)

prompt = "You are a helpful assistant. Say hello in one short sentence."
tokens = tok.encode(prompt)

params = og.GeneratorParams(model)
params.set_search_options(max_length=60, temperature=0.7, top_p=0.9)

# Set input IDs (newer API)
try:
    params.input_ids = tokens
except Exception:
    # Fallback for builds that prefer explicit setter
    params.set_model_input("input_ids", tokens)

out_tokens = model.generate(params)[0]   # returns np.array of token IDs
print(tok.decode(out_tokens))
