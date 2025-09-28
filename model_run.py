import onnxruntime_genai as og

# Path to your downloaded model folder (adjust if needed)
model_path = ".\Phi-3-mini-4k-instruct-onnx\cpu_and_mobile\cpu-int4-rtn-block-32"
# Load the model
model = og.Model(model_path)

# Set up generation parameters
tokenizer = og.Tokenizer(model)
params = og.GeneratorParams(model)
params.set_search_options(max_length=256)

# Create a generator
generator = og.Generator(model, tokenizer, params)

# Provide a prompt
prompt = "Explain why the sky is blue in simple terms."
generator.append(prompt)

# Generate response
for token in generator:
    print(token, end="")
