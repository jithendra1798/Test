#!/usr/bin/env python3
"""
run_phi3.py — Phi-3 Mini (4k) Instruct (ONNX Runtime GenAI, new API)

Usage (Windows PowerShell):
  python run_phi3.py --model-dir .\Phi-3-mini-4k-instruct-onnx\cpu_and_mobile\cpu-int4-rtn-block-32 ^
                     --prompt "Explain why the sky is blue in simple terms."
"""

import argparse
import os
import sys

try:
    import onnxruntime_genai as og
except Exception as e:
    sys.stderr.write(
        "ERROR: onnxruntime-genai is required.\n"
        "Install: pip install onnxruntime-genai\n"
        "GPU:     pip install onnxruntime-genai-gpu   (CUDA)\n"
        "DML:     pip install onnxruntime-genai-directml\n"
        f"Details: {e}\n"
    )
    sys.exit(1)


def build_prompt(system_prompt: str, user_prompt: str) -> str:
    if system_prompt:
        return f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}\n\n[ASSISTANT]\n"
    return f"[USER]\n{user_prompt}\n\n[ASSISTANT]\n"


def recipes_of(ingredients, n=10):

    # define your arguments in a dictionary
    args_dict = {
        "model_dir": r"C:\Users\qc_de\Desktop\recipe_llm\Phi-3-mini-4k-instruct-onnx\directml\directml-int4-awq-block-128",
        "prompt": ("Ingredients: " + ", ".join(ingredients) + ". "
        f"Return exactly {n} recipe titles, as a python list. "
        "One short line per title. Use only my ingredients plus salt, pepper, oil, water. "
        "Do NOT add descriptions."),
        "system": "You are a creative chef who outputs brief, distinct recipe titles only.",
        "max_tokens": 256,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 50,
        "no_stream": False,
    }

    # convert dict → argparse.Namespace
    args = argparse.Namespace(**args_dict)

    model_path = os.path.expanduser(args.model_dir)
    if not os.path.isdir(model_path):
        sys.stderr.write(f"ERROR: --model-dir not found: {model_path}\n")
        sys.exit(2)

    # Load model
    model = og.Model(model_path)

    # Tokenizer + stream for incremental decoding
    tokenizer = og.Tokenizer(model)
    stream = tokenizer.create_stream()

    # Generation params
    params = og.GeneratorParams(model)
    params.set_search_options(
        max_length=int(args.max_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        top_k=int(args.top_k) if args.top_k > 0 else 0,
    )

    # Compose + encode prompt
    prompt_text = build_prompt(args.system, args.prompt)

    # Prefer the model's chat template if present
    jinja_path = os.path.join(model_path, "chat_template.jinja")
    if os.path.exists(jinja_path):
        with open(jinja_path, "r", encoding="utf-8") as f:
            template_str = f.read()
        messages = f"""[{{"role": "system", "content": "{args.system}"}}, {{"role": "user", "content": "{args.prompt}"}}]"""
        prompt_text = tokenizer.apply_chat_template(messages=messages, add_generation_prompt=True, template_str=template_str)

    input_tokens = tokenizer.encode(prompt_text)

    # Create generator (new API signature) and feed tokens
    generator = og.Generator(model, params)
    generator.append_tokens(input_tokens)

    # Generate
    try:
        if args.no_stream:
            # Non-streaming: run until done, then decode the full sequence
            while not generator.is_done():
                generator.generate_next_token()
            output_tokens = generator.get_sequence(0)
            print(tokenizer.decode(output_tokens))
        else:
            # Streaming: print tokens as they come
            while not generator.is_done():
                generator.generate_next_token()
                for tok in generator.get_next_tokens():
                    print(stream.decode(tok), end="", flush=True)
            print()
    except KeyboardInterrupt:
        print("\n[Interrupted]", file=sys.stderr)
    finally:
        try:
            del generator, params, tokenizer, model
        except Exception:
            pass


ings = ["rice","tomato","onion","spinach","chicken","yogurt","garlic","lemon","cumin"]
print(recipes_of(ings, 5))
