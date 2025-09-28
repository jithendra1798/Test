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


def main():
    ap = argparse.ArgumentParser(description="Run Phi-3 Mini (4k) Instruct with ONNX Runtime GenAI (new API).")
    ap.add_argument("--model-dir", required=True, help="Path to model folder (contains model.onnx, genai_config.json, tokenizer.json, etc.)")
    ap.add_argument("--prompt", required=True, help="User prompt / question.")
    ap.add_argument("--system", default="You are a helpful assistant.", help="Optional system instruction.")
    ap.add_argument("--max-tokens", type=int, default=256, help="Max generated tokens (total length may include prompt).")
    ap.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    ap.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling p.")
    ap.add_argument("--top-k", type=int, default=50, help="Top-k (0 disables).")
    ap.add_argument("--no-stream", action="store_true", help="Disable incremental streaming (prints all at the end).")
    args = ap.parse_args()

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


if __name__ == "__main__":
    main()
