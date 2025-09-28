import os, re, json, logging
from typing import List, Optional
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Use the *same package you used for run_phi3.py* (cpu or directml)
import onnxruntime_genai as og

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("recipes-llm")

# Point this to your working model dir, or set env: $env:MODEL_DIR="...\directml-int4-awq-block-128"
MODEL_DIR = os.getenv("MODEL_DIR", r".\Phi-3-mini-4k-instruct-onnx\directml\directml-int4-awq-block-128")

app = FastAPI(title="Ingredient → Recipes (Phi-3 Mini, ORT GenAI new API)")

# -------- Model load (same pattern as your script) --------
try:
    model = og.Model(MODEL_DIR)
    tokenizer = og.Tokenizer(model)
    stream = tokenizer.create_stream()  # used only if you add a streaming endpoint later
    load_error = None
    log.info("Loaded model from %s", os.path.abspath(MODEL_DIR))
except Exception as e:
    model = None
    tokenizer = None
    stream = None
    load_error = str(e)
    log.exception("Model load failed")

# -------- Request schema --------
class RecipeIn(BaseModel):
    ingredients: List[str]
    count: int = Field(10, ge=1, le=30, description="Minimum recipes to return (>=10)")
    cuisine_hint: Optional[str] = None
    dietary_rules: Optional[str] = None

# -------- Prompts (system/user), JSON-only constraint --------
SYSTEM_PROMPT = (
    "You are a master chef. Use ONLY the user's ingredients plus salt, pepper, oil, water. "
    "If an essential item is missing, suggest ONE minimal substitution.\n"
    "Return STRICT JSON only with this schema:\n"
    "{ \"recipes\": [ { \"title\": str, \"description\": str, \"prep_minutes\": int, "
    "\"cook_minutes\": int, \"used_ingredients\": [str], \"steps\": [str], "
    "\"veg_or_nonveg\": \"veg\"|\"non-veg\" } ] }\n"
    "Keep it compact: description = 1 short sentence; steps = 4–6 bullet steps max. "
    "No text outside the JSON."
)


def build_user_prompt(ings: List[str], n: int, cuisine: Optional[str], rules: Optional[str]) -> str:
    extra = []
    if cuisine: extra.append(f"Prefer a {cuisine} style when reasonable.")
    if rules:   extra.append(f"Follow these dietary rules: {rules}.")
    extra_txt = (" " + " ".join(extra)) if extra else ""
    return (
        f"Ingredients available: {', '.join(ings)}.\n"
        f"Generate at least {n} different recipes.{extra_txt}\n"
        "Output exactly the JSON; no markdown, no comments."
    )

def apply_chat_template_or_fallback(system_txt: str, user_txt: str) -> str:
    """
    Match your run_phi3.py approach:
    - If chat_template.jinja exists, use it.
    - Else, simple [SYSTEM]/[USER]/[ASSISTANT] tags like your script.
    """
    jinja_path = os.path.join(MODEL_DIR, "chat_template.jinja")
    if os.path.exists(jinja_path):
        with open(jinja_path, "r", encoding="utf-8") as f:
            template_str = f.read()
        # Use a real Python list of messages (safer than manual JSON string building)
        messages = [
            {"role": "system", "content": system_txt},
            {"role": "user", "content": user_txt},
        ]
        return tokenizer.apply_chat_template(
            messages=messages,
            add_generation_prompt=True,
            template_str=template_str
        )
    # Fallback matching your working style
    return f"[SYSTEM]\n{system_txt}\n\n[USER]\n{user_txt}\n\n[ASSISTANT]\n"

def run_gen(prompt: str, max_tokens=650, temperature=0.7, top_p=0.9, top_k=0) -> str:
    params = og.GeneratorParams(model)
    params.set_search_options(
        max_length=int(max_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k) if top_k > 0 else 0,
    )
    input_tokens = tokenizer.encode(prompt)
    generator = og.Generator(model, params)
    generator.append_tokens(input_tokens)

    text = ""
    brace_depth = 0
    seen_open = False

    while not generator.is_done():
        generator.generate_next_token()
        # Stream out new tokens and decode incrementally
        for tok in generator.get_next_tokens():
            piece = stream.decode(tok)
            if not piece:
                continue
            text += piece
            # Track JSON object boundaries
            opens  = piece.count("{")
            closes = piece.count("}")
            if opens or closes:
                brace_depth += opens
                if opens: seen_open = True
                brace_depth -= closes

            # Early stop: once we've seen the root '{' and closed back to depth 0
            # (and the key "recipes" exists), we have a complete JSON object.
            if seen_open and brace_depth <= 0 and '"recipes"' in text:
                return text

    return text  # fallback if EOS happens earlier

def extract_json(text: str) -> dict:
    # Grab largest {...} block and parse
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("Model did not return JSON.")
    return json.loads(m.group(0))

# -------- Health --------
@app.get("/health")
def health():
    return {"status": "ok" if load_error is None else "error",
            "model_dir": os.path.abspath(MODEL_DIR),
            "load_error": load_error}

# -------- Main endpoint --------
@app.post("/recipes")
def recipes(req: RecipeIn):
    if load_error is not None:
        return JSONResponse({"error": f"Model not loaded: {load_error}"}, status_code=500)

    user_txt = build_user_prompt(req.ingredients, req.count, req.cuisine_hint, req.dietary_rules)
    prompt = apply_chat_template_or_fallback(SYSTEM_PROMPT, user_txt)

    # Try up to 2 passes (in case the first returns too few recipes or invalid JSON)
    attempts, last_raw = 0, None
    while attempts < 2:
        attempts += 1
        try:
            # raw = run_gen(prompt, max_tokens=1400, temperature=0.8, top_p=0.9, top_k=50)
            raw = run_gen(prompt, max_tokens=650, temperature=0.7, top_p=0.9, top_k=0)
            last_raw = raw
            data = extract_json(raw)
            recs = data.get("recipes", [])
            if isinstance(recs, list) and len(recs) >= req.count:
                return {"recipes": recs[:req.count], "count": len(recs)}
            # Ask for more
            missing = max(0, req.count - (len(recs) if isinstance(recs, list) else 0))
            prompt = apply_chat_template_or_fallback(
                SYSTEM_PROMPT,
                user_txt + f"\nYou returned {len(recs)} recipes. Add {missing} more. Return JSON only."
            )
        except Exception as e:
            # Guide the second attempt to return valid JSON only
            prompt = apply_chat_template_or_fallback(
                SYSTEM_PROMPT,
                user_txt + "\nYour last reply was not valid JSON. Return ONLY the JSON per the schema."
            )

    # Still not parseable? Return the raw model output for inspection.
    return JSONResponse({"error": "Could not parse valid JSON after 2 attempts.", "raw": last_raw}, status_code=502)
