"""
Quick interactive prediction script.

  ╔══════════════════════════════════════════════════════╗
  ║  EASIEST WAY: just edit TEST_SENTENCE below and      ║
  ║  click the Play button (▶) in VS Code.               ║
  ╚══════════════════════════════════════════════════════╝

Or run from terminal:
  python predict.py                        <- interactive mode
  python predict.py "your sentence here"  <- single sentence
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# ─── EDIT THIS SENTENCE then click ▶ Run ────────────────────────────────────
TEST_SENTENCE = "I love everyone equally"
# ────────────────────────────────────────────────────────────────────────────

# Ensure project root is on sys.path so 'src' imports work from any run method
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.models.model import AdaptiveHateModel

MODEL_DIR = "checkpoints/baseline/best_model"
MAX_LENGTH = 192
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STRICT_HATE_THRESHOLD = 0.5
HARMFUL_THRESHOLD = 0.3
THREAT_HATE_FLOOR = 0.75

OBFUSCATION_MAP = str.maketrans(
    {
        "@": "a",
        "$": "s",
        "0": "o",
        "1": "i",
        "3": "e",
        "5": "s",
        "7": "t",
        "!": "i",
    }
)


def normalize_text(text: str) -> str:
    return " ".join(str(text).lower().translate(OBFUSCATION_MAP).split())


def candidate_variants(text: str) -> list[str]:
    base = str(text).lower().strip()
    variants = {normalize_text(base), base}

    if "@" in base:
        variants.add(" ".join(base.replace("@", "c").split()))
        variants.add(" ".join(base.replace("@", "a").split()))
        variants.add(" ".join(base.replace("@", "o").split()))
    return [v for v in variants if v]


def is_direct_threat(text: str) -> bool:
    s = normalize_text(text)
    patterns = [
        r"\b(you|u|they|them|people|all)\b.*\b(die|kill|burn|shoot|exterminate|eliminate)\b",
        r"\b(die|kill|burn|shoot|exterminate|eliminate)\b.*\b(you|u|them|people|all)\b",
        r"\b(go\s+and\s+die|should\s+die|must\s+die)\b",
    ]
    return any(re.search(p, s) for p in patterns)


def load_model():
    config_path = Path(MODEL_DIR) / "model_config.json"
    weights_path = Path(MODEL_DIR) / "pytorch_model.bin"

    if not config_path.exists() or not weights_path.exists():
        print(f"[ERROR] No trained model found at {MODEL_DIR}")
        print("        Run training first:  python -m src.train")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        model_cfg = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AdaptiveHateModel(model_cfg).to(DEVICE)
    state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, tokenizer


def predict(text: str, model: AdaptiveHateModel, tokenizer) -> dict:
    variants = candidate_variants(text)

    best_probs = None
    best_hate = -1.0
    best_heads_used = []
    best_variant = ""
    for variant in variants:
        enc = tokenizer(
            variant,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}

        with torch.no_grad():
            outputs = model(**enc)
            probs = F.softmax(outputs.logits, dim=-1)[0]

        hate_prob = float(probs[1])
        if hate_prob > best_hate:
            best_hate = hate_prob
            best_probs = probs
            best_heads_used = outputs.heads_used or []
            best_variant = variant

    probs = best_probs
    if probs is None:
        probs = torch.tensor([0.5, 0.5], device=DEVICE)
    hate_prob = best_hate
    threat_flag = is_direct_threat(best_variant or text)
    # Promote explicit threats for binary hate decisions, even if raw hate score is under 0.5.
    effective_hate_prob = max(hate_prob, THREAT_HATE_FLOOR) if threat_flag else hate_prob
    if hate_prob >= STRICT_HATE_THRESHOLD:
        label = "HATE SPEECH"
    elif threat_flag or hate_prob >= HARMFUL_THRESHOLD:
        label = "HARMFUL / THREATENING"
    else:
        label = "NOT HATE SPEECH"

    binary_hate_result = "HATE" if effective_hate_prob >= STRICT_HATE_THRESHOLD else "NOT HATE"

    return {
        "label": label,
        "binary_hate_result": binary_hate_result,
        "hate_probability": round(hate_prob * 100, 1),
        "effective_hate_probability": round(effective_hate_prob * 100, 1),
        "safe_probability": round(float(probs[0]) * 100, 1),
        "variant_used": best_variant,
        "heads_used": best_heads_used,
        "threat_flag": threat_flag,
    }


def main():
    print(f"Loading model from  {MODEL_DIR}  on  {DEVICE} ...")
    model, tokenizer = load_model()
    print("Model ready!\n")

    # ── Mode 1: argument passed on command line ──────────────────────────────
    if len(sys.argv) > 1:
        sentence = " ".join(sys.argv[1:])
        result = predict(sentence, model, tokenizer)
        print(f'Input   : "{sentence}"')
        print(f'Result  : {result["label"]}')
        print(f'Binary  : {result["binary_hate_result"]}')
        print(f'Hate%   : {result["hate_probability"]}%   |   Effective-Hate%: {result["effective_hate_probability"]}%   |   Safe%: {result["safe_probability"]}%')
        print(f'Modules : {", ".join(result["heads_used"])}')
        print(f'Variant : "{result["variant_used"]}"')
        print(f'Threat? : {result["threat_flag"]}')
        return

    # ── Mode 2: running via VS Code Play button ──────────────────────────────
    #    sys.stdin is not a real terminal, so skip interactive mode and just
    #    predict the TEST_SENTENCE variable defined at the top of this file.
    if not sys.stdin.isatty():
        sentence = TEST_SENTENCE.strip()
        print(f'Input   : "{sentence}"')
        result = predict(sentence, model, tokenizer)
        print(f'Result  : {result["label"]}')
        print(f'Binary  : {result["binary_hate_result"]}')
        print(f'Hate%   : {result["hate_probability"]}%   |   Effective-Hate%: {result["effective_hate_probability"]}%   |   Safe%: {result["safe_probability"]}%')
        print(f'Modules : {", ".join(result["heads_used"])}')
        print(f'Variant : "{result["variant_used"]}"')
        print(f'Threat? : {result["threat_flag"]}')
        print("\nTip: change TEST_SENTENCE at the top of predict.py to test a different sentence.")
        return

    # ── Mode 3: real terminal → full interactive loop ────────────────────────
    print("Interactive mode — type a sentence and press Enter.")
    print("Type  'quit'  or press  Ctrl+C  to exit.\n")
    while True:
        try:
            sentence = input(">>> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not sentence:
            continue
        if sentence.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        result = predict(sentence, model, tokenizer)
        print(f'  Result  : {result["label"]}')
        print(f'  Binary  : {result["binary_hate_result"]}')
        print(f'  Hate%   : {result["hate_probability"]}%   |   Effective-Hate%: {result["effective_hate_probability"]}%   |   Safe%: {result["safe_probability"]}%\n')
        print(f'  Modules : {", ".join(result["heads_used"])}')
        print(f'  Variant : "{result["variant_used"]}"\n')
        print(f'  Threat? : {result["threat_flag"]}\n')


if __name__ == "__main__":
    main()
