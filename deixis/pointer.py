"""Role-specific Qwen3-VL queries. Coordinates are zero-based pixel centres."""

import re

import numpy as np
from PIL import Image

RES = 512
PROMPT = "Instruction: {}\nOutput the point (x, y) on the object to pick up, in 0-1000 normalized image coordinates."
PROMPT_PICK = PROMPT
PROMPT_PLACE = "Instruction: {}\nOutput the point (x, y) where the picked object must be placed, in 0-1000 normalized image coordinates."


def norm(x):
    return int(np.clip(round((float(x) + 0.5) / 256.0 * 1000.0), 0, 1000))


def denorm(n):
    return float(n) / 1000.0 * 256.0 - 0.5


def parse_pt(s):
    m = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", s) or re.search(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", s
    )
    return (float(m.group(1)), float(m.group(2))) if m else None


def load(model_path, train=False):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    return proc, model


def messages(text, role="pick"):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (PROMPT_PLACE if role == "place" else PROMPT_PICK).format(text),
                },
            ],
        }
    ]


def infer(proc, model, imgs, texts, roles=None, max_new=24):
    proc.tokenizer.padding_side = "left"
    roles = roles or ["pick"] * len(texts)
    prompts = [
        proc.apply_chat_template(messages(t, r), tokenize=False, add_generation_prompt=True)
        for t, r in zip(texts, roles)
    ]
    b = proc(text=prompts, images=imgs, padding=True, return_tensors="pt")
    b = {k: v.cuda() for k, v in b.items()}
    import torch

    with torch.no_grad():
        o = model.generate(**b, max_new_tokens=max_new, do_sample=False)
    outs = proc.batch_decode(o[:, b["input_ids"].shape[1] :], skip_special_tokens=True)
    pts = []
    for s in outs:
        p = parse_pt(s)
        pts.append((denorm(p[0]), denorm(p[1])) if p else (np.nan, np.nan))
    return pts, outs


def parse_answer(answer, size=(256, 256)):
    """Convert a grid answer to (x, y) on a (width, height) image."""
    point = parse_pt(answer)
    if point is None:
        return np.nan, np.nan
    return tuple(float(n) / 1000.0 * side - 0.5 for n, side in zip(point, size))


def predict(processor, model, image, instruction, roles=("pick", "place")):
    """Run greedy decoding once per requested role and return pixels on the input."""
    frame = image.convert("RGB").resize((RES, RES), Image.Resampling.BICUBIC)
    _, answers = infer(processor, model, [frame] * len(roles), [instruction] * len(roles), roles)
    return {role: parse_answer(raw, image.size) for role, raw in zip(roles, answers)}
