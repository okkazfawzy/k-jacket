import argparse
import json
import time
from pathlib import Path

import torch

MODEL_PATH = "E:/poc/data/models/qwen25vl3b_awq"

PROMPT = """You are a mechanical drawing assistant. Look at this photo of a manufactured part.
Answer ONLY with a single JSON object, no markdown, no extra text. Schema:
{
  "part_type": "<one of: prismatic_block, plate, cylinder_solid, bushing_sleeve, flange, bracket, base_plate, housing, shaft_axle, pipe_tube, gear, pulley, cover, holder_clamp, frame, other>",
  "material_hint": "<free text, guessed or null>",
  "num_holes": <int or null>,
  "main_direction": "<the axis that the 'top/front' view faces; one of: +X, -X, +Y, -Y, +Z, -Z, or 'unknown'>",
  "dominant_primitive": "<box|sphere|cylinder|cone|prism|other>",
  "symmetry": ["<axis names like 'Z', 'X', or empty>"],
  "dims_normalized_mm": [<estimated width, depth, height in mm normalized so the largest is 100; numbers 1-100>],
  "notes": "<up to 15 words about geometric details you can see>",
  "confidence": <0.0 to 1.0>
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--model", default=MODEL_PATH)
    args = ap.parse_args()

    from transformers import AutoProcessor, AutoModelForImageTextToText, AwqConfig

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(args.model)
    qc = AwqConfig(
        bits=4,
        group_size=128,
        zero_point=True,
        backend="gemm",
        modules_to_not_convert=["model.visual", "visual", "lm_head", "model.embed_tokens"],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, quantization_config=qc, device_map="cuda"
    )
    load_s = time.time() - t0

    image = Path(args.image)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[str(image)], return_tensors="pt").to(model.device)

    t1 = time.time()
    with torch.inference_mode():
        gen = model.generate(
            **inputs,
            max_new_tokens=280,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
        gen_s = time.time() - t1
    answer = proc.batch_decode(gen[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    answer = answer.strip()
    if answer.startswith("```"):
        answer = answer.split("```")[1].lstrip("json\n")
    try:
        parsed = json.loads(answer)
    except Exception:
        s = answer.find("{")
        e = answer.rfind("}") + 1
        parsed = json.loads(answer[s:e])

    parsed["raw_answer"] = answer
    parsed["_meta"] = {
        "model": "Qwen2.5-VL-3B-Instruct-AWQ",
        "backend": "awq/gemm",
        "load_time_s": round(load_s, 1),
        "generate_time_s": round(gen_s, 1),
        "vram_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
        "image": str(image),
    }

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    (out / "step1b_vlm.json").write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
    print("VLM OK part_type=", parsed.get("part_type"), "conf=", parsed.get("confidence"))
    print("dims=", parsed.get("dims_normalized_mm"), "dir=", parsed.get("main_direction"))
    print("WRITTEN", out / "step1b_vlm.json")


if __name__ == "__main__":
    main()