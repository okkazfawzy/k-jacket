import json

p = "D:/PPG/poc_cad/data/models/qwen25vl3b_awq/config.json"
c = json.load(open(p, encoding="utf-8"))
c["quantization_config"]["modules_to_not_convert"] = [
    "model.visual",
    "visual",
    "lm_head",
    "model.embed_tokens",
]
json.dump(c, open(p, "w", encoding="utf-8"), indent=2)
print("patched:", c["quantization_config"]["modules_to_not_convert"])