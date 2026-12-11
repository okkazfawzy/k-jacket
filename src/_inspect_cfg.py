import json

c = json.load(open("D:/PPG/poc_cad/data/models/qwen25vl3b_awq/config.json"))
print("hidden", c.get("hidden_size"), "inter", c.get("intermediate_size"), "layers", c.get("num_hidden_layers"))
print("vocab", c.get("vocab_size"), "heads", c.get("num_attention_heads"))
vc = c.get("vision_config", {})
print("vh", vc.get("hidden_size"), "vinter", vc.get("intermediate_size"), "depth", vc.get("depth"))
print("has_audio_tower", c.get("audio_tower"))
print("merge_size", vc.get("merge_size"), "window", vc.get("window_size"))
for k in ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads"]:
    print(k, "=", c.get(k))