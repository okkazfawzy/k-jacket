import torch
from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration
import torch.nn as nn

cfg = AutoConfig.from_pretrained("D:/PPG/poc_cad/data/models/qwen25vl3b_awq")
with torch.device("meta"):
    m = Qwen2_5_VLForConditionalGeneration(cfg)
hits = []
for name, mod in m.named_modules():
    if isinstance(mod, nn.Linear):
        if mod.in_features % 128 != 0:
            hits.append((name, mod.in_features, mod.out_features))
for h in hits:
    print("CULPRIT", h)
print("total suspects:", len(hits))