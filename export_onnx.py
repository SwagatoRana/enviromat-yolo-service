"""
Run this ONCE in Colab (or locally) where torch + timm are installed.

    pip install onnx onnxruntime onnxscript
    python export_onnx.py

Outputs: model_int8.onnx (~60 MB) and classes.json
"""
import json, os
import torch, torch.nn as nn, timm
from onnxruntime.quantization import quantize_dynamic, QuantType

CKPT = "best_model.pt"

class HybridNet(nn.Module):  # identical to the training notebook
    def __init__(self, num_classes, cnn_name, vit_name, pretrained=False, drop=0.3):
        super().__init__()
        self.cnn = timm.create_model(cnn_name, pretrained=pretrained, num_classes=0)
        self.vit = timm.create_model(vit_name, pretrained=pretrained, num_classes=0)
        d = self.cnn.num_features + self.vit.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Dropout(drop),
            nn.Linear(d, 512), nn.GELU(), nn.Dropout(drop),
            nn.Linear(512, num_classes),
        )
    def forward(self, x):
        return self.head(torch.cat([self.cnn(x), self.vit(x)], dim=1))

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model = HybridNet(len(ck["classes"]), ck["cnn_name"], ck["vit_name"], pretrained=False)
model.load_state_dict(ck["model_state"])
model.eval()

S = ck["img_size"]
torch.onnx.export(
    model, torch.randn(1, 3, S, S), "model_fp32.onnx",
    input_names=["input"], output_names=["logits"], opset_version=17, dynamo=False,
)
quantize_dynamic("model_fp32.onnx", "model_int8.onnx", weight_type=QuantType.QInt8)
os.remove("model_fp32.onnx")

with open("classes.json", "w") as f:
    json.dump({"classes": ck["classes"], "img_size": S, "mean": ck["mean"], "std": ck["std"]}, f)
print("Done:", os.path.getsize("model_int8.onnx") / 1e6, "MB")
