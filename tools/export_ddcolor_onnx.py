"""One-off: export the official DDColor weights to ONNX.
  git clone https://github.com/piddnad/DDColor && cd DDColor
  pip install -r requirements.txt onnx
  python /path/to/export_ddcolor_onnx.py ddcolor_paper.pth large   # or tiny
Weights: see the DDColor README (Model Zoo). Output: ddcolor-<size>.onnx (input 1x3x512x512)."""
import sys, torch
from basicsr.archs.ddcolor_arch import DDColor

weights, size = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "large")
enc = "convnext-l" if size == "large" else "convnext-t"
model = DDColor(encoder_name=enc, decoder_name="MultiScaleColorDecoder", input_size=[512, 512],
                num_output_channels=2, last_norm="Spatial-Norm", do_normalize=False,
                num_queries=100, num_scales=3, dec_layers=9)
sd = torch.load(weights, map_location="cpu")
model.load_state_dict(sd.get("params", sd), strict=False)
model.eval()
x = torch.randn(1, 3, 512, 512)
torch.onnx.export(model, x, f"ddcolor-{size}.onnx", input_names=["input"], output_names=["ab"], opset_version=17)
print("wrote", f"ddcolor-{size}.onnx")
