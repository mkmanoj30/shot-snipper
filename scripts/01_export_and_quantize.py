import sys
sys.modules["torchvision"] = None  # Prevents transformers from loading the broken torchvision package

from pathlib import Path
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "google/siglip-base-patch16-224"
OUT_DIR = Path("artifacts")
OUT_DIR.mkdir(exist_ok=True)


# 1. Clean wrappers so ONNX exports ONLY the L2-normalized embedding vectors we need
class VisionEncoderWrapper(nn.Module):
    def __init__(self, siglip_model):
        super().__init__()
        self.vision_model = siglip_model.vision_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeds = self.vision_model(pixel_values=pixel_values).pooler_output
        return embeds / embeds.norm(p=2, dim=-1, keepdim=True)


class TextEncoderWrapper(nn.Module):
    def __init__(self, siglip_model):
        super().__init__()
        self.text_model = siglip_model.text_model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.text_model(input_ids=input_ids).pooler_output
        return embeds / embeds.norm(p=2, dim=-1, keepdim=True)


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def main():
    print(f"Downloading & loading {MODEL_ID} on CPU...")
    # Using AutoTokenizer directly avoids importing torchvision
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModel.from_pretrained(MODEL_ID).eval()

    # Save standalone tokenizer files so Render doesn't need 'transformers' installed
    tokenizer.save_pretrained(OUT_DIR)
    print(f"Saved standalone tokenizer files to {OUT_DIR}/")

    vision_wrapper = VisionEncoderWrapper(base_model).eval()
    text_wrapper = TextEncoderWrapper(base_model).eval()

    # Create sample inputs to trace the computation graph
    dummy_image = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    sample_texts = [
        "This is a photo of a red car driving on a road.",
        "This is a photo of a golden retriever dog on grass.",
    ]
    text_inputs = tokenizer(
        sample_texts, padding="max_length", return_tensors="pt"
    )
    dummy_ids = text_inputs["input_ids"]

    # Paths for unquantized (FP32) and shrunken (INT8) models
    vis_fp32 = OUT_DIR / "siglip_vision_fp32.onnx"
    txt_fp32 = OUT_DIR / "siglip_text_fp32.onnx"
    vis_int8 = OUT_DIR / "siglip_vision_int8.onnx"
    txt_int8 = OUT_DIR / "siglip_text_int8.onnx"

    # 2. Export PyTorch -> ONNX (FP32)
    print("\nExporting Vision Encoder to ONNX (FP32)...")
    torch.onnx.export(
        vision_wrapper,
        (dummy_image,),
        str(vis_fp32),
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        opset_version=17,
    )

    print("Exporting Text Encoder to ONNX (FP32)...")
    torch.onnx.export(
        text_wrapper,
        (dummy_ids,),
        str(txt_fp32),
        input_names=["input_ids"],
        output_names=["text_embeds"],
        dynamic_axes={"input_ids": {0: "batch"}, "text_embeds": {0: "batch"}},
        opset_version=17,
    )

    # 3. Shrink ONNX (FP32) -> Quantized ONNX (INT8)
    print("\nQuantizing Vision & Text Encoders to INT8...")
    quantize_dynamic(
        model_input=str(vis_fp32),
        model_output=str(vis_int8),
        weight_type=QuantType.QUInt8,
    )
    quantize_dynamic(
        model_input=str(txt_fp32),
        model_output=str(txt_int8),
        weight_type=QuantType.QUInt8,
    )

    # 4. Print File Size Comparison
    print("\n--- FILE SIZE COMPARISON ---")
    print(f"Vision FP32: {file_size_mb(vis_fp32):.1f} MB  -->  INT8: {file_size_mb(vis_int8):.1f} MB")
    print(f"Text   FP32: {file_size_mb(txt_fp32):.1f} MB  -->  INT8: {file_size_mb(txt_int8):.1f} MB")
    total_int8 = file_size_mb(vis_int8) + file_size_mb(txt_int8)
    print(f"Total INT8 footprint on disk: {total_int8:.1f} MB")

    # 5. Accuracy Check: Compare PyTorch FP32 vs ONNX INT8 outputs
    print("\n--- ACCURACY CHECK (Cosine Similarity vs Original PyTorch) ---")
    with torch.no_grad():
        pt_vis_emb = vision_wrapper(dummy_image).numpy()
        pt_txt_emb = text_wrapper(dummy_ids).numpy()

    vis_sess = ort.InferenceSession(str(vis_int8), providers=["CPUExecutionProvider"])
    txt_sess = ort.InferenceSession(str(txt_int8), providers=["CPUExecutionProvider"])

    onnx_vis_emb = vis_sess.run(None, {"pixel_values": dummy_image.numpy()})[0]
    onnx_txt_emb = txt_sess.run(None, {"input_ids": dummy_ids.numpy()})[0]

    # Because embeddings are L2-normalized, dot product == cosine similarity (1.0 = identical)
    vis_drift = float(np.sum(pt_vis_emb[0] * onnx_vis_emb[0]))
    txt_drift = float(np.sum(pt_txt_emb[0] * onnx_txt_emb[0]))

    print(f"Vision embedding fidelity: {vis_drift:.5f} (1.00000 = exact match)")
    print(f"Text   embedding fidelity: {txt_drift:.5f} (1.00000 = exact match)")

    # Save SigLIP's learned temperature & bias scalars for probability scoring in Step 2
    logit_scale = float(base_model.logit_scale.exp().item())
    logit_bias = float(base_model.logit_bias.item())
    np.savez(OUT_DIR / "siglip_head_params.npz", logit_scale=logit_scale, logit_bias=logit_bias)
    print(f"Saved SigLIP calibration params (scale={logit_scale:.2f}, bias={logit_bias:.2f})")

    # Clean up large FP32 intermediate files so only the lean INT8 artifacts remain
    vis_fp32.unlink()
    txt_fp32.unlink()
    print("\nDone! Removed temporary FP32 files. Ready for Step 2.")


if __name__ == "__main__":
    main()