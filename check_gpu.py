import torch
import transformers
import huggingface_hub
import vllm

print("vLLM:", vllm.__version__)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("HF Hub:", huggingface_hub.__version__)
print("CUDA Runtime:", torch.version.cuda)
print("CUDA Available:", torch.cuda.is_available())
print("BF16 Supported:", torch.cuda.is_bf16_supported())

# 실제 GPU 행렬 연산 테스트
a = torch.randn(
    (2048, 2048),
    device="cuda",
    dtype=torch.bfloat16
)

b = a @ a
torch.cuda.synchronize()

print("GPU calculation:", b.shape)
print("GPU test completed")
