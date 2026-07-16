import torch
from transformers import AutoModel, AutoProcessor, AutoTokenizer


def load_model(model_id):
    """Load tokenizer, processor and the VLM. Tries flash attention first,
    falls back to sdpa if it's not installed."""
    print("loading tokenizer & processor...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, use_fast=True)

    print("loading model weights...")
    for attn in ("flash_attention_2", "sdpa"):
        try:
            model = AutoModel.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                attn_implementation=attn,
                trust_remote_code=True,
                device_map="cuda",
            ).eval()
            print(f"model loaded with {attn}")
            return tokenizer, processor, model
        except Exception as e:
            print(f"{attn} not available ({e}), trying next")

    raise RuntimeError("could not load model with any attention backend")
