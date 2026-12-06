"""Model loading and generation, as used for the reported evaluations (greedy decoding, bf16)."""
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from qwen_vl_utils import process_vision_info
except ImportError:  # the processor then receives the raw image paths
    process_vision_info = None

from .boxes import ANSWER_INSTRUCTION

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def load_model(model_path, device, dtype="bfloat16", attn_impl="sdpa", gpus_per_model=1):
    """Load a MedChain-R1 checkpoint (local directory or Hugging Face repo id) and its bundled processor.

    gpus_per_model > 1 splits one model over consecutive GPUs starting at `device` (needed for 27B on 64 GB GPUs).
    """
    kwargs = dict(dtype=DTYPES[dtype], trust_remote_code=True, attn_implementation=attn_impl)
    if gpus_per_model > 1:
        first = device.index
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, device_map="auto",
            max_memory={i: "56GiB" for i in range(first, first + gpus_per_model)}, **kwargs)
    else:
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
        model.to(device)
    model.eval()

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    return model, processor


def build_prompt(question):
    """Append the think-then-answer instruction the models were trained with (unless already present)."""
    if "<answer>" in question.lower() or "First output the thinking process" in question:
        return question
    return question + ANSWER_INSTRUCTION


def build_messages(images, question):
    content = [{"type": "image", "image": img} for img in images]
    content.append({"type": "text", "text": build_prompt(question)})
    return [{"role": "user", "content": content}]


@torch.inference_mode()
def generate(model, processor, examples, device, max_new_tokens=1200):
    """Generate one response per example ({'images': [...], 'question': str}); returns the decoded texts."""
    messages_list = [build_messages(ex["images"], ex["question"]) for ex in examples]
    texts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_list
    ]

    if process_vision_info is not None:
        image_inputs, video_inputs = process_vision_info(messages_list)
    else:
        image_inputs = [[c["image"] for c in m[0]["content"] if c["type"] == "image"] for m in messages_list]
        video_inputs = None
    if isinstance(video_inputs, list) and all(v is None for v in video_inputs):
        video_inputs = None

    inputs = processor(text=texts, images=image_inputs, videos=video_inputs,
                       padding=True, truncation=True, return_tensors="pt")
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], generated_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
