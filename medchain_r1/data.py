"""Loading MedSG-Bench style evaluation files.

Each line of the JSONL file is one example in either format:

* messages:      {"id", "task", "messages": [{"role": "user", "content": [{"type": "image", "image": PATH}, ...,
                  {"type": "text", "text": QUESTION}]}, {"role": "assistant", "content": [{"type": "text",
                  "text": "<answer>(x1,y1),(x2,y2)</answer>"}]}]}
* conversations: {"id", "task", "images": [PATH, ...], "conversations": [{"from": "human", "value": QUESTION},
                  {"from": "gpt", "value": "...(x1,y1),(x2,y2)..."}]}

Image paths are resolved against --image_root. Copied from the evaluator behind the reported results; a
malformed example now stops the run instead of being skipped.
"""
import json
import os

from .boxes import parse_box


def resolve_image_path(path, image_root):
    if os.path.isabs(path) and os.path.exists(path):
        return path

    candidates = [
        os.path.normpath(os.path.join(image_root, path)),
        os.path.normpath(os.path.join(image_root, path.replace("MedSG-Bench/", "", 1))),
        os.path.normpath(os.path.join(image_root, path.replace("MedSG-Bench/MedSG-Bench/", "MedSG-Bench/", 1))),
    ]
    for cand in candidates:
        if os.path.exists(cand):
            return cand

    raise FileNotFoundError(f"Could not resolve image path: {path}\nTried:\n" + "\n".join(candidates))


def _from_messages(obj, image_root):
    msgs = obj["messages"]
    user_msg = next(m for m in msgs if m["role"] == "user")
    assistant_msg = next(m for m in msgs if m["role"] == "assistant")

    images, question = [], None
    for item in user_msg["content"]:
        if item["type"] == "image":
            images.append(resolve_image_path(item["image"], image_root))
        elif item["type"] == "text":
            question = item["text"]

    answer_text = None
    for item in assistant_msg["content"]:
        if item["type"] == "text":
            answer_text = item["text"]
            break
    return images, question, answer_text


def _from_conversations(obj, image_root):
    images = [resolve_image_path(x, image_root) for x in obj.get("images", [])]
    question = answer_text = None
    for turn in obj.get("conversations", []):
        src = str(turn.get("from", "")).strip().lower()
        if src in {"human", "user"} and question is None:
            question = str(turn.get("value", ""))
        elif src in {"gpt", "assistant"} and answer_text is None:
            answer_text = str(turn.get("value", ""))
    return images, question, answer_text


def normalize_example(obj, image_root):
    if "messages" in obj:
        images, question, answer_text = _from_messages(obj, image_root)
    elif "conversations" in obj:
        images, question, answer_text = _from_conversations(obj, image_root)
    else:
        raise ValueError(f"Unsupported example format for {obj.get('id')}")

    if not images:
        raise ValueError(f"No images found in example {obj.get('id')}")
    if not question:
        raise ValueError(f"No question found in example {obj.get('id')}")
    if not answer_text:
        raise ValueError(f"No answer found in example {obj.get('id')}")

    return {
        "id": obj.get("id"),
        "task": obj.get("task", "unknown"),
        "images": images,
        "question": question,
        "answer": parse_box(answer_text),
    }


def load_examples(path, image_root):
    """Load and validate every example; raise with the line number on the first malformed one."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(normalize_example(json.loads(line), image_root))
            except Exception as e:
                raise ValueError(f"{path}, line {i}: {e}") from e
    return rows
