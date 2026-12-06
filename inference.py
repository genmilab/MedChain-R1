"""Run MedChain-R1 on your own image sequence.

    python inference.py --model adidukrembzuai/MedChain-R1-9B \
        --images scan_1.png scan_2.png \
        --question "Compare these two images carefully and give me the coordinates of their difference."

Prints the model's rationale and answer, and the parsed box [x1, y1, x2, y2] in pixel coordinates of the target image.
"""
import argparse
import json

import torch

from medchain_r1 import generate, load_model, parse_box


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face repo id or local checkpoint directory")
    ap.add_argument("--images", nargs="+", required=True, help="image files, in the order the question refers to them")
    ap.add_argument("--question", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--attn_impl", default="sdpa")
    ap.add_argument("--json", action="store_true", help="print one JSON object instead of plain text")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, processor = load_model(args.model, device, args.dtype, args.attn_impl)
    response = generate(model, processor, [{"images": args.images, "question": args.question}],
                        device, args.max_new_tokens)[0]
    box = parse_box(response)

    if args.json:
        print(json.dumps({"response": response, "box": box}, ensure_ascii=False))
    else:
        print(response)
        print(f"\nbox: {box}")


if __name__ == "__main__":
    main()
