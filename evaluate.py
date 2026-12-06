"""Evaluate a MedChain-R1 checkpoint on MedSG-Bench (or any file in the same format).

Single GPU:
    python evaluate.py --model adidukrembzuai/MedChain-R1-9B --data eval/test.jsonl \
        --image_root /path/to/MedSG-Bench --output_dir results/medchain-r1-9b

Several GPUs on one node (examples are split across processes and merged at the end):
    torchrun --nproc_per_node=8 evaluate.py --model ... --data ... --image_root ... --output_dir ...

Writes <output_dir>/predictions.json (one row per example: response, parsed box, ground truth, IoU),
<output_dir>/metrics.json (per-task and overall mIoU / Acc@0.5) and <output_dir>/failures.json.
The defaults reproduce the reported protocol: greedy decoding, bf16, batch size 1, 1,200 new tokens.
Keep --batch_size 1: batched generation produced degenerate outputs for some checkpoints.
"""
import argparse
import datetime
import json
import os
import sys
import traceback

import torch
import torch.distributed as dist
from tqdm import tqdm

from medchain_r1.boxes import box_iou, parse_box, summarize
from medchain_r1.data import load_examples
from medchain_r1.model import generate, load_model


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="gloo", timeout=datetime.timedelta(hours=12), init_method="env://")
        return rank, world_size, local_rank
    return 0, 1, 0


def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face repo id or local checkpoint directory")
    ap.add_argument("--data", required=True, help="evaluation JSONL file")
    ap.add_argument("--image_root", required=True, help="directory the image paths in --data are relative to")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--task", default="all", help="evaluate only this task (default: all)")
    ap.add_argument("--limit", type=int, default=-1, help="evaluate only the first N examples")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="evaluate every N-th example starting at K (combine shards with merge_predictions.py)")
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--attn_impl", default="sdpa")
    ap.add_argument("--gpus_per_model", type=int, default=1,
                    help="GPUs per model replica; use 2 for 27B on 64 GB GPUs")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rank, world_size, local_rank = setup_distributed()
    gpu = local_rank * args.gpus_per_model
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    examples = load_examples(args.data, args.image_root)
    if args.task != "all":
        examples = [x for x in examples if x["task"] == args.task]
    if args.limit > 0:
        examples = examples[:args.limit]
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        examples = examples[k::n]
    if not examples:
        raise ValueError("No examples left after filtering.")
    if rank == 0:
        print(f"{len(examples)} examples, {world_size} process(es), batch size {args.batch_size}", flush=True)

    indexed = [{"global_idx": i, **x} for i, x in enumerate(examples)]
    shard = indexed[rank::world_size]
    model, processor = load_model(args.model, device, args.dtype, args.attn_impl, args.gpus_per_model)

    results, failures = [], []
    batches = [shard[i:i + args.batch_size] for i in range(0, len(shard), args.batch_size)]
    for batch in tqdm(batches, desc=f"rank {rank}"):
        try:
            responses = generate(model, processor, batch, device, args.max_new_tokens)
            for ex, response in zip(batch, responses):
                pred = parse_box(response)
                results.append({
                    "global_idx": ex["global_idx"], "id": ex["id"], "task": ex["task"], "images": ex["images"],
                    "question": ex["question"], "response": response, "pred_box": pred, "gt_box": ex["answer"],
                    "iou": box_iou(ex["answer"], pred),
                })
        except Exception as e:  # recorded per example and reported in the summary; never silently dropped
            print(f"[rank {rank}] generation failed for {[ex['id'] for ex in batch]}: {e!r}", flush=True)
            failures.extend({"global_idx": ex["global_idx"], "id": ex["id"], "task": ex["task"],
                             "error": repr(e), "traceback": traceback.format_exc()} for ex in batch)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # each process writes its part; process 0 merges once all parts exist
    part_dir = os.path.join(args.output_dir, "_parts")
    os.makedirs(part_dir, exist_ok=True)
    with open(os.path.join(part_dir, f"rank_{rank}.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "failures": failures}, f, ensure_ascii=False)
    barrier()

    if rank == 0:
        all_results, all_failures = [], []
        for r in range(world_size):
            with open(os.path.join(part_dir, f"rank_{r}.json"), encoding="utf-8") as f:
                part = json.load(f)
            all_results += part["results"]
            all_failures += part["failures"]
        all_results.sort(key=lambda x: x["global_idx"])
        per_task, overall = summarize(all_results)
        meta = {"model": args.model, "data": args.data, "task": args.task, "shard": args.shard,
                "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens, "dtype": args.dtype,
                "num_examples": len(all_results), "num_failures": len(all_failures)}
        with open(os.path.join(args.output_dir, "predictions.json"), "w", encoding="utf-8") as f:
            json.dump({**meta, "results": all_results}, f, indent=1, ensure_ascii=False)
        with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump({**meta, "overall": overall, "per_task": per_task}, f, indent=2)
        with open(os.path.join(args.output_dir, "failures.json"), "w", encoding="utf-8") as f:
            json.dump(all_failures, f, indent=2)
        print(json.dumps({"overall": overall, "per_task": per_task}, indent=2))
        if all_failures:
            print(f"WARNING: {len(all_failures)} example(s) failed; see failures.json. They are not counted in the "
                  "metrics above.", file=sys.stderr)
        print(f"Results written to {args.output_dir}")

    barrier()
    sys.stdout.flush()
    sys.stderr.flush()
    # process-group teardown can hang on some clusters once everything is written; exit directly
    os._exit(0)


if __name__ == "__main__":
    main()
