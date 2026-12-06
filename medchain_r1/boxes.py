"""Bounding-box parsing and IoU scoring used for every reported MedSG-Bench number.

`box_iou` and the metric aggregation are adapted from the official MedSG-Bench evaluation code
(https://github.com/Yuejingkun/MedSG-Bench, eval/utils.py and eval/MedSG_Bench.py, Apache-2.0).
Modifications: `parse_box` first reads the box inside <answer> tags; empty boxes are clamped to zero area; results are
aggregated per task and overall. On MedChain-R1 outputs these give the same scores as the official parser.
"""
import re

ANSWER_INSTRUCTION = (
    "\nFirst output the thinking process in <think> </think> tags and then "
    "output the bounding box in <answer>(x1,y1),(x2,y2)</answer> tags."
)


def parse_box(text):
    """Return the predicted box [x1, y1, x2, y2] from a model response, or [0, 0, 0, 0] if none is found.

    Tried in order: the box inside <answer> tags, the same with the outer parentheses missing, the first
    "(x1,y1),(x2,y2)" pair anywhere in the text, and the first four numbers.
    """
    text = str(text).strip()

    m = re.search(
        r"<answer>\s*\((\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\)\s*,\s*\((\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\)\s*</answer>",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        return [float(x) for x in m.groups()]

    # Tolerate a missing outer parenthesis, e.g. <answer>90,142),(106,161</answer>.
    m = re.search(
        r"<answer>\s*\(?\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\)\s*,\s*\(\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\s*\)?\s*</answer>",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        return [float(x) for x in m.groups()]

    m = re.search(
        r"\((\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\)\s*,\s*\((\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\)",
        text,
    )
    if m:
        return [float(x) for x in m.groups()]

    matches = re.findall(
        r"(\d+(?:\.\d+)?)[ ,，]+(\d+(?:\.\d+)?)[ ,，]+(\d+(?:\.\d+)?)[ ,，]+(\d+(?:\.\d+)?)",
        text,
    )
    if matches:
        coords = [float(v) for v in matches[0]]
        if len(coords) == 4:
            return coords

    return [0.0, 0.0, 0.0, 0.0]


def box_iou(box1, box2):
    """Intersection over union of two [x1, y1, x2, y2] boxes (0.0 for empty or malformed boxes)."""
    if not box2:
        return 0.0
    if isinstance(box2[0], list):
        box2 = box2[0]

    try:
        x_left = max(box1[0], box2[0])
        y_top = max(box1[1], box2[1])
        x_right = min(box1[2], box2[2])
        y_bottom = min(box1[3], box2[3])
    except Exception:
        return 0.0

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    box2_area = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union_area = box1_area + box2_area - intersection_area
    if union_area <= 0:
        return 0.0
    return intersection_area / union_area


def _update(acc, task, iou):
    if task not in acc:
        acc[task] = {"IOU@0.7": 0, "IOU@0.5": 0, "IOU@0.3": 0, "AVE_IOU": 0.0, "TOTAL": 0}
    if iou >= 0.7:
        acc[task]["IOU@0.7"] += 1
    if iou >= 0.5:
        acc[task]["IOU@0.5"] += 1
    if iou >= 0.3:
        acc[task]["IOU@0.3"] += 1
    acc[task]["AVE_IOU"] += iou
    acc[task]["TOTAL"] += 1


def _finalize(stats):
    total = max(stats["TOTAL"], 1)
    return {
        "TOTAL": stats["TOTAL"],
        "ACC@0.3": stats["IOU@0.3"] / total,
        "ACC@0.5": stats["IOU@0.5"] / total,
        "ACC@0.7": stats["IOU@0.7"] / total,
        "mIoU": stats["AVE_IOU"] / total,
    }


def summarize(results):
    """Per-task and overall (example-weighted) mIoU and Acc@{0.3,0.5,0.7} from rows with 'task' and 'iou'."""
    acc = {}
    for r in results:
        _update(acc, r["task"], r["iou"])
    per_task = {task: _finalize(stats) for task, stats in acc.items()}
    overall_acc = {"IOU@0.7": 0, "IOU@0.5": 0, "IOU@0.3": 0, "AVE_IOU": 0.0, "TOTAL": 0}
    for stats in acc.values():
        for k in overall_acc:
            overall_acc[k] += stats[k]
    overall = _finalize(overall_acc) if acc else {
        "TOTAL": 0, "ACC@0.3": 0.0, "ACC@0.5": 0.0, "ACC@0.7": 0.0, "mIoU": 0.0
    }
    return per_task, overall
