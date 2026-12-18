import re

import numpy as np

# Parsing and metrics as in the official lmms-eval VSTAT task.
INTEGER_PATTERN = re.compile(r"-?\d+")
MCQ_LETTER_PATTERN = re.compile(r"\b([A-D])\b")


def parse_prediction(item, prediction):
    prediction = str(prediction).strip()
    if item["is_mcq"]:
        m = MCQ_LETTER_PATTERN.findall(prediction.upper())
        return m[-1] if m else None
    if item["target_value"] is not None:
        m = [int(x) for x in INTEGER_PATTERN.findall(prediction)]
        return m[-1] if m else None
    return prediction.lower()


def mean_relative_accuracy(pred, target, start=0.5, end=0.95, interval=0.05):
    if target == 0:
        dist = 0.0 if pred == target else float("inf")
    else:
        dist = abs(pred - target) / abs(target)
    thresholds = np.linspace(start, end, int((end - start) / interval + 2))
    return float((dist <= 1 - thresholds).mean())


def score(item, prediction):
    """(parsed answer, score) with MRA for numeric questions and accuracy for multiple choice."""
    parsed = parse_prediction(item, prediction)
    if not item["is_mcq"] and item["target_value"] is not None:
        try:
            return parsed, mean_relative_accuracy(parsed, item["target_value"]) if parsed is not None else 0.0
        except (OverflowError, TypeError, ValueError, ZeroDivisionError):
            return parsed, 0.0
    if parsed is None:
        return parsed, 0.0
    ok = parsed == item["answer_text"] if item["is_mcq"] else parsed == item["answer_text"].strip().lower()
    return parsed, float(ok)
