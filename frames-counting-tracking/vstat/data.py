import json
from pathlib import Path


def normalize(doc):
    """Turn a raw question into the fields the official lmms-eval task uses."""
    choices = doc.get("choices") or []
    is_mcq = bool(choices)
    answer = str(doc["answer"]).strip()
    target_value = None
    if not is_mcq:
        try:
            target_value = int(answer)
            answer = str(target_value)
        except ValueError:
            pass
    item = {
        "source_task": str(doc["source_task"]),
        "video_id": str(doc["video_id"]),
        "video_path": doc["video_path"],
        "question": doc["question"].strip(),
        "is_mcq": is_mcq,
        "choices": choices,
        "answer_text": answer,
        "target_value": target_value,
    }
    for k, v in doc.items():
        if k != "answer":
            item.setdefault(k, v)
    return item


def load_items(path):
    payload = json.loads(Path(path).read_text())
    data = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
    docs = [d for group in data.values() for d in group] if isinstance(data, dict) else data
    items = [normalize(d) for d in docs]
    for i, it in enumerate(items):
        it["id"] = f"{i:05d}"
    return items


def available(items, video_root):
    """Keep only the questions whose video has been downloaded."""
    return [it for it in items if (Path(video_root) / it["video_path"]).exists()]
