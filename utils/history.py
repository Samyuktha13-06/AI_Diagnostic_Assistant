import json
from pathlib import Path

HISTORY_FILE = Path("history/prediction_history.json")


def update_prediction(filename, prediction, confidence):
    if not HISTORY_FILE.exists():
        return

    try:
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
            if not isinstance(history, list):
                history = []
    except Exception:
        history = []

    for item in reversed(history):
        if item.get("filename") == filename:
            item["prediction"] = prediction
            item["confidence"] = round(confidence, 2)
            break

    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=4)
    except Exception:
        pass