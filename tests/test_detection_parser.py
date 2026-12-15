"""BabyToys detection parsing without model inference or external services."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from typing import Any

import pytest
from PIL import Image


from ftn_detects_baby_toys import detection
from ftn_detects_baby_toys.config import ITEM_COLUMNS, BabyToysConfig
from ftn_detects_baby_toys.detection import detect_baby_toys_items, parse_baby_toys_items_output


def generation_result(payload: Any, confidence: float = 0.8) -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False)
    return {"text": text, "token_details": [{"text": char, "logprob": math.log(confidence), "start": index, "end": index + 1} for index, char in enumerate(text)]}


def test_parse_baby_toys_items_output() -> None:
    payload = [["baby toys", " Stacking  Cup Toy ", "stacking cups"], ["baby toys", "STACKING CUP TOY", "stacking cups"]]
    parsed = parse_baby_toys_items_output(generation_result(payload))
    assert len(parsed) == 1
    assert parsed[0]["baby_group"] == "baby toys"
    assert parsed[0]["item_name"] == "stacking cup toy" and parsed[0]["simple_name"] == "stacking cups"
    assert parsed[0]["item_confidence"] == pytest.approx(0.8)


@pytest.mark.parametrize("payload", [[["baby toys", "rattle"]], [["baby toys", "rattle", None]], {"items": []}, [["invalid", "rock", "rock"]]])
def test_invalid_detections_are_errors(payload: Any) -> None:
    with pytest.raises(ValueError):
        parse_baby_toys_items_output(generation_result(payload))
        
        
def test_empty_detection_and_fallback_name() -> None:
    assert parse_baby_toys_items_output(generation_result([])) == []
    parsed = parse_baby_toys_items_output(generation_result([["baby toys", "rattle", "unknown"]]))
    assert parsed[0]["simple_name"] == "rattle"


def test_truncated_reply_with_complete_items_is_rejected() -> None:
    text = '[["baby toys","rattle","rattle"],["baby toys","plush toy","plush toy"'
    with pytest.raises(ValueError):
        parse_baby_toys_items_output({"text": text, "token_details": []})


def test_truncated_reply_without_complete_item_is_error() -> None:
    with pytest.raises(ValueError):
        parse_baby_toys_items_output({"text": '[["baby toys","te', "token_details": []})


def test_generation_error_is_preserved() -> None:
    with pytest.raises(ValueError, match="CUDA out of memory"):
        parse_baby_toys_items_output({"text": "", "error": "CUDA out of memory"})


def test_corrupt_image_does_not_discard_valid_images(tmp_path: Path) -> None:
    bad, good = tmp_path / "bad.png", tmp_path / "good.png"
    bad.write_bytes(b"not an image")
    with Image.new("RGB", (20, 20), "red") as image:
        image.save(good)
    generation = generation_result([["baby toys", "rattle", "rattle"]])
    qwen = SimpleNamespace(generate_batch=Mock(return_value=[generation]))
    outputs = detection.run_qwen_detection(qwen, [bad, good], BabyToysConfig(qwen_batch_size=2))
    assert "Image preparation failed" in outputs[str(bad.resolve())]["error"]
    assert outputs[str(good.resolve())] == generation
    qwen.generate_batch.assert_called_once()
    
    
def test_detection_preserves_source_metadata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "baby_toys.jpg"
    output = generation_result([["baby toys", "stacking cup toy", "stacking cups"]])
    monkeypatch.setattr(detection, "run_qwen_detection", lambda *args: {str(path.resolve()): output})
    items, images = detect_baby_toys_items(None, [path], BabyToysConfig())
    assert items.loc[0, "object_number"] == 1 and items.loc[0, "simple_name"] == "stacking cups"
    assert items.loc[0, "sam_status"] == "pending"
    assert images.loc[0, "objects_detected"] == 1 and images.loc[0, "status"] == "ok"
    assert set(items.columns) == set(ITEM_COLUMNS) and not any("seconds" in name for name in items)
