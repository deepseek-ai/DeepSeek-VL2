"""Decode the model's visual-grounding coordinates as data."""

import json
import re


def parse_grounding_boxes(response):
    """Return (label, box) pairs for valid normalized rectangles."""
    refs = re.findall(r"<\|ref\|>(.*?)<\|/ref\|>", response, flags=re.DOTALL)
    detections = re.findall(r"<\|det\|>(.*?)<\|/det\|>", response, flags=re.DOTALL)
    if not refs or len(refs) != len(detections):
        return []

    boxes = []
    for label, detection in zip(refs, detections):
        try:
            coordinates = json.loads(detection)
        except (ValueError, RecursionError):
            continue
        if not isinstance(coordinates, list):
            continue
        for box in coordinates:
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(value) is not int or not 0 <= value <= 999
                       for value in box)
                or box[0] > box[2]
                or box[1] > box[3]
            ):
                continue
            boxes.append((label, box))
    return boxes
