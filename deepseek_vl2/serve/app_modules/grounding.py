"""Decode the model's visual-grounding coordinates as data."""

import json
import re


def parse_grounding_boxes(response):
    """Return (label, box) pairs for valid normalized rectangles."""
    # Match complete, adjacent label/detection groups, not independent lists.
    # A single unpaired token must not shift or discard otherwise valid pairs.
    # Prevent an unfinished group from consuming a subsequent complete group.
    content = r"((?:(?!<\|/?(?:ref|det)\|>).)*)"
    pair = re.compile(
        r"<\|ref\|>" + content + r"<\|/ref\|>\s*"
        r"<\|det\|>" + content + r"<\|/det\|>",
        flags=re.DOTALL,
    )
    boxes = []
    for match in pair.finditer(response):
        label, detection = match.groups()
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

