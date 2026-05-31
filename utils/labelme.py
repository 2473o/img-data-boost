import json
from typing import List, Tuple
from log import logger


def load_labelme_annotation(json_path: str) -> Tuple[List[List[int]], List[str]]:
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        bboxes, labels = [], []
        shapes = data.get("shapes", [])
        if not shapes:
            logger.warning(f"No shapes found in {json_path}")

        for shape in shapes:
            if shape.get("shape_type") != "rectangle":
                logger.warning(f"Skipping non-rectangle shape in {json_path}: {shape.get('shape_type')}")
                continue

            points = shape.get("points")
            label = shape.get("label")
            if not points or label is None:
                logger.error(f"Missing points or label in shape in {json_path}")
                continue

            try:
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                xmin = int(min(xs))
                ymin = int(min(ys))
                xmax = int(max(xs))
                ymax = int(max(ys))
                bboxes.append([xmin, ymin, xmax, ymax])
                labels.append(label)
            except (ValueError, IndexError) as e:
                logger.error(f"Error parsing shape points in {json_path}: {str(e)}")
                continue

        logger.info(f"Loaded {len(bboxes)} objects from {json_path}")
        return bboxes, labels
    except (json.JSONDecodeError, OSError) as e:
        logger.error(f"Failed to parse JSON file {json_path}: {str(e)}")
        raise


def save_labelme_annotation(
    path: str,
    filename: str,
    image_shape: Tuple[int, int, int],
    bboxes: List[List[int]],
    labels: List[str],
) -> None:
    height, width = image_shape[0], image_shape[1]
    shapes = []

    for label, box in zip(labels, bboxes):
        x1, y1, x2, y2 = map(int, box)
        shapes.append(
            {
                "label": label,
                "score": None,
                "points": [
                    [float(x1), float(y1)],
                    [float(x2), float(y1)],
                    [float(x2), float(y2)],
                    [float(x1), float(y2)],
                ],
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
                "kie_linking": [],
            }
        )

    data = {
        "version": "4.0.0-beta.5",
        "flags": {},
        "shapes": shapes,
        "imagePath": filename,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
