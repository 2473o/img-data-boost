import lxml.etree as ET
from typing import List, Tuple, Dict


def load_voc_annotation(xml_path: str) -> Tuple[List[List[int]], List[str]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    bboxes, labels = [], []
    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        xmin = int(bbox.find("xmin").text)
        ymin = int(bbox.find("ymin").text)
        xmax = int(bbox.find("xmax").text)
        ymax = int(bbox.find("ymax").text)
        label = obj.find("name").text
        bboxes.append([xmin, ymin, xmax, ymax])
        labels.append(label)
    return bboxes, labels


def save_voc_annotation(
    path: str, filename: str, image_shape: Tuple[int, int, int], bboxes: List[List[int]], labels: List[str]
) -> None:
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(image_shape[1])
    ET.SubElement(size, "height").text = str(image_shape[0])
    ET.SubElement(size, "depth").text = str(image_shape[2])

    for label, box in zip(labels, bboxes):
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = label
        bndbox = ET.SubElement(obj, "bndbox")
        x1, y1, x2, y2 = map(int, box)
        ET.SubElement(bndbox, "xmin").text = str(x1)
        ET.SubElement(bndbox, "ymin").text = str(y1)
        ET.SubElement(bndbox, "xmax").text = str(x2)
        ET.SubElement(bndbox, "ymax").text = str(y2)

    ET.ElementTree(root).write(path, pretty_print=True)
