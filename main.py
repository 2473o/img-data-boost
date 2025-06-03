from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from typing import Dict, List
import albumentations as A
import cv2
import os

from tqdm import tqdm
from params import Config
from utils.voc import load_voc_annotation, save_voc_annotation
from model import BBox


def apply_transform_and_save(combo, image, bboxes: List[BBox], labels: List[str], config: Config):
    suffix = "_".join(name for name, _ in combo)
    transforms = [t for _, t in combo]

    transform = A.Compose(transforms, bbox_params=A.BboxParams(format="pascal_voc", label_fields=["category_ids"]))

    augmented = transform(image=image, bboxes=bboxes, category_ids=labels)
    aug_img = augmented["image"]
    aug_bboxes = augmented["bboxes"]
    aug_labels = augmented["category_ids"]

    save_name = f"{config.image_name}_{suffix}"
    dest_images_dir = os.path.join(config.dest, "images")
    dest_annotations_dir = os.path.join(config.dest, "annotations")

    os.makedirs(dest_images_dir, exist_ok=True)
    os.makedirs(dest_annotations_dir, exist_ok=True)
    img_save_path = os.path.join(dest_images_dir, f"{save_name}.{config.image_type}")
    xml_save_path = os.path.join(dest_annotations_dir, f"{save_name}.xml")

    cv2.imwrite(img_save_path, aug_img)
    save_voc_annotation(xml_save_path, f"{save_name}.{config.image_type}", aug_img.shape, aug_bboxes, aug_labels)


def generate_all_transform_combinations(
    distortions: Dict[str, A.BasicTransform], image: any, bboxes: List[BBox], labels: List[str], config: Config
) -> None:
    images_dir = os.path.join(config.dest, "images")
    annotations_dir = os.path.join(config.dest, "annotations")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(annotations_dir, exist_ok=True)

    combos = []
    for r in range(1, len(distortions) + 1):
        combos.extend(list(permutations(distortions.items(), r)))

    with ThreadPoolExecutor() as executor:
        list(
            tqdm(
                executor.map(lambda combo: apply_transform_and_save(combo, image, bboxes, labels, config), combos),
                total=len(combos),
            )
        )


if __name__ == "__main__":
    cfg = Config()

    dir_path = "./src/2025dog/images"
    for filename in os.listdir(dir_path):
        # 获取文件名和后缀
        name, ext = os.path.splitext(filename)

        cfg.image_name = name
        cfg.image_type = ext.replace(".", "")

        image = cv2.imread(cfg.image_path())
        bboxes, labels = load_voc_annotation(cfg.xml_path())

        distortions = {
            "elastic": A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=20, p=1.0),
            "grid": A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
            "optical": A.OpticalDistortion(distort_limit=0.5, shift_limit=0.05, p=1.0),
            "perspective": A.Perspective(scale=(0.05, 0.1), p=1.0),
        }

        generate_all_transform_combinations(distortions, image, bboxes, labels, cfg)
