import os
import cv2
import matplotlib.pyplot as plt
import albumentations as A

from params import Config, LabelType
from utils.labelme import load_labelme_annotation, save_labelme_annotation
from utils.voc import load_voc_annotation, save_voc_annotation

cfg = Config()
cfg.base = "."
cfg.dataset = "A_train"
cfg.image_name = "frame_00002"
cfg.image_type = "jpg"
cfg.label_type = LabelType.JSON

if cfg.label_type == LabelType.JSON:
    ann_path = os.path.join(cfg.source, "label", f"{cfg.image_name}.json")
    bboxes, labels = load_labelme_annotation(ann_path)
else:
    ann_path = os.path.join(cfg.source, "annotations", f"{cfg.image_name}.xml")
    bboxes, labels = load_voc_annotation(ann_path)

print(f"Loaded {len(bboxes)} bboxes, labels: {labels}")

img_path = os.path.join(cfg.source, "Image", f"{cfg.image_name}.{cfg.image_type}")
img = cv2.imread(img_path)

vis = img.copy()
for box, label in zip(bboxes, labels):
    x1, y1, x2, y2 = box
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.title(f"{cfg.image_name} - {len(bboxes)} bboxes")
plt.axis("off")
plt.show()

transform = A.Compose(
    [
        A.OneOf(
            [
                A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=1.0),
                A.GridDistortion(num_steps=5, p=1.0),
                A.OpticalDistortion(p=1.0),
                A.Perspective(scale=(0.05, 0.1), p=1.0),
            ],
            p=1.0,
        )
    ],
    bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["category_ids"]),
)

aug = transform(image=img, bboxes=bboxes, category_ids=labels)
aug_img = aug["image"]
aug_bboxes = aug["bboxes"]
aug_labels = aug["category_ids"]

for box, label in zip(aug_bboxes, aug_labels):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(aug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(aug_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(aug_img, cv2.COLOR_BGR2RGB))
plt.title(f"{cfg.image_name} - augmented - {len(aug_bboxes)} bboxes")
plt.axis("off")
plt.show()

save_name = f"{cfg.image_name}_distorted"
dest_images_dir = os.path.join(cfg.dest, "images")
dest_annotations_dir = os.path.join(cfg.dest, "annotations")
os.makedirs(dest_images_dir, exist_ok=True)
os.makedirs(dest_annotations_dir, exist_ok=True)

img_save_path = os.path.join(dest_images_dir, f"{save_name}.{cfg.image_type}")
cv2.imwrite(img_save_path, aug_img)
print(f"Saved image to {img_save_path}")

ann_ext = "json" if cfg.label_type == LabelType.JSON else "xml"
ann_save_path = os.path.join(dest_annotations_dir, f"{save_name}.{ann_ext}")

if cfg.label_type == LabelType.JSON:
    save_labelme_annotation(ann_save_path, f"{save_name}.{cfg.image_type}", aug_img.shape, aug_bboxes, aug_labels)
else:
    save_voc_annotation(ann_save_path, f"{save_name}.{cfg.image_type}", aug_img.shape, aug_bboxes, aug_labels)

print(f"Saved annotation to {ann_save_path}")

if cfg.label_type == LabelType.JSON:
    bboxes2, labels2 = load_labelme_annotation(ann_save_path)
else:
    bboxes2, labels2 = load_voc_annotation(ann_save_path)

assert len(aug_bboxes) == len(bboxes2), f"Bbox count mismatch: {len(aug_bboxes)} != {len(bboxes2)}"
assert list(aug_labels) == labels2, f"Labels mismatch: {list(aug_labels)} != {labels2}"
print("Roundtrip verification passed!")
