import json
import os
import sys
import tkinter as tk
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageOps


ANNOTATION_EXTENSIONS = {".json", ".xml"}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAX_DISPLAY_SIDE = 1600
MAX_LABEL_TEXTS = 120


@dataclass(frozen=True)
class AnnotationRecord:
    image_id: str
    path: Path
    ann_type: str


def discover_annotations(ann_dir: str | Path) -> list[AnnotationRecord]:
    """Build a lightweight index from annotation filenames only."""
    records_by_id: dict[str, AnnotationRecord] = {}
    priority = {"json": 0, "xml": 1}

    with os.scandir(ann_dir) as entries:
        for entry in entries:
            if not entry.is_file():
                continue

            path = Path(entry.path)
            ext = path.suffix.lower()
            if ext not in ANNOTATION_EXTENSIONS:
                continue

            ann_type = ext.lstrip(".")
            image_id = path.stem
            record = AnnotationRecord(image_id=image_id, path=path, ann_type=ann_type)
            existing = records_by_id.get(image_id)
            if existing is None or priority[ann_type] < priority[existing.ann_type]:
                records_by_id[image_id] = record

    return sorted(records_by_id.values(), key=lambda record: record.image_id.lower())


class VOCViewer:
    def __init__(self, root, image_dir, ann_dir, max_display_side=MAX_DISPLAY_SIDE):
        self.root = root
        self.image_dir = Path(image_dir)
        self.ann_dir = Path(ann_dir)
        self.max_display_side = max_display_side
        self.records = discover_annotations(self.ann_dir)
        self.current_index = 0
        self.max_index = len(self.records) - 1

        if not self.records:
            messagebox.showerror("错误", "未找到任何 JSON 或 XML 标注文件！")
            self.root.quit()
            return

        self.root.title("数据集标注查看器")
        self.root.geometry("1100x850")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.status_var = tk.StringVar()
        self.index_label = tk.Label(root, text=f"图像索引 (0-{self.max_index}):")
        self.index_label.pack(pady=(8, 2))

        self.index_entry = tk.Entry(root, width=18, justify="center")
        self.index_entry.pack(pady=2)
        self.index_entry.insert(0, "0")

        self.button_frame = tk.Frame(root)
        self.button_frame.pack(pady=6)

        self.prev_button = tk.Button(self.button_frame, text="上一张", command=self.show_prev)
        self.prev_button.pack(side=tk.LEFT, padx=5)

        self.next_button = tk.Button(self.button_frame, text="下一张", command=self.show_next)
        self.next_button.pack(side=tk.LEFT, padx=5)

        self.show_button = tk.Button(self.button_frame, text="显示", command=self.show_image)
        self.show_button.pack(side=tk.LEFT, padx=5)

        self.status_label = tk.Label(root, textvariable=self.status_var, anchor="w", justify="left")
        self.status_label.pack(fill=tk.X, padx=10, pady=(0, 4))

        self.fig, self.ax = plt.subplots(figsize=(10, 7), dpi=100)
        self.fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.94)
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.root.bind("<Return>", lambda _event: self.show_image())
        self.root.bind("<Left>", lambda _event: self.show_prev())
        self.root.bind("<Right>", lambda _event: self.show_next())

        self.show_image()

    def load_image_and_annotations(self, record: AnnotationRecord):
        bboxes, labels, image_hint = self.load_annotations(record)
        image_path = self.resolve_image_path(record, image_hint)
        img, scale_x, scale_y = self.load_display_image(image_path)
        scaled_bboxes = [
            [xmin * scale_x, ymin * scale_y, xmax * scale_x, ymax * scale_y]
            for xmin, ymin, xmax, ymax in bboxes
        ]
        return img, scaled_bboxes, labels, image_path

    def load_annotations(self, record: AnnotationRecord):
        if record.ann_type == "json":
            return self.load_labelme_annotations(record.path)
        return self.load_voc_annotations(record.path)

    def load_labelme_annotations(self, ann_path: Path):
        with ann_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        bboxes = []
        labels = []
        for shape in data.get("shapes", []):
            if shape.get("shape_type") != "rectangle":
                continue

            label = shape.get("label")
            points = shape.get("points") or []
            if label is None or len(points) < 2:
                continue

            try:
                xs = [float(point[0]) for point in points]
                ys = [float(point[1]) for point in points]
            except (TypeError, ValueError, IndexError):
                continue

            bboxes.append([min(xs), min(ys), max(xs), max(ys)])
            labels.append(str(label))

        return bboxes, labels, data.get("imagePath")

    def load_voc_annotations(self, ann_path: Path):
        tree = ET.parse(ann_path)
        root = tree.getroot()
        bboxes = []
        labels = []

        for obj in root.findall("object"):
            label = obj.findtext("name")
            bbox = obj.find("bndbox")
            if label is None or bbox is None:
                continue

            try:
                xmin = float(bbox.findtext("xmin"))
                ymin = float(bbox.findtext("ymin"))
                xmax = float(bbox.findtext("xmax"))
                ymax = float(bbox.findtext("ymax"))
            except (TypeError, ValueError):
                continue

            bboxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)

        return bboxes, labels, root.findtext("filename")

    def resolve_image_path(self, record: AnnotationRecord, image_hint: str | None = None) -> Path:
        candidates = []
        if image_hint:
            hint_path = Path(image_hint)
            if hint_path.is_absolute():
                candidates.append(hint_path)
            else:
                candidates.extend(
                    [
                        self.image_dir / hint_path,
                        self.image_dir / hint_path.name,
                        record.path.parent / hint_path,
                    ]
                )

        candidates.extend(self.image_dir / f"{record.image_id}{ext}" for ext in IMAGE_EXTENSIONS)

        for path in candidates:
            if path.exists():
                return path

        with os.scandir(self.image_dir) as entries:
            image_id_lower = record.image_id.lower()
            for entry in entries:
                if not entry.is_file():
                    continue
                path = Path(entry.path)
                if path.stem.lower() == image_id_lower and path.suffix.lower() in IMAGE_EXTENSIONS:
                    return path

        raise FileNotFoundError(f"未找到图像文件：{record.image_id}")

    def load_display_image(self, image_path: Path):
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGB")

            original_width, original_height = image.size
            image.thumbnail((self.max_display_side, self.max_display_side), Image.Resampling.LANCZOS)
            display_width, display_height = image.size
            img = np.asarray(image).copy()

        scale_x = display_width / original_width
        scale_y = display_height / original_height
        return img, scale_x, scale_y

    def plot_image_with_bboxes(self, img, bboxes, labels, record: AnnotationRecord, image_path: Path):
        self.ax.clear()
        self.ax.imshow(img)

        colors = plt.colormaps["tab10"]
        for i, (bbox, label) in enumerate(zip(bboxes, labels)):
            xmin, ymin, xmax, ymax = bbox
            color = colors(i % 10 / 9)
            rect = plt.Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                linewidth=2,
                edgecolor=color,
                facecolor="none",
            )
            self.ax.add_patch(rect)
            if i < MAX_LABEL_TEXTS:
                self.ax.text(
                    xmin,
                    max(0, ymin - 8),
                    label,
                    color=color,
                    fontsize=9,
                    weight="bold",
                    bbox={"facecolor": "white", "alpha": 0.55, "edgecolor": "none", "pad": 1},
                )

        self.ax.set_axis_off()
        self.ax.set_title(
            f"{self.current_index}/{self.max_index}  {record.image_id}  "
            f"({record.ann_type.upper()}, {len(bboxes)} boxes)"
        )
        self.canvas.draw_idle()

        skipped_labels = max(0, len(labels) - MAX_LABEL_TEXTS)
        suffix = f"；标注文字过多，已省略 {skipped_labels} 个文字" if skipped_labels else ""
        self.set_status(f"当前图像：{image_path.name}；标注：{record.path.name}{suffix}")

    def parse_index(self):
        raw = self.index_entry.get().strip()
        if not raw:
            self.show_warning("请输入索引。")
            return None
        if len(raw) > 12:
            self.show_warning(f"索引过长，请输入 0 到 {self.max_index} 之间的数字。")
            self.reset_index_entry()
            return None

        try:
            idx = int(raw)
        except ValueError:
            self.show_warning("请输入有效的数字索引。")
            self.reset_index_entry()
            return None

        if idx < 0 or idx > self.max_index:
            clipped = min(max(idx, 0), self.max_index)
            self.show_warning(f"索引超出范围，已调整为 {clipped}。")
            self.set_index_entry(clipped)
            return clipped

        return idx

    def show_image(self):
        idx = self.parse_index()
        if idx is None:
            return

        self.current_index = idx
        record = self.records[self.current_index]
        try:
            img, bboxes, labels, image_path = self.load_image_and_annotations(record)
            self.plot_image_with_bboxes(img, bboxes, labels, record, image_path)
        except FileNotFoundError as e:
            self.set_status(str(e))
            messagebox.showerror("错误", str(e))
        except json.JSONDecodeError as e:
            self.set_status(f"JSON 解析失败：{record.path.name}")
            messagebox.showerror("错误", f"JSON 解析失败：{record.path}\n{e}")
        except ET.ParseError as e:
            self.set_status(f"XML 解析失败：{record.path.name}")
            messagebox.showerror("错误", f"XML 解析失败：{record.path}\n{e}")
        except Exception as e:
            self.set_status(f"显示失败：{record.image_id}")
            messagebox.showerror("错误", f"显示失败：{record.path}\n{e}")

    def show_prev(self):
        if self.current_index <= 0:
            self.set_status("已经是第一张。")
            return

        self.current_index -= 1
        self.set_index_entry(self.current_index)
        self.show_image()

    def show_next(self):
        if self.current_index >= self.max_index:
            self.set_status("已经是最后一张。")
            return

        self.current_index += 1
        self.set_index_entry(self.current_index)
        self.show_image()

    def set_index_entry(self, idx: int):
        self.index_entry.delete(0, tk.END)
        self.index_entry.insert(0, str(idx))

    def reset_index_entry(self):
        self.set_index_entry(self.current_index)

    def set_status(self, text: str):
        self.status_var.set(text)

    def show_warning(self, text: str):
        self.set_status(text)
        messagebox.showwarning("提示", text)

    def close(self):
        plt.close(self.fig)
        self.root.destroy()
        self.root.quit()


def main():
    if len(sys.argv) >= 3:
        image_dir = sys.argv[1]
        ann_dir = sys.argv[2]
    else:
        image_dir = r"G:\Alelx\datasets\A_train_augmented\A_train\images"
        ann_dir = r"G:\Alelx\datasets\A_train_augmented\A_train\annotations"

    if not os.path.exists(image_dir) or not os.path.exists(ann_dir):
        print("请将路径设置为有效的数据集路径！")
        print(f"图像目录：{image_dir}")
        print(f"标注目录：{ann_dir}")
        return

    root = tk.Tk()
    VOCViewer(root, image_dir, ann_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
