import os
from pydantic import BaseModel
from enum import Enum

class LabelType(Enum):
    XML = "xml"
    JSON = "json"

class Config(BaseModel):
    base: str = r"D:\\project\\img-data-boost\\"
    output: str = r"D:\\project\\img-data-boost\\result"

    dataset: str = "A_train"
    image_type: str = "jpg"
    image_name: str = "frame_00002"

    images_dir: str = "Image"
    annotations_dir: str = "label"

    label_type: LabelType = LabelType.JSON

    @property
    def source(self) -> str:
        return os.path.join(self.base, self.dataset)

    @property
    def image_dir(self) -> str:
        return os.path.join(self.source, self.images_dir)

    @property
    def annotation_dir(self) -> str:
        return os.path.join(self.source, self.annotations_dir)

    @property
    def dest(self) -> str:
        return os.path.join(self.output, self.dataset)

    def image_path(self) -> str:
        return os.path.join(self.image_dir, f"{self.image_name}.{self.image_type}")

    def xml_path(self) -> str:
        return os.path.join(self.annotation_dir, f"{self.image_name}.xml")

    def json_path(self) -> str:
        return os.path.join(self.annotation_dir, f"{self.image_name}.json")

    def annotation_path(self) -> str:
        if self.label_type == LabelType.JSON:
            return self.json_path()
        return self.xml_path()
