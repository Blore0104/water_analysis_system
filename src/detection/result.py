"""
DetectionResult

统一检测结果对象
"""


class DetectionResult:

    def __init__(
        self,
        image_name,
        class_id,
        class_name,
        confidence,
        pixel_bbox
    ):

        self.image_name = image_name

        self.class_id = class_id

        self.class_name = class_name

        self.confidence = confidence

        self.pixel_bbox = pixel_bbox

        # 后面第四章使用
        self.geo_bbox = None

        self.center = None

        self.area = None

    def to_dict(self):

        return {

            "image": self.image_name,

            "class_id": self.class_id,

            "class_name": self.class_name,

            "confidence": round(self.confidence, 4),

            "pixel_bbox": self.pixel_bbox,

            "geo_bbox": self.geo_bbox,

            "center": self.center,

            "area": self.area
        }

    def __str__(self):

        return str(self.to_dict())