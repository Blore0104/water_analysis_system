"""
detector.py

YOLO模型管理

功能：
1. 加载YOLO模型
2. 提供统一预测接口
"""

from ultralytics import YOLO


class Detector:
    """
    YOLO检测器
    """

    def __init__(self, model_path: str):
        """
        初始化模型

        Parameters
        ----------
        model_path : str
            best.pt路径
        """

        print("=" * 60)
        print("正在加载YOLO模型...")
        print(model_path)

        self.model = YOLO(model_path)

        print("模型加载完成")
        print("=" * 60)

    def predict(
        self,
        image_path,
        imgsz=960,
        conf=0.35,
        iou=0.45,
        device=0
    ):
        """
        YOLO预测
        """

        results = self.model.predict(
            source=image_path,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            verbose=False,
            save=False
        )

        return results