"""
detector.py

YOLO模型管理

功能：
1. 加载YOLO模型
2. 提供统一预测接口
"""

class Detector:
    """
    YOLO检测器（Legacy 非商用 AGPL-3.0 组件）
    """

    def __init__(self, model_path: str):
        """
        初始化模型

        Parameters
        ----------
        model_path : str
            best.pt路径
        """
        from src.engines.registry import LicenseComplianceError, get_license_policy

        if get_license_policy() == "commercial_compliant":
            raise LicenseComplianceError(
                "许可证门禁拦截：当前 license_policy=commercial_compliant，"
                "严禁加载 legacy YOLOv8（AGPL-3.0，models/best.pt）与 import ultralytics"
            )
        # 惰性导入：顶层导入本模块不会触发 ultralytics 导入
        from ultralytics import YOLO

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