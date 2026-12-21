from src.utils.config import Config
from src.utils.file_utils import get_all_images
from src.utils.logger import logger

cfg = Config()

print(cfg.get("detect", "imgsz"))

logger.info("工具模块测试成功")

images = get_all_images("data/input")

print(images)