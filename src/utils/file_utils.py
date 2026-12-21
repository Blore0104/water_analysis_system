from pathlib import Path


def create_dir(path):
    """创建目录"""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_all_images(folder):
    """获取目录下所有影像"""

    exts = [".jpg", ".png", ".tif", ".tiff"]

    images = []

    for ext in exts:
        images.extend(Path(folder).glob(f"*{ext}"))

    return images