import cv2


def read_image(path):
    """读取图片"""
    return cv2.imread(str(path))


def save_image(path, image):
    """保存图片"""
    cv2.imwrite(str(path), image)