import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def draw_results(image, box, text):
    box = np.array(box).astype(int)

    # 画检测框
    cv2.polylines(
        image,
        [box],
        True,
        (0, 255, 0),
        2
    )

    x, y = box[0]

    # OpenCV 转 PIL
    image_pil = Image.fromarray(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )

    draw = ImageDraw.Draw(image_pil)

    # 中文字体
    font = ImageFont.truetype(
        "C:/Windows/Fonts/simhei.ttf",
        30
    )

    # 绘制中文
    draw.text(
        (x, y - 35),
        text,
        font=font,
        fill=(255, 0, 0)
    )

    # PIL 转 OpenCV
    image = cv2.cvtColor(
        np.array(image_pil),
        cv2.COLOR_RGB2BGR
    )

    return image
