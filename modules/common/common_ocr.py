import cv2
import numpy as np
from paddleocr import PaddleOCR
from modules.common.draw import draw_results


class CommonOCR:

    def __init__(self):

        self.ocr = PaddleOCR(
            use_doc_preprocessor=False,
            use_angle_cls=True,
            lang="ch"
        )

    def recognize(self, image_path):

        # 解决中文路径读取失败
        image = cv2.imdecode(
            np.fromfile(image_path, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        result = self.ocr.ocr(image_path, cls=True)

        texts = []

        if result and result[0]:

            for line in result[0]:
                box = line[0]
                text = line[1][0]
                score = line[1][1]

                texts.append(f"{text} ({score:.2f})")

                image = draw_results(
                    image,
                    box,
                    text
                )

        return image, texts


