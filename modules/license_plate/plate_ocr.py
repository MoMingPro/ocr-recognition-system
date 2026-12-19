import cv2
import re
import numpy as np
import os
import time
import uuid
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from PIL import Image, ImageDraw, ImageFont
from paddleocr import PaddleOCR
from ultralytics import YOLO
from modules.license_plate.perspective_transform import four_point_transform


class PlateOCR:

    def __init__(self):
        # YOLOv8 OBB车牌检测模型
        self.detector = YOLO(
            str(PROJECT_ROOT / "models" / "palte_models" / "best.pt")
        )

        # PaddleOCR (使用指定检测/识别模型)
        self.ocr = PaddleOCR(
            det_model_dir=str(PROJECT_ROOT / "models" / "palte_models" / "ch_PP-OCRv4_det_infer"),
            rec_model_dir=str(PROJECT_ROOT / "models" / "palte_models" / "ch_PP-OCRv4_rec_infer"),
            use_angle_cls=False,
            lang='ch',
            use_gpu=True
        )

        # 置信度阈值
        self.conf_threshold = 0.8

        # 创建调试图像保存目录
        self.debug_plate_dir = str(PROJECT_ROOT / "static" / "plate_yolo" / "debug_plate")
        self.debug_processed_dir = str(PROJECT_ROOT / "static" / "plate_yolo" / "debug_processed")
        os.makedirs(self.debug_plate_dir, exist_ok=True)
        os.makedirs(self.debug_processed_dir, exist_ok=True)

    # ==================================================
    # 温和预处理
    # ==================================================
    def preprocess_plate_light(self, plate):
        h, w = plate.shape[:2]
        # 目标高度80像素
        target_h = 80
        if h < target_h:
            scale = target_h / h
            new_w = int(w * scale)
            plate = cv2.resize(plate, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

        # 灰度化
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

        # CLAHE 轻度增强
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)

        # 转回三通道（兼容PaddleOCR输入格式）
        enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        return enhanced_bgr

    # ==================================================
    # 执行OCR并返回
    # ==================================================
    def ocr_with_confidence(self, image):
        """
        对给定图像进行OCR，返回(识别文本, 平均置信度)
        若识别失败或无文本，返回("", 0.0)
        """
        try:
            result = self.ocr.ocr(image, cls=False)
            if not result or result[0] is None:
                return "", 0.0

            all_texts = []
            all_confs = []
            for line in result[0]:
                if line is None:
                    continue
                text, conf = line[1]
                all_texts.append(text)
                all_confs.append(conf)

            if not all_texts:
                return "", 0.0

            combined_text = "".join(all_texts)
            avg_conf = sum(all_confs) / len(all_confs)
            return combined_text, avg_conf
        except Exception as e:
            print(f"OCR错误: {e}")
            return "", 0.0

    # ==================================================
    # 主识别函数
    # ==================================================
    def recognize(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            print(f"错误：无法读取图片 {image_path}")
            return None, ["未检测出车牌"]

        results = self.detector(image)
        plate_results = []
        has_any_detection = False  # 标记是否至少检测到一个OBB区域

        for result in results:
            obb = result.obb
            if obb is None:
                continue

            xyxyxyxy = obb.xyxyxyxy.cpu().numpy()
            for points in xyxyxyxy:
                has_any_detection = True
                try:
                    pts = np.array(points, dtype=np.float32)

                    # 透视变换得到正向车牌
                    plate_crop = four_point_transform(image, pts)
                    if plate_crop is None:
                        continue

                    # ========== 调试可视化：保存原始裁剪图 ==========
                    timestamp = int(time.time() * 1000)
                    unique_id = uuid.uuid4().hex[:6]
                    debug_plate_path = os.path.join(
                        self.debug_plate_dir,
                        f"{timestamp}_{unique_id}.jpg"
                    )
                    cv2.imwrite(debug_plate_path, plate_crop)
                    print(f"保存原始裁剪图: {debug_plate_path}")

                    # ========== 温和预处理 ==========
                    processed_plate = self.preprocess_plate_light(plate_crop)

                    # 保存预处理后的图像（绝对路径）
                    debug_processed_path = os.path.join(
                        self.debug_processed_dir,
                        f"{timestamp}_{unique_id}.jpg"
                    )
                    cv2.imwrite(debug_processed_path, processed_plate)
                    print(f"保存预处理图: {debug_processed_path}")

                    # ========== 先用预处理图识别 ==========
                    text_pre, conf_pre = self.ocr_with_confidence(processed_plate)

                    # ========== 置信度过滤与回退 ==========
                    if conf_pre < self.conf_threshold:
                        print(f"预处理图置信度 {conf_pre:.2f} < 阈值 {self.conf_threshold}，回退使用原始裁剪图")
                        text_raw, conf_raw = self.ocr_with_confidence(plate_crop)
                        if conf_raw > conf_pre:
                            final_text = text_raw
                            final_conf = conf_raw
                            print(f"采用原始图结果: {final_text} (置信度 {final_conf:.2f})")
                        else:
                            final_text = text_pre
                            final_conf = conf_pre
                            print(f"保持预处理图结果: {final_text} (置信度 {final_conf:.2f})")
                    else:
                        final_text = text_pre
                        final_conf = conf_pre
                        print(f"预处理图结果: {final_text} (置信度 {final_conf:.2f})")

                    # 后处理
                    final_text = self.post_process(final_text)

                    # 长度过滤
                    if len(final_text) < 7:
                        continue

                    # 绘制OBB框和文字（使用最终识别结果）
                    pts_int = pts.astype(int)
                    cv2.polylines(image, [pts_int], True, (0, 255, 0), 2)
                    x = int(pts_int[0][0])
                    y = int(pts_int[0][1])
                    image = self.draw_text(image, final_text, x, y - 35)

                    plate_results.append(final_text)
                    print("最终识别结果:", final_text)

                except Exception as e:
                    print("车牌识别错误:", e)
                    continue

        # 无有效车牌时返回提示
        if not plate_results:
            print("未检测出有效车牌")
            return image, ["未检测出车牌"]

        return image, plate_results

    # ==================================================
    # OCR后处理
    # ==================================================
    def post_process(self, text):
        if text is None:
            return ""
        text = text.upper()
        text = text.replace(" ", "")
        text = re.sub(r"[^A-Z0-9\u4e00-\u9fa5]", "", text)
        if len(text) < 7:
            return text

        province = text[0]
        city = text[1]
        suffix = text[2:]

        replace_dict = {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8"}
        for k, v in replace_dict.items():
            suffix = suffix.replace(k, v)

        text = province + city + suffix

        match = re.search(
            r"^[京津沪渝冀豫云辽黑湘皖鲁新藏川鄂桂甘晋蒙陕吉闽贵粤青苏浙赣琼]"
            r"[A-Z]"
            r"[A-Z0-9]{5,6}$",
            text
        )
        if match:
            return match.group(0)
        return text

    # ==================================================
    # 中文绘制
    # ==================================================
    def draw_text(self, image, text, x, y):
        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        font = ImageFont.truetype("simhei.ttf", 32)
        draw.text((x, y), text, font=font, fill=(255, 0, 0))
        image = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return image

