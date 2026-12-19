import re
import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BusinessLicenseOCR:
    def __init__(self):
        self.ocr = PaddleOCR(
            det_model_dir=str(PROJECT_ROOT / "models" / "yyzz_models" / "PP-OCRv4_mobile_det_infer"),
            rec_model_dir=str(PROJECT_ROOT / "models" / "yyzz_models" / "ch_PP-OCRv4_rec_infer"),
            use_angle_cls=False,
            lang="ch",
            use_gpu=True
        )
        # 初始化中文字体
        self.font = self._get_chinese_font()

    def _get_chinese_font(self, size=20):
        """获取中文字体，若找不到则返回 None"""
        possible_paths = [
            "C:/Windows/Fonts/simhei.ttf",  # Windows 黑体
            "C:/Windows/Fonts/msyh.ttc",  # Windows 微软雅黑
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",  # Linux 文泉驿
            "/System/Library/Fonts/PingFang.ttc",  # macOS
            "./simhei.ttf",  # 当前目录备选
        ]
        for path in possible_paths:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except:
                    continue
        print("警告：未找到中文字体，将不绘制中文标签")
        return None

    def recognize(self, image_path):
        # OCR 识别
        result = self.ocr.ocr(image_path, cls=True)

        # 读取原图
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")

        all_texts = []
        raw_lines = []

        if result and result[0]:
            for line in result[0]:
                box = line[0]  # 坐标
                text = line[1][0]  # 识别文字
                score = line[1][1]  # 置信度
                all_texts.append(text)
                raw_lines.append(f"{text} ({score:.2f})")

                # 绘制检测框
                pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(image, [pts], True, (0, 255, 0), 2)

                # 绘制中文标签（使用 PIL）
                if self.font is not None and text:
                    try:
                        # 将 OpenCV 图像转为 PIL
                        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                        draw = ImageDraw.Draw(img_pil)
                        # 坐标转换为整数
                        x, y = int(box[0][0]), int(box[0][1])
                        draw.text((x, y - 20), text, font=self.font, fill=(0, 0, 255))
                        # 转回 OpenCV
                        image = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                    except Exception as e:
                        print(f"绘制中文标签失败: {e}")

        # 抽取结构化字段
        full_text = "".join(all_texts)
        print("\n===== 完整识别文本 =====")
        print(full_text)
        print("=======================\n")

        info = self.extract_fields(full_text)
        return image, {"info": info, "raw_texts": raw_lines}

    def extract_fields(self, text):
        result = {}
        # 1. 统一社会信用代码
        credit_match = re.search(r'[0-9A-Z]{18}', text)
        if credit_match:
            result["credit_code"] = credit_match.group()
        # 2. 企业名称
        name_match = re.search(r'名称([^注册资本]+(?:有限公司|股份有限公司))(?=注册资本|$)', text)
        if not name_match:
            name_match = re.search(r'([\u4e00-\u9fa5]+(?:有限公司|股份有限公司))', text)
        if name_match:
            result["company_name"] = name_match.group(1).strip()
        # 3. 法定代表人
        legal_match = re.search(
            r'法定代表人([\u4e00-\u9fa5]{2,4})(?=[^\u4e00-\u9fa5]|注册资本|成立日期|营业期限|经营范围|$)', text)
        if not legal_match:
            legal_match = re.search(r'法定代表人([\u4e00-\u9fa5]{2,4})(?![注资成营经])', text)
        if legal_match:
            result["legal_person"] = legal_match.group(1)
        # 4. 注册资本
        capital_match = re.search(
            r'注册资本([\u4e00-\u9fa5\d\.]+?(?:万|万元|元整|人民币))(?=[^\u4e00-\u9fa5\d\.万万元整人民币]|$)', text)
        if not capital_match:
            capital_match = re.search(r'注册资本([\u4e00-\u9fa5\d\.]+(?:万|万元))', text)
        if capital_match:
            result["capital"] = capital_match.group(1).strip()
        # 5. 成立日期
        date_match = re.search(r'成立日期(\d{4}年\d{1,2}月\d{1,2}日)', text)
        if date_match:
            result["establish_date"] = date_match.group(1)
        # 6. 经营范围
        scope_match = re.search(r'经营范围(.+?)登记机关', text)
        if scope_match:
            scope = scope_match.group(1).strip()
            result["business_scope"] = scope[:120] + ('...' if len(scope) > 120 else '')

        return result
