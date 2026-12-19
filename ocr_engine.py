# import re
# import cv2
# from paddleocr import PaddleOCR
#
#
# class OCREngine:
#
#     def __init__(self):
#         self.ocr = PaddleOCR(use_angle_cls=True, lang='ch')
#
#     # =========================
#     # 通用OCR
#     # =========================
#     def general_ocr(self, img_path):
#         result = self.ocr.ocr(img_path, cls=True)
#
#         texts = []
#         for line in result[0]:
#             texts.append(line[1][0])
#
#         return texts, result
#
#     # =========================
#     # 发票识别
#     # =========================
#     def invoice_ocr(self, img_path):
#         texts, _ = self.general_ocr(img_path)
#         full_text = " ".join(texts)
#
#         data = {
#             "invoice_no": self._extract(r"发票号码[:：]?\s*(\w+)", full_text),
#             "date": self._extract(r"(\d{4}-\d{2}-\d{2})", full_text),
#             "amount": self._extract(r"(\d+\.?\d*)", full_text),
#         }
#
#         return data, texts
#
#     # =========================
#     # 证件识别
#     # =========================
#     def idcard_ocr(self, img_path):
#         texts, _ = self.general_ocr(img_path)
#         full_text = " ".join(texts)
#
#         data = {
#             "name": self._extract(r"姓名[:：]?\s*([\u4e00-\u9fa5]+)", full_text),
#             "id": self._extract(r"(\d{17}[\dXx])", full_text),
#         }
#
#         return data, texts
#
#     # =========================
#     # 车牌OCR（新增核心）
#     # =========================
#     def plate_ocr(self, plate_img):
#         result = self.ocr.ocr(plate_img, cls=True)
#
#         text = ""
#         for line in result[0]:
#             text += line[1][0]
#
#         # 中国车牌正则
#         match = re.search(
#             r"([京津沪渝冀豫云辽黑湘皖鲁新藏川鄂桂甘晋蒙陕吉闽贵粤青苏浙赣琼]"
#             r"[A-Z][A-Z0-9]{5})",
#             text
#         )
#
#         return {
#             "raw_text": text,
#             "plate": match.group(0) if match else text
#         }
#
#     # =========================
#     # 工具函数
#     # =========================
#     def _extract(self, pattern, text):
#         match = re.search(pattern, text)
#         return match.group(1) if match else None
