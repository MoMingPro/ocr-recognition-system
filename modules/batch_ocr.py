# modules/batch_ocr.py
import os
import re
from modules.common.common_ocr import CommonOCR
from modules.license_plate.plate_ocr import PlateOCR
from modules.business_license.business_license_ocr import BusinessLicenseOCR


class BatchOCR:
    def __init__(self):
        self.common_ocr = CommonOCR()
        self.plate_ocr = PlateOCR()
        self.business_ocr = BusinessLicenseOCR()

    def process_folder(self, folder_path, mode, export_format="txt"):
        supported_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(supported_ext)]
        results = []

        for file in files:
            img_path = os.path.join(folder_path, file)
            try:
                if mode == 'common':
                    _, texts = self.common_ocr.recognize(img_path)
                    data = {"texts": texts}
                elif mode == 'plate':
                    _, texts = self.plate_ocr.recognize(img_path)
                    data = {"texts": texts}
                else:  # business_license
                    _, data_dict = self.business_ocr.recognize(img_path)
                    data = data_dict  # 包含 info 和 raw_texts
                results.append({
                    "filename": file,
                    "data": data
                })
            except Exception as e:
                results.append({
                    "filename": file,
                    "error": str(e)
                })
        return results, export_format

    def export_to_txt(self, results, output_path):
        with open(output_path, 'w', encoding='utf-8') as f:
            for res in results:
                f.write(f"文件: {res['filename']}\n")
                if 'error' in res:
                    f.write(f"错误: {res['error']}\n\n")
                    continue
                data = res['data']
                if 'texts' in data:  # common/plate 模式
                    f.write("识别文字:\n")
                    for text in data['texts']:
                        f.write(f"{text}\n")
                else:  # business_license 模式
                    info = data.get('info', {})
                    f.write("营业执照结构化信息:\n")
                    for key, val in info.items():
                        f.write(f"{key}: {val}\n")
                    f.write("原始识别文本:\n")
                    for raw in data.get('raw_texts', []):
                        f.write(f"{raw}\n")
                f.write("\n" + "=" * 50 + "\n\n")

    def export_to_excel(self, results, output_path):
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "OCR结果"
        # 根据模式确定表头（先判断第一个非错误结果）
        first_valid = next((r for r in results if 'error' not in r), None)
        if not first_valid:
            ws.append(["文件名", "错误信息"])
            for res in results:
                ws.append([res['filename'], res.get('error', '')])
            wb.save(output_path)
            return

        if 'texts' in first_valid['data']:  # common/plate
            ws.append(["文件名", "识别文字列表"])
            for res in results:
                if 'error' in res:
                    ws.append([res['filename'], f"错误: {res['error']}"])
                else:
                    texts_str = "、".join(res['data']['texts'])
                    ws.append([res['filename'], texts_str])
        else:  # business_license
            # 收集所有可能的字段
            field_names = set()
            for res in results:
                if 'error' not in res:
                    info = res['data'].get('info', {})
                    field_names.update(info.keys())
            field_names = sorted(field_names)
            header = ["文件名"] + list(field_names) + ["原始识别文本"]
            ws.append(header)
            for res in results:
                if 'error' in res:
                    ws.append([res['filename'], f"错误: {res['error']}"])
                    continue
                info = res['data'].get('info', {})
                row = [res['filename']]
                for fname in field_names:
                    row.append(info.get(fname, ""))
                # 原始文本拼成字符串
                raw_texts = res['data'].get('raw_texts', [])
                row.append("\n".join(raw_texts))
                ws.append(row)
        wb.save(output_path)
