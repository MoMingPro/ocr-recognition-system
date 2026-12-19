import os
import uuid
import cv2
import tempfile
import shutil
from flask import Flask, render_template, request, send_file, after_this_request

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["FLAGS_use_mkldnn"] = "0"

from modules.common.common_ocr import CommonOCR
from modules.license_plate.plate_ocr import PlateOCR
from modules.business_license.business_license_ocr import BusinessLicenseOCR
from modules.batch_ocr import BatchOCR

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

# 初始化模型
print("=" * 50)
print("正在加载模型...")
print("=" * 50)

ocr_engine = CommonOCR()
print("通用OCR加载完成")

plate_engine = PlateOCR()
print("车牌OCR加载完成")

business_engine = BusinessLicenseOCR()
print("营业执照OCR加载完成")

batch_engine = BatchOCR()
print("批量OCR模块加载完成")

print("=" * 50)
print("系统启动成功")
print("=" * 50)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/recognize", methods=["POST"])
def recognize():
    try:
        file = request.files.get("image")
        mode = request.form.get("mode")

        if not file or file.filename == "":
            return "未选择图片文件"

        filename = str(uuid.uuid4()) + ".jpg"
        upload_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(upload_path)

        print(f"\n收到图片: {upload_path}，识别模式: {mode}")

        if mode == "common":
            result_img, texts = ocr_engine.recognize(upload_path)
            template_vars = {"texts": texts, "mode": mode}
        elif mode == "plate":
            result_img, texts = plate_engine.recognize(upload_path)
            if not texts:
                return "未检测出车牌"
            template_vars = {"texts": texts, "mode": mode}
        elif mode == "business_license":
            result_img, data = business_engine.recognize(upload_path)
            business_info = data.get("info", {})
            raw_texts = data.get("raw_texts", [])
            template_vars = {
                "business_info": business_info,
                "raw_texts": raw_texts,
                "mode": mode
            }
        else:
            return "未知识别模式"

        result_filename = "result_" + filename
        result_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)
        cv2.imencode(".jpg", result_img)[1].tofile(result_path)

        print("识别完成，结果图片已保存")
        template_vars["result_image"] = "/" + result_path.replace("\\", "/")

        return render_template("index.html", **template_vars)

    except Exception as e:
        print("系统错误:", e)
        return f"<h2>系统运行错误</h2><p>{str(e)}</p>"


@app.route("/batch_recognize", methods=["POST"])
def batch_recognize():
    temp_dir = None
    try:
        mode = request.form.get("mode")
        export_type = request.form.get("export_type", "").strip().lower()  # 规范化为小写
        files = request.files.getlist("images")

        print(f"批量识别 - 模式: {mode}, 导出类型: {export_type}")  # 调试日志

        if not files:
            return "未上传任何图片"

        # 根据导出类型确定扩展名和导出函数
        if export_type == "txt":
            file_ext = "txt"
            use_excel = False
        elif export_type == "excel":
            file_ext = "xlsx"
            use_excel = True
        else:
            return f"不支持的导出类型: {export_type}"

        # 保存文件到临时目录
        temp_dir = tempfile.mkdtemp()
        saved_paths = []
        for file in files:
            if file and file.filename:
                safe_filename = os.path.basename(file.filename)
                save_path = os.path.join(temp_dir, safe_filename)
                file.save(save_path)
                saved_paths.append(save_path)

        if not saved_paths:
            return "没有有效的图片文件"

        # 调用批量处理
        results, _ = batch_engine.process_folder(temp_dir, mode, export_type)

        # 导出文件（使用正确的扩展名和导出函数）
        output_file = os.path.join(temp_dir, f"batch_result.{file_ext}")
        if use_excel:
            batch_engine.export_to_excel(results, output_file)
        else:
            batch_engine.export_to_txt(results, output_file)

        # 清理临时目录
        @after_this_request
        def cleanup(response):
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
            return response

        download_name = f"ocr_results.{file_ext}"
        return send_file(output_file, as_attachment=True, download_name=download_name)

    except Exception as e:
        print("批量识别错误:", e)
        import traceback
        traceback.print_exc()
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
        return f"批量识别失败: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
