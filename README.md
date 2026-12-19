# OCR 智能识别系统

基于 Flask、PaddleOCR 和 YOLOv8-OBB 的 OCR Web 应用，支持：

- **通用 OCR**：识别图片中的文字。
- **车牌识别**：YOLOv8-OBB 定位车牌，透视变换矫正后使用 PaddleOCR 识别。
- **营业执照识别**：识别并抽取统一社会信用代码、公司名称、法定代表人、注册资本、成立日期、经营范围等字段。
- **批量处理**：批量识别图片并导出 TXT 或 Excel。

详细架构和实现说明见 [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)。

## 运行环境

- Python 3.10
- Windows（部分字体路径为 Windows 字体目录；其他平台可按需调整）
- NVIDIA GPU + CUDA（模型配置默认使用 GPU）
- 主要依赖见 [requirements.txt](requirements.txt)

## 安装与启动

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 如需 GPU 加速，请按照 PaddlePaddle 官方说明安装 paddlepaddle-gpu
python app.py
```

启动后访问 `http://localhost:5000`。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `app.py` | Flask Web 应用入口 |
| `modules/` | 通用 OCR、车牌识别、营业执照识别和批量处理模块 |
| `models/` | 通用 OCR、车牌和营业执照模型文件 |
| `templates/index.html` | 单页 Web 界面 |
| `requirements.txt` | Python 依赖 |
| `PROJECT_SUMMARY.md` | 详细项目总结 |

## 说明

- 仓库不包含测试脚本、测试图片、上传图片、识别结果图片和本地 IDE 配置。
- `static/uploads`、`static/results` 和 `static/plate_yolo` 由程序运行时自动创建。
- 第三方库和预训练模型遵循各自的许可证。
