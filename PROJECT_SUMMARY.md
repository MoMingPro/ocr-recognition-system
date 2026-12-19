# OCR 智能识别系统 — 项目总结

## 一、项目概述

本项目是一个基于 **深度学习** 的 **OCR（光学字符识别）Web 应用**，支持三种识别模式：

| 模式 | 功能 |
|---|---|
| **通用 OCR** | 识别图片中所有文字信息 |
| **车牌识别** | 检测并识别中国车牌号码（YOLOv8-OBB + PaddleOCR） |
| **营业执照识别** | 提取营业执照中的结构化字段（公司名称、信用代码、法人、注册资本等） |

同时支持 **批量处理** 多张图片，导出为 TXT 文本或 Excel 表格。

---

## 二、技术栈

| 层级 | 技术 |
|---|---|
| **语言** | Python 3.10 |
| **Web 框架** | Flask 3.1.x |
| **OCR 引擎** | PaddleOCR 2.7.3 |
| **深度学习后端 (OCR)** | PaddlePaddle 2.6.2 |
| **车牌检测** | YOLOv8 OBB（Oriented Bounding Box），基于 Ultralytics 8.4.53 |
| **深度学习后端 (YOLO)** | PyTorch 2.5.1 |
| **图像处理** | OpenCV 4.8.1、NumPy 1.26.4、Pillow |
| **Excel 导出** | openpyxl |
| **前端** | Tailwind CSS（CDN）、原生 JavaScript |
| **IDE** | PyCharm（JetBrains） |

---

## 三、项目结构

```
ocr_project/
├── app.py                          # Flask 主应用入口
├── ocr_engine.py                   # 旧版 OCR 引擎（已废弃，全部注释）
├── requirements.txt                # Python 依赖列表
├── 批量生成车牌号txt文件.py          # 独立的批量车牌识别脚本
│
├── modules/                        # 核心业务模块
│   ├── __init__.py
│   ├── batch_ocr.py                # 批量 OCR 处理（组合三种引擎）
│   ├── common/
│   │   ├── __init__.py
│   │   ├── common_ocr.py           # 通用 OCR 引擎
│   │   └── draw.py                 # 绘制工具（边框 + 文字标注）
│   ├── license_plate/
│   │   ├── __init__.py
│   │   ├── plate_ocr.py            # 车牌 OCR 引擎（YOLO + PaddleOCR）
│   │   └── perspective_transform.py # 透视变换矫正
│   └── business_license/
│       ├── __init__.py
│       └── business_license_ocr.py # 营业执照 OCR 引擎
│
├── models/                         # 预训练模型文件
│   ├── ch_PP-OCRv4_det_infer/      # PaddleOCR 通用检测模型
│   ├── ch_PP-OCRv4_rec_infer/      # PaddleOCR 通用识别模型
│   ├── palte_models/
│   │   ├── best.pt                 # YOLOv8 OBB 车牌检测模型
│   │   ├── ch_PP-OCRv4_det_infer/  # 车牌专用 PaddleOCR 检测模型
│   │   └── ch_PP-OCRv4_rec_infer/  # 车牌专用 PaddleOCR 识别模型
│   └── yyzz_models/
│       ├── PP-OCRv4_mobile_det_infer/ # 营业执照专用检测模型（轻量）
│       └── ch_PP-OCRv4_rec_infer/     # 营业执照专用识别模型
│
├── static/                         # 静态资源
│   ├── uploads/                    # 用户上传的图片
│   ├── results/                    # 标注后的结果图片
│   └── plate_yolo/
│       ├── debug_plate/            # 车牌检测调试图片（原始裁剪）
│       └── debug_processed/        # 车牌检测调试图片（预处理后）
│
├── templates/
│   └── index.html                  # 单页 Web 界面
│
├── 测试文件/                        # 测试与验证脚本
│   ├── GPU验证.py                   # GPU 可用性检测
│   ├── OCR测试代码.py                # PaddleOCR 基础测试
│   ├── plate_ocr_infer.py           # 车牌 OCR 推理测试
│   ├── yolo测试.py                   # YOLO 模型加载测试
│   ├── yyzz测试.py                   # 营业执照检测测试
│   ├── numpy_cv测验.py              # OpenCV/NumPy 版本检查
│   ├── 文件检测.py                   # 模型文件存在性检查
│   └── img.png                     # 测试图片
│
└── .idea/                          # PyCharm IDE 配置
```

---

## 四、架构设计

### 4.1 模块依赖关系

```
app.py (Flask Web 层)
  ├── modules/common/common_ocr.py        ← CommonOCR
  │     └── modules/common/draw.py        ← 绘制边界框与文字
  ├── modules/license_plate/plate_ocr.py  ← PlateOCR
  │     ├── ultralytics.YOLO              ← 车牌区域检测
  │     ├── paddleocr.PaddleOCR           ← 车牌文字识别
  │     └── perspective_transform.py      ← 透视矫正
  ├── modules/business_license/           ← BusinessLicenseOCR
  │     └── business_license_ocr.py       ← 营业执照识别 + 字段提取
  └── modules/batch_ocr.py                ← BatchOCR
        ├── CommonOCR
        ├── PlateOCR
        └── BusinessLicenseOCR
```

### 4.2 各模块详解

#### `app.py` — Flask 主应用

- 启动时初始化 4 个引擎实例（CommonOCR、PlateOCR、BusinessLicenseOCR、BatchOCR）
- 提供 Web UI（`templates/index.html`）
- 暴露两个 POST 接口：
  - `/recognize` — 单张图片识别，返回带结果的 HTML
  - `/batch_recognize` — 批量识别，返回 TXT 或 Excel 文件下载
- 上传图片存储至 `static/uploads/`，结果图片存储至 `static/results/`

#### `modules/common/common_ocr.py` — 通用 OCR

- 封装 PaddleOCR，配置 `use_angle_cls=True`、`lang='ch'`
- `recognize(image_path)` 返回 `(标注图片, [文本列表])`
- 使用 `cv2.imdecode` 加载图片以支持中文路径
- 调用 `draw.py` 绘制检测框和中文文本

#### `modules/common/draw.py` — 绘制工具

- `draw_results(image, box, text)` — 在图片上绘制绿色多边形边界框
- 使用 Pillow 配合 `simhei.ttf`（黑体）渲染中文文字
- 字体路径为 `C:/Windows/Fonts/simhei.ttf`（Windows 硬编码）

#### `modules/license_plate/plate_ocr.py` — 车牌识别（最复杂模块）

**处理流程：**

1. **YOLOv8 OBB 检测** — 使用 `best.pt` 模型检测车牌区域，获取带方向的边界框
2. **透视变换矫正** — 通过 4 点透视变换将倾斜车牌矫正为正面视角
3. **图像预处理** — 缩放到 80px 高度 → 灰度化 → CLAHE 增强
4. **双路识别 + 置信度回退**：
   - 对预处理图像运行 PaddleOCR
   - 对原始裁剪也运行 PaddleOCR
   - 选择置信度更高的结果（预处理置信度 < 0.8 时回退到原始）
5. **后处理** — 大写转换、去除空格和特殊字符、字符替换（O→0, I→1, Z→2, S→5, B→8）
6. **正则验证** — 匹配中国车牌格式，最少 7 个字符
7. 保存调试图片至 `static/plate_yolo/debug_*`

#### `modules/license_plate/perspective_transform.py` — 透视变换

- `four_point_transform(image, pts)` — 4 点排序（左上→右上→右下→左下）
- 根据点间距离计算目标矩形尺寸
- 使用 `cv2.getPerspectiveTransform` + `cv2.warpPerspective` 完成变换

#### `modules/business_license/business_license_ocr.py` — 营业执照识别

- 使用轻量检测模型（`PP-OCRv4_mobile_det_infer`）+ 专用识别模型
- `recognize(image_path)` 返回 `(标注图片, {"info": 字段字典, "raw_texts": [原始文本]})`
- `extract_fields(full_text)` 使用正则表达式提取 6 个结构化字段：

| 字段 | 提取方式 |
|---|---|
| 统一社会信用代码 | 匹配 18 位字母数字组合 |
| 公司名称 | 匹配以「有限公司」或「股份有限公司」结尾的中文 |
| 法定代表人 | 匹配「法定代表人」后的 2-4 个中文字符 |
| 注册资本 | 匹配「注册资本」后的金额（如「1000万元」） |
| 成立日期 | 匹配「YYYY年MM月DD日」格式 |
| 经营范围 | 提取「经营范围」到「登记机关」之间的文本（截断 120 字符） |

- 支持跨平台中文字体回退（Windows / Linux / macOS）

#### `modules/batch_ocr.py` — 批量处理

- 组合 CommonOCR、PlateOCR、BusinessLicenseOCR 三个引擎
- `process_folder(folder_path, mode, export_format)` 遍历图片并委派给对应引擎
- `export_to_txt(results, output_path)` — 写入格式化文本文件
- `export_to_excel(results, output_path)` — 使用 openpyxl 生成 .xlsx，根据模式动态生成表头

---

## 五、模型文件说明

### 5.1 通用模型
| 模型 | 路径 | 用途 |
|---|---|---|
| `ch_PP-OCRv4_det_infer` | `models/ch_PP-OCRv4_det_infer/` | 通用文字检测 |
| `ch_PP-OCRv4_rec_infer` | `models/ch_PP-OCRv4_rec_infer/` | 通用文字识别 |

### 5.2 车牌专用模型
| 模型 | 路径 | 用途 |
|---|---|---|
| `best.pt` | `models/palte_models/best.pt` | YOLOv8 OBB 车牌区域检测 |
| `ch_PP-OCRv4_det_infer` | `models/palte_models/ch_PP-OCRv4_det_infer/` | 车牌文字检测（微调） |
| `ch_PP-OCRv4_rec_infer` | `models/palte_models/ch_PP-OCRv4_rec_infer/` | 车牌文字识别（微调） |

### 5.3 营业执照专用模型
| 模型 | 路径 | 用途 |
|---|---|---|
| `PP-OCRv4_mobile_det_infer` | `models/yyzz_models/PP-OCRv4_mobile_det_infer/` | 营业执照文字检测（轻量） |
| `ch_PP-OCRv4_rec_infer` | `models/yyzz_models/ch_PP-OCRv4_rec_infer/` | 营业执照文字识别（微调） |

---

## 六、运行方式

### 环境要求

- Python 3.10
- NVIDIA GPU + CUDA（推荐，模型配置为 `use_gpu=True`）
- Windows（部分路径硬编码，如 `C:/Windows/Fonts/simhei.ttf`）

### 安装依赖

```bash
pip install -r requirements.txt
# 如需 GPU 加速，请安装 paddlepaddle-gpu 替代 paddlepaddle
```

### 启动应用

```bash
python app.py
```

应用默认运行在 `http://0.0.0.0:5000`。

### 使用方法

1. 浏览器打开 `http://localhost:5000`
2. 选择识别模式：通用 OCR / 车牌识别 / 营业执照
3. 上传图片（点击或拖拽）
4. 点击「开始识别」
5. 查看结果：标注图片 + 提取的文字信息
6. 批量模式：点击批量按钮，选择模式和导出格式（TXT/Excel），选择多张图片，下载汇总结果

---

## 七、API 接口

| 接口 | 方法 | 说明 |
|---|---|---|
| `/` | GET | 返回 Web 界面 |
| `/recognize` | POST | 单张图片识别，返回 HTML 结果 |
| `/batch_recognize` | POST | 批量图片识别，返回文件下载 |

---

## 八、设计亮点

1. **模块化架构** — 三种识别模式各自独立封装，BatchOCR 通过组合模式复用
2. **双路回退策略** — 车牌识别中同时使用预处理图像和原始图像做 OCR，取置信度高者
3. **透视变换矫正** — 利用 YOLOv8 OBB 的 4 点检测结果进行精确矫正
4. **结构化字段提取** — 营业执照使用正则表达式提取 6 个关键业务字段
5. **调试可视化** — 车牌检测自动保存中间过程图片，便于问题排查
6. **多格式导出** — 批量结果支持 TXT 和 Excel 两种导出格式
7. **响应式 UI** — 基于 Tailwind CSS 构建，适配桌面和移动端

---

## 九、已知限制

- 字体路径硬编码为 Windows 路径（`C:/Windows/Fonts/simhei.ttf`），跨平台需调整
- 车牌识别脚本 `批量生成车牌号txt文件.py` 引用了旧版 API（`batch_recognize`），与当前模块接口不兼容
- `ocr_engine.py` 为已废弃的旧版代码，可考虑移除
- 部分测试脚本使用硬编码路径，需根据实际环境修改
