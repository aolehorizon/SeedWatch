# SeedWatch Vision

SeedWatch 2.0 的视觉定位模块，使用 **Python、OpenCV、NumPy、PlantCV** 将固定相机俯拍的育苗全景图转换为可量化的单元数据。

当前版本完成方案中的 **M1 标记检测** 与 **M2 相机校正、3×3 布局定位、ROI 提取**。植物分割与表型指标属于后续阶段。

> **注意：** 仓库内默认配置面向合成育苗场景，用于验证算法流程。分析真实照片前，需要按照实物测量结果修改 `Vision/config.py`。

![3×3 育苗布局与九个 ROI](Vision/data/results/localization_demo/grid_rois.png)

## 功能概览

- 检测并分类 ArUco 固定参考标记与布局方向标记。
- 使用 Homography 将相机图像校正到全局平面坐标系。
- 由两个方向标记恢复整个 3×3 育苗布局的平移和旋转。
- 生成 `Unit 01`～`Unit 09` 共 9 个 ROI，并统一为 `256×256` 图像。
- 对标记缺失、几何不一致、ROI 越界等异常返回明确状态。
- 提供合成全景图、演示脚本和自动化测试，无需真实照片即可验证定位流程。

当前**尚未实现**：

- OpenCV / PlantCV 植物区域分割与二值 Mask。
- Green Coverage、Projected Area、Mean Hue、Plant Pixel Count。
- Mask / Overlay 输出及完整分析质量评估。
- Backend 集成、结果持久化和 SQLite 写入。
- SAM、YOLO Seg、U-Net 等深度学习分割方案。

## 环境要求

- Python 3.12
- [uv](https://docs.astral.sh/uv/)（推荐）或 Python 自带的 `venv` + `pip`
- Windows、Linux 或 macOS

主要依赖版本：

| 依赖 | 版本 |
| --- | --- |
| PlantCV | 4.11.4 |
| opencv-python | 4.11.0.86 |
| NumPy | 2.4.6 |
| SciPy | 1.15.3 |
| pytest | 9.2.0 |

## 安装

### 方式一：uv（推荐）

在项目根目录执行：

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

激活环境：

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

### 方式二：venv + pip

确保当前 `python` 为 3.12：

```bash
python -m venv .venv
```

激活环境：

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

安装依赖：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 快速开始

以下命令均在**已激活虚拟环境**的项目根目录执行。

### 运行合成场景演示

```bash
python -m Vision.demo_localization
```

默认合成布局原点为 `(114, 80) mm`，顺时针旋转 `4°`。可自定义仅用于合成场景的参数和输出目录：

```bash
python -m Vision.demo_localization \
  --origin-x 114 \
  --origin-y 80 \
  --rotation 4 \
  --output Vision/data/results/my_demo
```

PowerShell 中也可以写成一行：

```powershell
python -m Vision.demo_localization --origin-x 114 --origin-y 80 --rotation 4 --output Vision/data/results/my_demo
```

正常运行时，摘要包含：

```json
{
  "status": "success",
  "detected_marker_ids": [1, 2, 3, 4, 10, 11],
  "rotation_deg": 3.9489,
  "origin_mm": [113.9909, 80.1822],
  "reprojection_error_px": 0.2074
}
```

### 演示输出

默认输出到 `Vision/data/results/localization_demo/`，该路径相对于仓库根目录。

| 文件 | 内容 |
| --- | --- |
| `original_synthetic_camera.png` | 带透视的合成相机画面 |
| `synthetic_global_board.png` | 合成参考平面，不是相机实拍图 |
| `detected_markers.png` | 标记检测结果；绿色为固定参考，橙色为方向标记，红色为未配置 ID |
| `registered.png` | Homography 校正后的全局图像 |
| `grid_rois.png` | 9 个育苗单元的定位边界与编号 |
| `units/unit_XX/roi.png` | 各单元标准化后的 `256×256` BGR ROI |
| `results.json` | 标记、校正、网格姿态、单元状态及警告 |

`results.json` 中的 `synthetic_truth` 仅用于合成演示，与算法恢复出的姿态进行对照，不属于真实测量结果。

### 运行测试

```bash
python -m pytest Vision/tests -q
```

测试覆盖：

- 合成全景图全部标记检测。
- 正常透视、平移和旋转下的完整定位。
- 缺失一个固定参考标记时继续完成校正。
- 可用固定参考标记不足时明确失败。
- ROI 越界时不输出伪造图像。
- 非法 ArUco 字典和重复标记 ID 配置校验。

## Python API

### 完整定位流程

`analyze_frame()` 接收已解码的 BGR NumPy 图像，返回 `LocalizationResult`：

```python
from Vision.config import VisionConfig
from Vision.pipeline import analyze_frame
from Vision.preprocessing import load_image

config = VisionConfig()
image = load_image("path/to/panorama.png")
result = analyze_frame(image, config)

print(result.status)
print(result.markers.detected_ids)
print(result.registration.reprojection_error_px)
print(result.grid.rotation_deg)
print(result.grid.origin_mm)

for unit in result.units:
    print(unit.unit_id, unit.status)
    if unit.image is not None:
        # unit.image: 256×256×3 BGR ndarray
        pass

summary = result.to_dict()
```

输入图像只读，Vision 不会覆盖原始文件。`load_image()` 在文件不存在或解码失败时抛出异常。

`result.to_dict()` 返回可直接序列化为 JSON 的摘要，不包含图像数组。真实分析可自行保存 `result.registration.registered_image`、`unit.image` 和 JSON 摘要。

`Vision.demo_localization.save_artifacts()` 面向演示脚本，会向 JSON 加入 `synthetic_truth`，不应用于真实数据的正式输出。

### 分阶段调用

```python
from Vision.calibration import classify_markers, detect_markers, register_image
from Vision.layout import detect_grid, generate_rois

markers = detect_markers(image, config)
classified = classify_markers(markers, config)
registration = register_image(image, classified.markers, config)

if registration.status == "success":
    grid = detect_grid(registration.registered_image, config)
    units = generate_rois(registration.registered_image, grid, config)
```

| 接口 | 职责 |
| --- | --- |
| `Vision.calibration.detect_markers` | 检测全部 ArUco，返回 ID 和四角点 |
| `Vision.calibration.classify_markers` | 划分固定参考、方向标记和未知 ID |
| `Vision.calibration.register_image` | 计算 Homography，生成校正图像 |
| `Vision.layout.detect_grid` | 估计布局平移和旋转 |
| `Vision.layout.generate_rois` | 计算 ROI 多边形并标准化图像 |
| `Vision.pipeline.analyze_frame` | 串联流程并汇总整体状态 |

## 配置说明

所有物理长度单位为毫米（mm），角度单位为度。配置集中在 `Vision/config.py` 的 `VisionConfig`。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `dictionary_name` | `DICT_4X4_50` | 打印标记与检测必须使用同一 ArUco 字典 |
| `reference_marker_ids` | `(1, 2, 3, 4)` | 实验区域外围固定参考标记 |
| `reference_marker_centers_mm` | `(40,40)` 等四点 | 固定参考标记中心的实测全局坐标 |
| `reference_marker_size_mm` | `36` | 固定参考标记黑色外框边长 |
| `global_width_mm` / `global_height_mm` | `520` / `440` | 全局校正画布的物理范围 |
| `pixels_per_mm` | `2.0` | 校正画布比例，默认输出 `1040×880 px` |
| `orientation_marker_ids` | `(10, 11)` | 固定在育苗布局基座上的两个方向标记 |
| `orientation_marker_local_centers_mm` | `(0,-18)`、`328,0` | 方向标记中心在布局局部坐标系中的位置 |
| `orientation_marker_size_mm` | `24` | 方向标记边长 |
| `rows` / `cols` | `3` / `3` | 行列数，共 9 个育苗单元 |
| `pot_size_mm` / `pot_gap_mm` | `90` / `20` | 育苗盆边长及相邻盆净间距 |
| `roi_size_px` | `256` | 标准化 ROI 宽高 |
| `max_registration_error_px` | `4.0` | Homography 最大允许重投影 RMS 误差 |
| `max_relative_marker_distance_error` | `0.08` | 两方向标记间距最大相对误差 |

### 坐标与编号约定

- 全局坐标原点位于校正画布左上角，X 向右，Y 向下。
- 固定参考标记默认与全局轴对齐。若实物标记旋转粘贴，应实测四个角点，不能只填写中心位置。
- 育苗布局局部原点位于 3×3 网格外边界左上角；局部 X 沿列方向，局部 Y 沿行方向。
- `GridPose.rotation_deg` 正值为图像坐标中的顺时针旋转。
- `unit_01`～`unit_09` 按从左到右、从上到下编号，与任何 ArUco ID 无关。
- 至少需要 2 个固定参考标记完成校正；默认 4 个中缺失 1 个仍可继续，但会记录警告。
- 两个方向标记必须同时检出，才能确定布局方向并生成 ROI。

### 接入真实场景前

默认参数只用于合成验证。真实部署前应测量并配置：

- 相机分辨率、安装高度和视角。
- ArUco 字典、标记 ID、打印尺寸和实际粘贴方向。
- 固定参考标记的全局位置。
- 方向标记相对育苗盘的位置和朝向。
- 育苗盆边长 `L`、相邻盆间距 `G`。
- 实际需要的 ROI 标准尺寸、模糊与曝光阈值。

## 结果状态

整体 `status`：

| 状态 | 含义 |
| --- | --- |
| `success` | 校正、网格定位和全部 9 个 ROI 成功 |
| `partial_success` | 部分完成，例如网格需要复核或部分 ROI 失败 |
| `failed` | 校正或网格定位失败，无法得到完整定位结果 |

常见警告与阶段状态：

| 状态 / 警告 | 含义 |
| --- | --- |
| `insufficient_reference_markers` | 可用固定参考标记少于 2 个，校正失败 |
| `reference_marker_missing` | 部分固定参考标记缺失，但剩余标记足够完成校正 |
| `homography_reprojection_error_too_high` | 角点与配置几何不一致，校正失败 |
| `missing_orientation_markers` | 方向标记不完整，网格定位失败 |
| `orientation_marker_distance_mismatch` | 两方向标记间距异常，网格标记为 `needs_review` |
| `roi_out_of_bounds` / `roi_has_invalid_area` | 单个 ROI 失败，此时 `unit.image` 为 `None` |
| `unexpected_marker_ids` | 画面中出现未配置的 ArUco ID |

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── docs/
│   └── 01-requirements/
│       └── requirements-specification.md
└── Vision/
    ├── calibration/
    │   ├── marker_detector.py       # ArUco 检测与分类
    │   └── image_registration.py    # Homography 与图像校正
    ├── layout/
    │   ├── grid_detector.py         # 布局平移、旋转估计
    │   └── roi_generator.py         # ROI 计算与标准化
    ├── data/
    │   ├── sample_images/           # 设计过程占位素材
    │   └── results/
    │       └── localization_demo/   # 合成演示输出
    ├── tests/
    │   └── test_localization.py
    ├── config.py                    # 标记、尺度、网格与阈值
    ├── schemas.py                   # 阶段结果数据结构
    ├── exceptions.py                # 领域异常
    ├── preprocessing.py             # 图像读取
    ├── synthetic.py                 # 合成场景生成器
    ├── pipeline.py                  # 定位主流程
    └── demo_localization.py         # 演示入口
```

## 路线图

- [x] M1：图像读取、ArUco 检测、标记分类。
- [x] M2：Homography 校正、3×3 布局定位、9 个 ROI。
- [ ] M3：OpenCV / PlantCV 分割、统一二值 Mask、Overlay。
- [ ] M4：Green Coverage、Projected Area、Mean Hue、Plant Pixel Count 与质量控制。
- [ ] M5：Backend 调用接口、结果持久化与端到端集成。

详细设计见 [`docs/01-requirements/requirements-specification.md`](docs/01-requirements/requirements-specification.md) 及项目设计文档。

## 说明

- 合成场景只验证代码链路与几何关系，不代表真实育苗场景下的定位或分割精度。
- 真实数据应在获得人工标注 Mask 后，使用 IoU、Dice、Precision、Recall 评价分割效果。
- 在完成真实照片与实测参数验证前，不应将默认配置下的输出用于科研结论或生产决策。
