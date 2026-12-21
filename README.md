# SeedWatch

**面向小规模育苗实验的 AI 多模态生长监测与分析平台**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)
![PlantCV](https://img.shields.io/badge/PlantCV-4.11-2E8B57)
![Status](https://img.shields.io/badge/status-in%20development-orange)

SeedWatch 将固定相机拍摄的育苗图像、环境传感器数据和 Web 可视化整合到同一平台，持续记录幼苗生长状态，并为环境变化与视觉生长指标之间的关联分析提供数据基础。

项目最终由 **Web 可视化、Backend、Vision 和 SQLite 数据存储** 组成。当前仓库已包含 Web 界面原型和可运行的 Vision 定位模块，正在向完整端到端系统推进。

## 项目预览

<table>
<tr>
<td width="55%">
<img src="docs/assets/web-dashboard.png" alt="SeedWatch Web 仪表盘原型">
</td>
<td width="45%">
<img src="Vision/data/results/localization_demo/grid_rois.png" alt="Vision 3×3 育苗布局与九个 ROI">
</td>
</tr>
<tr>
<td><sub><b>Web：</b>当前静态仪表盘原型，使用演示数据，尚未接入 Backend。</sub></td>
<td><sub><b>Vision：</b>合成全景图上的标记校正、布局定位与 9 个 ROI。</sub></td>
</tr>
</table>

> Web 界面目前处于视觉原型阶段，页面内保留试用的 NOVA 品牌和模拟数据；SeedWatch 业务页面、真实接口与数据绑定将在后续迭代中完成。

## 项目目标

- 采集并管理育苗实验的连续图像。
- 将全景图自动定位到 3×3 共 9 个独立育苗单元。
- 提取 Green Coverage、Projected Area、Mean Hue、Plant Pixel Count 等视觉表型指标。
- 采集温度、空气湿度、光照和土壤湿度等环境数据。
- 建立环境数据与视觉生长指标的时间序列关联。
- 通过 Web 展示生长趋势、实验对比、设备状态和异常事件。

第一阶段以萝卜芽苗为主要实验对象，定位为育苗实验辅助监测平台，不以自动灌溉、疾病诊断或环境自动控制为目标。

## 系统架构

```mermaid
flowchart LR
    CAM[俯拍相机] --> API[Backend · FastAPI]
    SEN[环境传感器] --> API
    API -->|图像路径与配置| VIS[Vision · Python 模块]
    VIS -->|结构化结果与可视化路径| API
    API --> DB[(SQLite)]
    DB --> WEB[Web 可视化]
    API --> WEB
```

Vision 作为 Backend 内部 Python 模块直接调用，不单独部署 HTTP 服务，也不直接写 SQLite。Backend 负责实验、图片、设备、环境数据和业务结果的持久化及 API；Frontend 只面向 Backend 获取数据。

## 当前进展

| 部分 | 状态 | 说明 |
| --- | --- | --- |
| Web 界面原型 | 已有原型 | 根目录 [index.html](index.html)，响应式深色仪表盘；当前为静态模拟数据 |
| Backend API | 规划中 | 计划使用 FastAPI，管理实验、图片、环境数据、Vision 调用和 SQLite |
| Vision M1 | 已实现 | 图像读取、ArUco 检测、固定参考与方向标记分类 |
| Vision M2 | 已实现 | Homography 校正、3×3 布局姿态估计、9 个标准化 ROI |
| Vision M3 | 规划中 | OpenCV / PlantCV 植物分割、二值 Mask、Overlay |
| Vision M4 | 规划中 | 视觉表型指标与分割质量控制 |
| Vision M5 | 规划中 | Backend 集成、结果结构与持久化 |
| 环境传感器 | 规划中 | 温度、空气湿度、光照、土壤湿度采集与展示 |
| 需求文档 | 已有草案 | [需求规格说明书](docs/01-requirements/requirements-specification.md) |

Vision 当前已通过合成场景验证代码链路，但尚未用真实俯拍照片和实测参数完成最终标定。

## 快速体验

### Web 界面原型

直接用浏览器打开根目录的 [index.html](index.html)。页面目前不依赖 Backend 或构建工具，图表、设备状态、资源占用和事件日志由前端演示脚本模拟。

也可以从仓库根目录启动静态服务器：

```bash
python -m http.server 8000
```

然后访问 `http://localhost:8000/`。当前 Web 原型仅用于展示界面方向，不代表真实采集或分析结果。

### Vision 定位模块

需要 Python 3.12。推荐使用 uv：

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

激活虚拟环境后运行合成演示：

```bash
python -m Vision.demo_localization
```

运行测试：

```bash
python -m pytest Vision/tests -q
```

演示会输出标记检测、透视校正、9 个 ROI 和 JSON 摘要。完整的安装方式、API、配置参数和状态说明见 **[Vision 使用说明](Vision/README.md)**。

> `requirements.txt` 当前用于 Vision 及其科学计算依赖。Backend、传感器服务等新增模块的依赖将在对应代码落地后纳入项目环境说明。

## 仓库结构

```text
.
├── README.md                              # 项目总览（本文件）
├── index.html                             # Web 仪表盘静态原型
├── requirements.txt                       # 当前 Vision 依赖清单
├── docs/
│   ├── assets/
│   │   └── web-dashboard.png              # Web 原型预览
│   └── 01-requirements/
│       └── requirements-specification.md  # 需求规格说明书
└── Vision/
    ├── README.md                          # Vision 安装、使用与配置
    ├── calibration/                       # ArUco 检测与图像校正
    ├── layout/                            # 网格定位与 ROI 生成
    ├── data/results/localization_demo/    # 合成定位演示输出
    ├── tests/                             # 自动化测试
    ├── config.py                          # 字典、尺度、网格参数
    ├── pipeline.py                        # 定位主流程
    ├── synthetic.py                       # 合成场景生成器
    └── demo_localization.py               # 演示入口
```

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [Vision 使用说明](Vision/README.md) | Vision 环境安装、演示命令、Python API、配置与结果状态 |
| [需求规格说明书](docs/01-requirements/requirements-specification.md) | SeedWatch 项目背景、定位、目标和边界 |
| [Web 界面原型](index.html) | 当前仪表盘页面源文件 |

Vision 的设计原则、坐标系统、标记布置和分阶段验收标准由项目 Vision 设计方案维护；后续将随代码一起归档到 `docs/02-design/`。

## 开发路线

- [x] 需求规格草案与视觉模块设计方案。
- [x] Web 仪表盘静态原型。
- [x] Vision M1：图像读取、ArUco 检测与标记分类。
- [x] Vision M2：相机校正、3×3 布局定位与 9 个 ROI。
- [ ] Vision M3：植物区域分割、Mask 与 Overlay。
- [ ] Vision M4：表型指标与质量控制。
- [ ] Backend：FastAPI、实验与图片管理、环境数据、Vision 调用。
- [ ] Web：接入真实 API，展示实验、图像、环境与生长趋势。
- [ ] 系统联调：Camera → Backend → Vision → SQLite → Web。

## 说明

- 当前仓库中的合成图片和 Web 模拟数据仅用于开发验证与界面展示。
- Vision 的参数必须在真实育苗装置、真实相机和打印标记上重新测量、标定和测试。
- 在完成真实数据验证前，不应将演示输出用于科研结论或生产决策。
