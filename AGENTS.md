# AGENTS.md — airdrop-calibration AI 智能体指南

本文件面向在 `airdrop-calibration` 子仓工作的 AI 智能体，提供架构边界、验证命令与写作规范。动手前先核对任务与工作区改动；用户指令优先，实现事实以当前源码为准。

## 项目概览

- **职责**：离线相机内参、视频/遥测时间差与手眼外参标定工具（运行时仅依赖 NumPy 与 OpenCV，SciPy 仅供合成测试）。
- **工具链**：Python >= 3.14，依赖统一使用 `uv` 管理。
- **核心入口**：`airdrop_calibration/cli.py` 为唯一命令行解析入口；工作流模块暴露 `build_config` 与 `main`，不自行实现命令行解析。

## 常用检查命令

```bash
uv run python -m pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
```

- 离线测试使用合成几何与受控文件输入，不替代真实设备采集与标定精度验收；运行时不得引入 SciPy、YOLO 或 RapidOCR 依赖。

## 架构与操作边界

- **独立解耦**：不得导入主仓 `airdrop`、任务控制器、YOLO 或 RapidOCR。
- **契约与数值回归**：保留飞行目录读取与 `camera_calib.json` 输出契约及默认数学/坐标约定；调整算法须附带独立数值期望或合成回归测试。
- **先征求同意**：安装新工具或依赖（仅使用 `uv`）；重写远端 Git 历史。

## 编码、文档与提交规范

- **语言与格式**：所有文档、代码注释、docstring 与提交摘要统一使用中文（代码标识符、API 名称与命令除外）；类型标注使用现代写法（`X | None`、内置泛型）；文本文件统一使用 LF 换行。
- **常规工程注释与文档**：遵循常规软件工程开发规范（如 PEP 257），简洁客观地说明当前设计意图、关键不变量、接口契约与失败边界；不写会话式叙事、历史排错流水账或临时阶段代号。
- **禁止出现本机文件与本机环境信息**：代码注释、docstring、项目文档及 Git 提交信息中，不得包含本机绝对路径、个人目录、私有/临时文件、特定主机硬件参数或单机一次性测试计数与跑分；示例统一使用占位路径。
- **Git 提交**：一个逻辑改动一个提交，使用约定式提交前缀与简洁中文摘要，仅描述改动内容与工程原因。

## 参考文档

- 数据与文件契约：[`docs/contracts.md`](docs/contracts.md)
- 标定算法与 OpenCV 边界说明：[`docs/calibration_opencv.md`](docs/calibration_opencv.md)
- 迁移与历史说明：[`MIGRATION.md`](MIGRATION.md)
