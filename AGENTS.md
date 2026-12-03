# AGENTS.md — 本地 AI Coding CLI 开发指南

本文件用于指导本地 AI 编程助手（Claude Code / Gemini CLI / Codex CLI 等）理解项目边界、数据契约与开发约束。

## 1. 核心架构原则

1. **三段式解耦**：
   - `identifier`（识别整理）、`pricing`（查价/比价库）、`publisher`（真机上架）之间严禁直接耦合，必须通过 `data/` 下的标准 SQLite 数据库或标准化 JSON/CSV 进行数据交换。
2. **强制人工确认卡点（Human-in-the-Loop）**：
   - **安全红线**：`publisher` 模块在执行发布动作前，必须校验商品状态是否为 `approved`。严禁绕过 `reviewer` 直接将大模型生成的结果自动发布到闲鱼公域。
   - 默认提供 `dry_run`（仅打印操作步骤）与 `save_draft`（闲鱼存草稿箱）模式，调试阶段严禁直接点“确认发布”。
3. **反风控约束（Publisher）**：
   - 真机操作必须加入随机延迟（例如操作间隔 `random.uniform(1.2, 3.5)` 秒，单品发布间隔 `15~45` 秒）。
   - 优先通过控件文本/ResourceId（`uiautomator2`）定位，避免写死屏幕绝对坐标，以便适配不同分辨率或闲鱼小版本更新。

## 2. 技术栈约定

- **语言**：Python 3.10+
- **真机控制**：`uiautomator2` + `adb`（针对华为 P40 EMUI / HarmonyOS 2~4）
- **图像处理与条码**：`opencv-python` / `Pillow` + `pyzbar`（JAN 条码识别）
- **数据存储**：`sqlite3`（或 `SQLAlchemy`）+ `pandas`（导出核对表）
- **确认界面（可选）**：前期用终端富文本确认（`rich`）或极简本地 Web（`streamlit` / `FastAPI` + HTML），做到“看图+改价+一键回车确认”。
- **配置管理**：所有 API Key、ADB 设备号通过 `.env` 读取，严禁硬编码密钥。

## 3. 推荐给 AI CLI 的分阶段指令

开发时请按以下顺序推进，每次只专注完成一个 Phase 并附带单元测试或 `--dry-run` 验证：

1. **Step 1 — 初始化数据层与状态机**：根据 `docs/schema.md` 在 `src/models.py` 实现 SQLite 表结构与状态流转方法。
2. **Step 2 — 跑通 P40 真机连接与闲鱼草稿发布（最急需求）**：在 `src/publisher/` 实现基于 `uiautomator2` 的闲鱼 App 打开、传图、填标题描述、填价格、存草稿/发布流程，先用 1 条测试数据跑通。
3. **Step 3 — 实现上架前确认工具**：在 `src/reviewer/` 实现本地核对工具，展示图片路径、标题、文案、建议价格，支持用户输入 `y` 确认、改价或跳过，将状态更新为 `approved`。
4. **Step 4 — 接入识图与大模型清洗**：在 `src/identifier/` 实现合照切图、JAN 码扫描、Google Lens API 调用及 LLM 清洗模板。
5. **Step 5 — 接入查价与独立比价库**：在 `src/pricing/` 实现实时查价，并在后续版本扩展定时采集与历史行情表。
