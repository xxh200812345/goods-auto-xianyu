# AGENTS.md — 协作者 & AI Coding CLI 开发指南

本文件用于帮助接手本项目的开发者或本地 AI 编程助手（Claude Code / Gemini CLI / Codex CLI / Antigravity 等）快速理解项目边界、数据契约与已踩过的坑。

## 1. 核心架构原则

1. **三段式解耦**：
   - `identifier`（切图/去重/识别）、`pricing`（跨平台查价）、`reviewer`（可视化工作台与交互报告导出）、`publisher`（真机上架）通过 `data/*.db`（SQLite）和 `automation_payload.json`（Schema v1.0）解耦交换数据。
2. **人工复核与真机发布安全边界**：
   - **报告导出免强制审批**：`reviewer/exporter.py` 支持直接导出某批次的「整套 + 拆单单品」完整交互报告（`statuses=("approved", "pending_review", "identified", "skipped")`），也支持仅导出人工已批准商品。
   - **真机发布安全红线**：`publisher` 模块执行真机发布前必须校验状态或人工确认结果，默认提供 `dry_run` 与 `save_draft`（存草稿箱）模式，调试阶段严禁直接公域发布。
3. **不修改用户原始相册照片**：
   - 切图/旋转扶正仅作用于 `data/cropped/` 下的工作副本；总图预览旋转通过 `*_boxes.json` 中的 `display_rotate_cw`（`0 / 90 / 180 / 270`）无损记录，前端 SVG 与导出 HTML 同步变换坐标。

## 2. 当前技术栈与关键约定

- **Python**：3.12（虚拟环境 `.venv`）
- **切图**：`src/identifier/detectors.py` + `cropper.py`（主力 `grounding_dino`，兼容 `openai` / `ollama` / `opencv` 可插拔后端，输出 `*_boxes.json`）
- **方向扶正与去重**：`workbench_ops.py` 中 4 角度二次元人脸检测（`dghs-imgutils` `detect_faces`）+ `dedup.py`（`dinov2` / `phash` + HSV 颜色直方图门控）
- **视觉识图与特征库**：`vision.py`（`OllamaVisionIdentifier` 本地免费 + `OpenAIVisionIdentifier` 云端 OpenAI 兼容自动回退）+ `char_gallery.py`（CCIP 角色特征库）+ `catalog.py` / `refiner.py`
- **查价**：`pricing/mercari.py`（Mercari JP 原生以图搜图与搜索 + ES256 DPoP）、`pricing/surugaya.py`、`pricing/fx.py`、`pricing/estimator.py`
- **工作台与导出**：`reviewer/web.py` + `workbench_tabs.py` + `workbench_ops.py`（Streamlit 5 页按需单页渲染 + 分页 + 实时自动保存 diff + 结构化日志 `data/logs/workbench.log`）+ `exporter.py`（单文件 Base64 自包含、可编辑可放大 `report.html` + `automation_payload.json`）
- **配置管理**：所有 API Key、模型与后端配置通过 `.env` 读取（见 `.env.example` 与无独显模板 `.env.laptop.example`），严禁硬编码密钥。

## 3. 已踩过的坑（续写必读）

1. **避免在 Streamlit 中使用 `st.dataframe` / `st.table`**：`.venv` 为兼容 `torch`/`opencv` 使用 `numpy 1.26.4`，调用 `st.dataframe` 会触发 `pyarrow` 报 `NumPy 2.0` 冲突；表格统一用 Markdown 表格或容器卡片渲染。
2. **避免在 Streamlit 中用 `st.html()` 渲染 `<svg>`**：Streamlit 1.68 的 `st.html` 会被 DOMPurify 剥离 `<svg>` 标签，SVG 矢量叠层请使用 `st.markdown(..., unsafe_allow_html=True)`。
3. **大批量（47+ 张图）性能优化**：不要用 `st.tabs`（会每次重算全部 5 页），已改为顶部单页导航；Tab 2 / Tab 3 必须保留「批次下拉框 + 每页 5 组分页」，避免浏览器 DOM 过载卡顿。
4. **测试与提交**：修改后请运行 `.venv\Scripts\python -m pytest -q`（当前 31/31 全通过），并确认无 `.env` / `*.db` / 个人图片进入暂存区。
