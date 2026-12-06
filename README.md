# goods-auto-xianyu（二次元谷子自动切图、识别查价与可视化上架工作台）

面向二次元谷子（吧唧 / 立牌 / 拍立得 / 色纸 / 挂件等）个人出物场景的一站式半自动工具链：

**拍照/选文件夹导入 → 多谷合照自动切图 & 自动扶正方向 → 同柄单图内去重计数 → 角色特征库 + 日本煤炉以图搜图 + 视觉模型识别 → 煤炉/骏河屋跨平台查价 → 网页端复核微调 → 一键导出可编辑可放大的离线 HTML 图文报告 & 自动化上架包（JSON/CSV）**。

---

## 快速上手（5 分钟跑起来）

### 1. 环境准备（Python 3.10 ~ 3.12）

```bash
git clone https://github.com/xxh200812345/goods-auto-xianyu.git
cd goods-auto-xianyu
python -m venv .venv
```

根据你的电脑硬件选择一种安装方式：

- **方式 A：有 NVIDIA 独显（推荐，本地模型零 API 费用）**
  ```bash
  .venv\Scripts\pip install -e ".[dev,crop-dino]"
  # 本地视觉识图需安装 Ollama 并拉取：ollama pull qwen2.5vl:7b
  copy .env.example .env
  ```
- **方式 B：无独显 / 普通笔记本（轻装云端模式，无需 PyTorch / Ollama）**
  ```bash
  .venv\Scripts\pip install -e ".[dev]"
  copy .env.laptop.example .env
  # 在 .env 中填入任意 OpenAI 兼容多模态 API Key（GPT-4o-mini / Qwen-VL / Gemini / 硅基流动等）
  ```

### 2. 启动 5 页一站式可视化工作台

- **Windows 双击启动**：直接双击仓库根目录的 [`启动工作台.bat`](启动工作台.bat)（自动打开 `http://localhost:8502`）。
- **命令行启动**：
  ```bash
  .venv\Scripts\python -m streamlit run src/reviewer/web.py --server.port 8502 --server.runOnSave true
  ```

---

## 核心工作流（5 页可视化工作台）

```text
① 导入与识别切图
   ├─ 支持拖拽上传照片 / Windows 原生文件夹选择 / 外部已抠好单品图 (--from-crops)
   ├─ 可选批次 IP 先验（学マス / 彩虹社 / 偶像梦幻祭 / 闪耀色彩等）大幅提升角色准确率
   ├─ 默认「一键全流程」，也可开启「🧪 测试模式」分 4 步单步调试（每步可撤销/看日志）
   └─ 第 2 步自动切图（生成 *_boxes.json）+ 4 角度人脸自动扶正方向 + 单图内去重计数
          │
          ▼
② 切图与去重总览（报告视图）
   └─ 按批次倒序分页展示：左侧合照总图（带无损 SVG 切图框标）+ 右侧切图与合并去向
          │
          ▼
③ 审核与导出台（可选人工微调，非强制卡点）
   ├─ 整套建议价 vs 拆单合计价并排对照 + 全屏放大核对弹窗（支持聚焦单框 / 对照纯原图）
   └─ 修改任意字段自动即时保存，并在输入框下方直接展示「修改前 → 修改后」对比条
          │
          ▼
④ 导出报告中心（免审批支持整套+拆单全量导出）
   ├─ report.html：单文件自包含离线交互报告（零裂图、点击全屏放大、全字段在线编辑、可二次导出 HTML/JSON/CSV）
   ├─ automation_payload.json：标准化自动化上架数据（Schema v1.0，供下游真机/脚本消费）
   └─ approved_items.csv + copy_paste_guide.md + images/
          │
          ▼
⑤ 设置与一键体检
   └─ 审核台 SVG 框标样式设置 / .env 可视化编辑（含无独显一键预设）/ GPU·Ollama·煤炉·骏河屋一键体检 / 实时日志
```

---

## 仓库目录结构

| 路径 | 说明 |
|---|---|
| `启动工作台.bat` | Windows 双击启动脚本（自动激活 `.venv` 并打开浏览器） |
| `.env.example` / `.env.laptop.example` | 本地独显版 / 无独显笔记本轻装版环境变量模板 |
| `src/models.py` | SQLite 数据层、父子 Group 模型（`set_group` / `set_child`）与状态机 |
| `src/cli.py` | 统一命令行入口（`import` / `crop` / `dedup` / `identify` / `price` / `gallery` / `review-ui` / `export` / `publish`） |
| `src/identifier/` | 切图（`cropper.py` / `detectors.py`）、单图去重（`dedup.py`）、视觉识图（`vision.py` 支持本地 Ollama 与云端 OpenAI 兼容）、角色参考图特征库（`char_gallery.py`）、IP 词典与精炼（`catalog.py` / `refiner.py`）、置信度打分（`confidence.py`）、统一编排（`service.py`） |
| `src/pricing/` | 日本煤炉原生搜图与查价（`mercari.py`）、骏河屋查价（`surugaya.py`）、实时汇率（`fx.py`）、离群过滤估值（`estimator.py`） |
| `src/reviewer/` | 5 页 Streamlit 工作台（`web.py` / `workbench_tabs.py` / `workbench_ops.py`）与离线交互报告/自动化包导出（`exporter.py`） |
| `src/publisher/` | 华为 P40 / MuMu 12 真机 ADB 与 `uiautomator2` 闲鱼发布模块（待真机实名账号联调） |
| `tests/` | 单元测试套件（当前 `pytest -q` **31/31 全通过**） |
| `docs/` | 架构文档、数据契约、切图/去重基准评测报告、P40 配置清单与完整开发交接记录（[`docs/progress.md`](docs/progress.md)） |

> 注：所有个人照片、切图产物、SQLite 数据库（`*.db`）、导出报告、角色特征库 `.npz` 与运行日志均已纳入 `.gitignore`，不会误传至 GitHub。

---

## 常用开发与调试命令

```bash
# 运行全部单元测试
.venv\Scripts\python -m pytest -q

# 独立测试合照切图（输出 *_boxes.json 与可选质检画廊）
.venv\Scripts\python -m src.cli crop <图片或目录> --out data/cropped/preview --debug

# 为新 IP 采集并构建 CCIP 角色参考图特征库（如偶像梦幻祭 / 闪耀色彩）
.venv\Scripts\python -m src.cli gallery build --ip あんスタ --per-char 5 --no-official
.venv\Scripts\python -m src.cli gallery build --ip シャニマス --per-char 5 --no-official

# 基准集准确率评测（对比先验 IP vs 盲测）
.venv\Scripts\python -m src.cli benchmark eval --dir data/benchmark/gakumas_50
```

---

## 后续可续写方向（欢迎接力）

详细的开发背景、实测数据与历史决策请先阅读 **[`docs/progress.md`](docs/progress.md)** 与 **[`AGENTS.md`](AGENTS.md)**：

1. **扩充更多 IP 角色词典与视觉特征库**：`src/identifier/catalog.py` + `gallery build`（目前本机已验证 `学マス` 88.9% 角色准确率与 `彩虹社` 57 人库；词典已内置 `あんスタ` 与 `シャニマス`）。
2. **闲鱼真机 / MuMu 12 自动发布联调（`src/publisher/xianyu.py`）**：待闲鱼实名账号就绪后用 `dump-ui` 抓取真实发布页控件树，直接消费已生成的 `automation_payload.json`（Schema v1.0）完成自动填单与存草稿。
3. **无独显轻装分发打包**：将预建好的角色 `.npz` 特征库随 Release 分发，配合 `.env.laptop.example` 实现普通用户零配置开箱即用。
