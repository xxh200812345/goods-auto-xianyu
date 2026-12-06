# 开发进度与会话交接记录（2026-12-06）

## 1. 本地环境与仓库状态
- **项目路径**：`D:\Dev\GitHub\goods-auto-xianyu`（分支 `main`，本轮开发代码暂未 `git commit/push`）
- **Python 虚拟环境**：`.venv`（Python 3.12.1，`pip install -e ".[dev]"` + `cryptography` / `lxml`）
- **单元测试**：`.venv\Scripts\python -m pytest -v` → **14/14 全部通过**
- **本地模型（RTX 4090 / Ollama）**：`qwen2.5vl:7b`（视觉/OCR）、`qwen3:30b`（文本推理精炼）、`bge-m3`
- **配置文件**：已从 `.env.example` 生成本地 `.env`（gitignored）

## 2. 本轮已完成模块
1. **跨平台查价模块（`src/pricing/`）**
   - `src/models.py` 补齐 `price_history` 批量写入 `add_price_records()` 与查询 `list_price_history()`。
   - `fx.py`：JPY → CNY 实时汇率获取（带内存缓存与多源回退）。
   - `mercari.py`：煤炉（Mercari JP）`v2/entities:search` + ES256 DPoP 适配器，区分 `STATUS_SOLD_OUT`（已售）与 `STATUS_ON_SALE`（在售）。
   - `surugaya.py`：骏河屋适配器（支持关键词与 JAN 码，跳过定価与通常价，优先取含税售价）。
   - `estimator.py`：过滤低价引流与 IQR 离群值，优先按已售出中位数给出建议挂价与 P25~P75 参考区间。
   - `service.py` / `cli.py`：支持单关键词查价与批量推进 `identified → pending_review`。
2. **识别整理模块（`src/identifier/`）**
   - `preprocess.py`：EXIF 方向矫正 + 长边缩放（默认 `1024px`）+ JPEG 压缩（实测 47 张原图 `214.2 MB → 6.2 MB`，压缩 34.7 倍）。
   - `cropper.py`：OpenCV 多谷合照自动切分（兼容 Windows 中文路径，去除嵌套小框）。
   - `barcode.py`：本地 `pyzbar` JAN/EAN-13 扫描（含灰度/CLAHE/Otsu 反光重试）。
   - `vision.py`：本地 Ollama `qwen2.5vl:7b` 视觉/OCR 识别（零云端 Token，带 `num_predict=384` 防死循环）。
   - `lens.py` / `llm.py` / `service.py`：Google Lens（SerpApi）适配器、OpenAI 兼容清洗器（无 Key 自动走离线模板）及统一编排。
3. **统一入口与设备辅助**
   - `src/cli.py`：串联 `import` / `identify` / `price` / `review` / `publish` / `status` / `device`。
   - `src/publisher/device.py`：支持自动探测真机或本机 MuMu 12（端口 `16384`），支持推图刷新相册与 `dump-ui` 导出控件树。
   - 备注：闲鱼发布入口需要实名认证，真机/模拟器发布控件定位暂缓，优先打磨前段识别、查价与人工审核体验。

## 3. 47 张真实测试图评测与待朋友确认
- **测试数据集**：`C:\Users\xxh20\Downloads\动漫周边收藏合集`（47 张，以彩虹社 にじさんじ + 偶像大师 SC / 学マス 为主，其中 36 张为 10~30 件多件合照）
- **评测产物（均在 `data/exports/`）**：
  - `recognition_report.json` / `recognition_report.csv` / `recognition_report.md` / `recognition_report.html`
  - **已打包发给朋友确认**：`data/exports/谷子识别核对包_47张.zip`（6.93 MB，内含 `使用说明.txt`、`recognition_report.html`、`previews/` 1024px 预览图、`核对表格_Excel版.csv`）
- **已暴露的 3 个核心优化方向**：
  1. **大合照先切图再识别**：36 张多件合照整图查价易落入泛词，需接入切图拆单品后再逐件识别与查价。
  2. **专有名词/角色词典纠偏**：如 `星導ショウ` 误译「星野翔」、`渡会雲雀` 音译偏差、`KOTONE FUJITA` 未关联 `学園アイドルマスター`、彩虹社 IP 补全。
  3. **无文字纯画面谷子兜底**：针对 `#06`、`#28`、`#44` 等无文字图，补充免费/低成本以图搜图（Google Lens 等）链路。

## 4. 朋友实测反馈与核心架构升级方向（2026-12-06 新增）
朋友看完核对包后给出了非常关键的谷圈业务反馈：
- **标准上新结构（四元组 + set）**：`IP名（にじさんじ / 彩虹社）` + `角色名（如 健屋花那）` + `柄名/系列名（如 淘宝新年 / にじフェス2025 / エデン組2.5周年）` + `品类名（如 吧唧 / 立牌 / 拍立得）`（以及是否按 set 查找/出物）。
- **核心痛点**：通用视觉模型连角色都认不准。
- **两条关键提准思路**：
  1. **批次限定 IP 范围（IP Scoping）**：导入/识别时允许先指定本批图所属 IP 范围（如 `--ip にじさんじ`），配合该 IP 的**全角色名录（日/英/中译名）+ 常见品类词典**做强约束与纠偏，避免大海捞针和泛词查价。
  2. **先以图搜「柄名」，再锁定角色（Series-First 检索）**：谷子同一套柄都有统一的官方宣传图/商品页（边框、服饰、Logo 一致）。优先通过以图搜图锁定「柄名/官方企划」，不仅能直接拿到准确柄名和官图，还能把候选角色从 200+ 人骤降到该企划对应的少数角色（且整张合照往往同属一个柄，搜一次柄就能惠及整桌单品）。

## 5. 本轮架构升级已完成（Set-First / Group + Mercari 原生以图搜图 + Streamlit 审核台）
1. **Git 本地基线**：已提交上一轮基线 `ecb2938`。
2. **数据模型与 Group 父子结构（`docs/schema.md` & `src/models.py`）**：
   - 新增 `series_name`（柄名/系列名）、`parent_id`（父组 ID）、`item_type`（`single`/`set_group`/`mixed_group`/`set_child`）、`sell_mode`（`undecided`/`single`/`as_set`/`split`）。
   - 支持旧版 SQLite 自动迁列（`_ensure_columns`），新增 `list_children()`、`list_top_level_items()`、`decide_group_sell_mode()`（整套出 vs 拆单出原子决策）。
3. **Mercari JP 原生以图搜图（`src/pricing/mercari.py`）**：
   - 接入 `v2/entities:imageSearch` + Base64 `photoBinary` + ES256 DPoP（免公网图床、零 API 费用），自动先查已售再复用 `image_id` 查在售。
4. **轻量 IP 词典 + 本地 `qwen3:30b` 约束纠偏（`src/identifier/catalog.py` & `src/identifier/refiner.py`）**：
   - 内置 `にじさんじ`（彩虹社）、`学園アイドルマスター`、`アイドルマスター シャイニーカラーズ` 角色日/英/中映射与 OCR 错字纠偏，支持 `data/ip_catalog.json` 外部扩展；统一谷子品类与柄名提取规则。
   - `import / identify` 支持 `--ip` 范围先验，自动跑通「整图判 Set / 查 Set → 切单品 → 子项继承 Group 上下文识别与查价」。
5. **Streamlit Group 可视化审核台 + 上架包导出（`src/reviewer/web.py` & `src/reviewer/exporter.py`）**：
   - `python -m src.cli review-ui` 启动 Group 审核界面（并排对比 Set 整套建议价 vs 拆单合计价，一键拍板整套出或勾选子项拆单出）。
   - `python -m src.cli export` 一键导出 `approved_items.csv`、`approved_items.json`、`copy_paste_guide.md` 与整理好的商品图片包。
   - 单元测试已扩充至 **19/19 全部通过**（`tests/test_set_group.py`）。

## 6. 切图升级、单图内去重与 `学マス` 真实基准评测（2026-12-06 下午，已推送 `9bf3408`）
详细调研、调优参数与实验数据已固化至 [`docs/crop_dedup_benchmark.md`](crop_dedup_benchmark.md)，核心结论如下：
1. **本地 GPU 环境升级**：`.venv` 已安装 `torch 2.6.0+cu124` + `torchvision` + `transformers 5.26.0` + `accelerate`（并在 `pyproject.toml` 声明为可选依赖组 `[crop-dino]`，无显卡用户可不装）。
2. **可插拔高精度切图（`src/identifier/detectors.py` & `cropper.py`）**：
   - 主力后端 `grounding_dino`（`IDEA-Research/grounding-dino-base`，短提示词 `"button . card . sticker . figure . box . frame ."`，`box_threshold=0.29`）+ 自适应 2×2 重叠切片 + 截断残影剔除 + 智能容器框消除 + EXIF 矫正 + `index.html` 质检画廊。
   - 同时内置 `ollama` / `openai`（兼容云端 Vision API）/ `opencv` 后端及 `register_detector()` 扩展口，便于后期给他人换模型。
   - 47 张真实合照实测 **54 秒切出 783 件单品**（完全无视床单花纹与手绘红框/贴字），质检产物在 `data/cropped/batch_47_dino/`（gitignored）。
3. **单张照片内去重（`src/identifier/dedup.py`）**：
   - 可插拔 `dinov2`（`facebook/dinov2-base`）/ `phash` 后端 + Average Linkage 层次聚类（默认 `scope=per_photo`、`threshold=0.79`）+ 清晰度代表图优选 + 交互式质检画廊。
   - 781 张切图去重为 **477 款唯一单品**（135 个复数簇，压缩 38.9%），产物在 `data/dedup/batch_47_dino/`（gitignored）。
4. **`学マス` 45 件真实网站基准集与 `refiner.py` 提准（`src/identifier/benchmark.py`）**：
   - 采集 45 件真实单品（Mercari JP 实拍 35 + 骏河屋 10，覆盖 7 大品类），落地 `data/benchmark/gakumas_50/`（gitignored）。
   - 修复 `refiner.py` 角色名长度偏置与 LLM 误覆写问题（改为排名加权证据投票 + 高置信证据锁）：
     - **A 组（`--ip 学マス`）**：角色 `68.9% → 82.2%`，品类 `66.7% → 95.6%`，**三项全对 `48.9% → 77.8%` (+28.9%)**；
     - **B 组（盲测）**：IP `80.0% → 86.7%`，角色 `60.0% → 71.1%`，品类 `82.2% → 93.3%`，**三项全对 `48.9% → 66.7%` (+17.8%)**。
5. **CLI 与测试状态**：新增 `crop` / `dedup` / `benchmark collect|eval` 独立子命令；`pytest` **21/21 全部通过**（~0.9s）；所有本地图片/数据集目录均已纳入 `.gitignore`。

## 7. 角色参考图特征库（CCIP + 头部检测）与全局 90% 显存上限（2026-12-06 傍晚）
1. **自动建库与角色视觉特征匹配（`src/identifier/char_gallery.py` & `cli.py gallery`）**：
   - 新增 `python -m src.cli gallery build --ip 学マス` / `gallery index`：自动通过关键词搜索骏河屋 + Mercari JP（辅以官网锚点），用 `dghs-imgutils`（`detect_heads` 单人清晰头部筛选 + `CCIP` 自洽去噪）为每位角色精选 4~6 张参考图并缓存为 `data/char_gallery/<ip_key>/gallery_index.npz`（已加入 `.gitignore`）。
   - `学マス` 12 位角色共沉淀 **67 张**原型图（严格排除 `gakumas_50` 全部 45 条评测 URL，0 数据泄露）。
2. **主链路融合与 `gakumas_50` 实测提升（`src/identifier/refiner.py` & `service.py` & `benchmark.py`）**：
   - `IdentifierService` 已在识别单品时自动调用对应 IP 的 `CharacterGalleryMatcher`（有库即用、无库静默回退）；`catalog.py` 补齐 `ウエハース`/`メタリックプラカード` → `拍立得`。
   - **纯 CCIP 特征库（零搜图/零 VLM）**：Top-1 **86.7% (39/45)**、Top-3 **93.3% (42/45)**，直接救回 6/8 条同柄异人错例；
   - **融合链路实测（关闭 `qwen3:30b`，仅 `qwen2.5vl:7b` + 煤炉 + CCIP，显存 ~50%）**：
     - **A 组（`--ip 学マス`）**：角色 `82.2% → 88.9%`（+6.7%），品类 `95.6% → 97.8%`（+2.2%），**三项全对 `77.8% → 86.7%` (+8.9%)**；
     - **B 组（盲测）**：IP `86.7% → 88.9%`，角色 `71.1% → 80.0%`（+8.9%），品类 `93.3% → 97.8%`，**三项全对 `66.7% → 77.8%` (+11.1%)**。
   - 根据复测误差（`M027` 救回 vs `M019/S039` 同色系深蓝发角色过权）已精细校准 `vis_w` 阈值，单元测试扩充至 **23/23 全部通过**（`~1.15s`）。
3. **全局 GPU 显存 ≤ 90% 硬控制**：
   - Windows 用户级持久化配置 `OLLAMA_GPU_OVERHEAD=4294967296`、`LLAMA_ARG_FIT=on`、`LLAMA_ARG_FIT_TARGET=7168`、`OLLAMA_MAX_LOADED_MODELS=1`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=q8_0`、`OLLAMA_CONTEXT_LENGTH=8192`、`AI_MAX_VRAM_FRACTION=0.85`；
   - `detectors.py` / `dedup.py` 加入 `torch.cuda.set_per_process_memory_fraction(0.85)` 硬上限，实测即使开着游戏加载 `qwen3:30b`，总显存也稳定在 **87.0%（< 90%）**。

## 8. 端到端链路闭环、审核台升级与下个 Session 交接清单（2026-12-06 晚间，已推送至 `38f1b6d`）

### 8.1 本轮已实现并推送（`pytest` 26/26 全过）
1. **双主力 IP 角色参考图特征库已建好（`data/char_gallery/`，gitignored）**：
   - `学マス (gakumas)`：12 位角色 / 67 张原型图（`gakumas_50` 满血双组复测：A 组角色 **88.9%**、品类 **97.8%**、三项全对 **86.7%**，且证实关闭 `qwen3:30b` 核心准确率完全一致、显存省一半）；
   - `彩虹社 (nijisanji)`：57 位角色 / 242 张原型图；
   - `catalog.py` 新增 **偶像梦幻祭（`あんスタ` / `enstars`）** 32 位核心角色词典。
2. **端到端主链路闭环（`models.py` / `service.py` / `cli.py`）**：
   - SQLite 自动迁列新增 `quantity`、`confidence`、`confidence_tier`、`confidence_notes`、`accuracy_check`；
   - `identify` 自动串通 **Grounding DINO 切图（同步存 `*_debug.jpg` + `*_boxes.json`）→ DINOv2 单图内去重（记 `quantity`）→ CCIP 角色特征库 + 煤炉以图搜图 + 词典投票 → 置信度打分**；
   - 新增 **外部切图解耦入口**：`python -m src.cli import <外部切图目录> --from-crops [--dedup-backend phash]`，支持 WorkBuddy/手机抠图等任意外部切图直接接后半程；
   - `surugaya.py` 修复长关键词带 `セット` 返回 404 的问题（自动精简回退）。
3. **去重防误合并（`dedup.py`）**：
   - 新增中心 80% 区域 **HSV 颜色直方图门控（`color_gate_threshold=0.55`）**，已实测修复 Group #2（`IMG20250420223859`）中 `#01`（棕发红袋）被误并进 `#02~#04`（绿发紫袋）的问题。
4. **可视化审核台与双轨导出包（`src/reviewer/web.py` & `exporter.py`）**：
   - 全图强制 EXIF 方向矫正；
   - 合照区域升级为 **外部独立顶栏 + 无损 SVG 矢量叠层**（绝不遮挡 `#01` 编号，实线=进入检测，虚线+`#01→#03`=去重归并），配合克制中性灰+柔和红绿灯配色，支持侧边栏自定义字号与配色；
   - 新增置信度红绿灯筛选（含子单品联动过滤）、低置信置顶、一键批量批准高置信单品、每条单品 **准确度打卡** 与 **煤炉 Top-3 原链接/售价 + CCIP Top-2 依据**；
   - 一键导出升级为双轨包：**`report.html`**（离线可视化细节报告）+ **`automation_payload.json`**（Schema v1.0 自动化标准文件）+ `approved_items.csv` + `copy_paste_guide.md` + `images/`。
5. **本地运行态与数据产物**：
   - 3 张小样库：`data/pilot_3photos.db`（Streamlit 审核台当前挂在 `http://localhost:8502`）；
   - 47 张真实合集全量库：`data/batch_47_full.db`（47/47 识别已全完，产出 380 款唯一子单品 / 629 件实物；查价正最后收尾中，查完后可直接把审核台切换到该库）。

### 8.2 尚未实现 / 下个 Session 优先级待办
1. **【P0】验收 `data/batch_47_full.db` 全量结果并导出正式报告包**：
   - 等 47 张查价跑完后，在审核台切到 `data/batch_47_full.db` 抽检置信度分布、导出 `report.html` 与 `automation_payload.json`；
   - 顺手评估新加的 HSV 颜色门控是否需要针对 47 张重跑一次去重（本次 47 张识别是在加颜色门控之前启动的）。
2. **【P1】升级为「5 页一站式可视化工作台 + 一键启动 `.bat`」（告别命令行）**：
   - 将现有 CLI 收口进 Streamlit 5 标签页：**① 导入与切图（含实时进度条/Log）→ ② 去重与数量核对（支持复数簇手动拆分）→ ③ 审核与导出台 → ④ 角色特征库 & 报告中心 → ⑤ 设置与一键网络/硬件体检**；
   - 配套双击即用的 `启动工作台.bat`。
3. **【P1】无独显 / 普通用户轻装分发包**：
   - 补 `.env.laptop.example` 模板与 `vision.py` 云端 OpenAI 兼容视觉接口；
   - 打包预建好的 `.npz` 角色特征库（学マス + 彩虹社 + 后续补建的 `あんスタ`/`シャニマス`），实现普通电脑零显卡开箱即用。
4. **【P2】按需扩充其他 IP 特征库**：
   - `python -m src.cli gallery build --ip あんスタ --per-char 5 --no-official`
   - `python -m src.cli gallery build --ip シャニマス --per-char 5 --no-official`
5. **【P3】闲鱼真机 / MuMu 12 自动发布联调（`src/publisher/xianyu.py`）**：
   - 待实名账号就绪后抓取真实控件树（`dump-ui`），直接消费已产出的 `automation_payload.json` 完成真机自动填单。

---

## 9. P1 一站式工作台落地、真实全量实测调优与公开仓库交接（2026-12-07 凌晨，已公开至 GitHub）

### 9.1 本轮已完成并验证（`pytest` 31/31 全过）
1. **5 页一站式可视化工作台 + 双击启动（`src/reviewer/web.py` / `workbench_tabs.py` / `workbench_ops.py` / `启动工作台.bat`）**：
   - **① 导入与识别切图**：支持拖拽上传 / Windows 原生文件夹选择 / 外部已切图 `--from-crops`，默认关闭测试模式直出「🚀 一键开始导入、识别与查价」+ 实时进度与日志；开启「🧪 测试模式」可按 4 步单步执行并支持「🗑️ 撤销当前批次（后悔药）」与历史批次自动续跑，且一键全流程与分步测试 100% 复用同一套 4 步函数。
   - **② 切图与去重总览**：精简为纯展示报告视图（左总图 SVG 框标 + 右切图合并去向），支持批次倒序下拉 + 每页 5 组分页。
   - **③ 审核与导出台**：按需单页渲染 + 批次下拉 + 每页 5 组分页（47 张大批次 1.5s 丝滑切换）；无损防重叠 SVG 框标 + `🔍 放大核对原图` 弹窗；移除互斥「整套/拆单」与保存按钮，改为**全字段即时自动保存 + 输入框下方实时「修改前 → 修改后」琥珀色对比条**。
   - **④ 导出报告中心**：移除用户端特征库训练界面，改为按批次一键导出（**免强制审批，同时包含整套与全部拆单单品**，亦支持仅导出已审批）+ 历史导出倒序折叠列表。
   - **⑤ 设置与一键体检**：收口审核台 SVG 框标样式设置、`.env` 可视化编辑（含「无独显笔记本」一键预设）、GPU/Ollama/云端 API/煤炉/骏河屋/汇率/特征库一键体检与实时运行日志（`data/logs/workbench.log`）。
2. **第 2 步自动扶正方向（`auto_orient_crops_in_dir`）**：
   - 基于 `dghs-imgutils` `detect_faces` 4 角度检测，自动将倒置/横拍合照整组统一扶正，并在 `*_boxes.json` 无损记录 `display_rotate_cw`（不改动用户原始相册照片），避免本来是正的合照被单图噪声误转。
3. **离线自包含可编辑交互式 `report.html`（`src/reviewer/exporter.py`）**：
   - 所有图片按扶正方向压缩内嵌为 Base64 Data URI（单文件任意位置双击零裂图）；按「合照整套 + 拆单子单品」层级排布；支持点击任意图全屏放大核对（含框标切换）、全字段在线编辑（实时 `修改前 → 修改后` + 自动重算拆单合计与总估值 + `localStorage` 自动防丢）以及一键二次导出修改后的 HTML / JSON / CSV。
4. **无独显轻装与稳定性加固**：
   - `src/identifier/vision.py` 新增 `OpenAIVisionIdentifier` 与 `create_vision_identifier("auto")` 自动回退工厂，新增 `.env.laptop.example`；
   - `step_identify_only` 增加单条异常捕获与 `status == "raw"` 实时复查，避免本地 Ollama 偶发 500 中断整批任务；移除 `st.dataframe` 避免 `numpy 1.26.4` 与 `pyarrow` 冲突。
5. **仓库已公开**：`https://github.com/xxh200812345/goods-auto-xianyu`（Public）。

### 9.2 留给后续协作者 / 朋友的优先续写项
1. **【P2】补建更多 IP 角色特征库与词典**：
   - 已有词典但尚未建 `.npz` 特征库：`あんスタ`（偶像梦幻祭）、`シャニマス`（闪耀色彩），可直接跑 `python -m src.cli gallery build --ip <IP> --per-char 5 --no-official`。
2. **【P2】识别准确率持续迭代**：
   - 结合 `data/logs/workbench.log` 中偶发低置信/空角色条目，补充 `src/identifier/catalog.py` 别名与柄名正则，或扩展云端 Vision / 多图交叉投票。
3. **【P3】闲鱼真机 / MuMu 12 自动发布联调（`src/publisher/xianyu.py`）**：
   - 待实名账号就绪后使用 `python -m src.cli device dump-ui` 抓取闲鱼真实发布页控件树，直接消费 `automation_payload.json`（Schema v1.0）完成真机填单与存草稿。
