# 数据契约与状态机规范

所有模块围绕同一份本地 SQLite 数据库（例如 `data/goods.db`）流转，核心表如下：

## 1. 商品库存与发布表 (`items`)

| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `id` | INTEGER PK | 自增主键 |
| `batch_id` | TEXT | 批次号（如按拍照日期 `20261203_01`） |
| `image_paths` | TEXT (JSON) | 裁剪后的单品图片本地路径数组 |
| `jan_code` | TEXT | 识别到的商品条形码（可为空） |
| `raw_candidates` | TEXT (JSON) | 识图返回的 Top N 原始标题与链接（供回溯） |
| `ip_name` | TEXT | 作品 / IP 名称 |
| `series_name` | TEXT | 柄名 / 系列名（如 `にじフェス2025`、`エデン組2.5周年`） |
| `character_name` | TEXT | 角色名称 |
| `category` | TEXT | 品类（吧唧/立牌/色纸/挂件等） |
| `parent_id` | INTEGER | 父级 Group 的 `items.id`（顶层单品或 Set 组为空，切出的子单品指向父组） |
| `item_type` | TEXT | 类型：`single`（单品）/ `set_group`（同柄Set组）/ `mixed_group`（混装合照组）/ `set_child`（子单品） |
| `sell_mode` | TEXT | 审核决策：`undecided` / `single` / `as_set`（整套出）/ `split`（拆单出） |
| `condition` | TEXT | 成色（全新未拆/仅拆检/有微瑕等） |
| `title` | TEXT | 生成的闲鱼商品标题（建议 ≤ 30 字） |
| `description` | TEXT | 生成的闲鱼详情描述文案 |
| `ref_price_min` | REAL | 查价参考最低价（RMB） |
| `ref_price_max` | REAL | 查价参考最高价（RMB） |
| `suggested_price` | REAL | 大模型建议挂价（RMB） |
| `final_price` | REAL | 用户确认后的最终上架价格（RMB） |
| `status` | TEXT | 当前状态（见下方状态机） |
| `xianyu_item_url` | TEXT | 上架成功后的闲鱼链接或记录（可选） |
| `error_msg` | TEXT | 失败原因记录 |
| `updated_at` | DATETIME | 最后更新时间 |

## 2. 状态机流转 (`status`)

```text
raw             (刚导入图片)
  │
  ▼
identified      (已完成识图与 LLM 文案清洗)
  │
  ▼
pending_review  (已完成查价，等待用户确认)
  │
  ├──▶ skipped  (用户跳过，不上架)
  │
  ▼
approved        (用户已确认，允许进入上架队列)
  │
  ├──▶ drafted  (已存入闲鱼草稿箱)
  ├──▶ published(已在闲鱼公开发布)
  └──▶ failed   (真机执行异常，记录 error_msg)
```

## 3. 跨平台历史价格表 (`price_history` — 项目二独立库)

| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `id` | INTEGER PK | 自增主键 |
| `keyword` | TEXT | 标准化检索关键词 / JAN 码 |
| `platform` | TEXT | 来源平台 (`mercari` / `surugaya` / `xianyu`) |
| `listing_title` | TEXT | 抓取到的商品标题 |
| `price_raw` | REAL | 原币种价格（JPY 或 RMB） |
| `currency` | TEXT | `JPY` / `CNY` |
| `price_cny` | REAL | 按实时汇率折算的人民币价格 |
| `is_sold` | BOOLEAN | 是否为已成交价（`True` 权重高于在售价） |
| `source_url` | TEXT | 原商品链接 |
| `scraped_at` | DATETIME | 采集时间 |
