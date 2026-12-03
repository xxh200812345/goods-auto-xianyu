# Google Lens 识图技术参考（SerpApi 2026 本地上传方案）

来源：[SerpApi Google Lens API 本地图片上传指南 (2026-11)](https://serpapi.com/blog/google-lens-api-now-supports-local-image-uploads-2026/) | [Google Lens API 文档](https://serpapi.com/google-lens-api)

## 核心特性（2026 年 11 月更新）

- 此前 Google Lens API 只能传入公网图片 URL；现在 SerpApi 新增 **Image API (`https://serpapi.com/image`)**，支持直接通过 `POST` 上传本地图片文件，无需再自建图床或 S3。
- **费用与限制**：
  - 上传图片到 Image API **免费**（不消耗搜索额度），仅在查询 `google_lens` 时扣减额度。
  - 支持格式：`JPG/JPEG`、`PNG`、`WebP`。
  - 单图大小上限：**500 KB**（切图后需先压缩至 500 KB 以内再上传）。
  - 返回的 `image_id` 有效期为 **10 分钟**（需上传后立即请求识图）。

## Python 完整调用示例

```python
import os
import requests
from pathlib import Path

API_KEY = os.environ["SERPAPI_KEY"]
UPLOAD_URL = "https://serpapi.com/image"
LENS_URL = "https://serpapi.com/search.json"

def upload_image(path: Path) -> str:
    with open(path, "rb") as f:
        r = requests.post(
            UPLOAD_URL,
            files={"image": f},
            data={"api_key": API_KEY},
            timeout=30,
        )
    r.raise_for_status()
    return r.json()["image_id"]

def get_lens_results(image_id: str, country: str = "jp", hl: str = "ja") -> dict:
    params = {
        "engine": "google_lens",
        "api_key": API_KEY,
        "image_id": image_id,
        "country": country,  # 日谷建议设为 jp，便于命中骏河屋/煤炉/官方信息
        "hl": hl,
    }
    r = requests.get(LENS_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json()
```

## 返回结果关键字段（供 LLM 去噪清洗）

- `visual_matches`：视觉相似匹配列表，每项包含：
  - `title`：商品/网页标题（提取 IP、角色、柄图名称的核心依据）
  - `link`：来源详情页 URL
  - `source`：来源站点（如 `Suruga-ya`、`Mercari`、`Amazon.jp` 等）
  - `price`：`{"value": "¥1,200*", "extracted_value": 1200, "currency": "¥"}`
  - `exact_matches`：是否为完全一致匹配（布尔值）
- 可选参数：`auto_crop=true`（自动裁剪聚焦主体），`q="关键词"`（结合文字关键词进一步收窄识图范围）。
