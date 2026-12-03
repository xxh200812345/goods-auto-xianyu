# 闲鱼与煤炉开源生态参考

来源：[GitHub xianyu 专题](https://github.com/topics/xianyu) | [GitHub xianyu-assistant 专题](https://github.com/topics/xianyu-assistant) | [marvinody/mercari](https://github.com/marvinody/mercari)

## 1. 闲鱼开源项目参考（按模块借鉴）

| 项目名称 | 技术栈 | 核心可借鉴点 | 仓库地址 |
| :--- | :--- | :--- | :--- |
| **xianyu-auto-listing** | JavaScript | 自动化出图、计算标题/分类/规格并自动发布到闲鱼的完整上架逻辑 | https://github.com/achun1107/xianyu-auto-listing |
| **goofish-cli** | Python (Typer / MCP) | 闲鱼 CLI 与原生 MCP Server 支持，适合对接本地 AI Agent 工作流 | https://github.com/fancyboi999/goofish-cli |
| **ai-goofish-monitor** | Python (Playwright + AI) | 高星开源项目（21.5k+ Stars），Playwright 闲鱼采集与 AI 智能分析架构 | https://github.com/Usagi-org/ai-goofish-monitor |
| **super-ai-goofish-monitor** | Python | 关键词搜索、价格监控与 AI 筛选分析参考 | https://github.com/LinBlink/super-ai-goofish-monitor |
| **xianyu_spider** | Python (FastAPI) | 基于闲鱼网页端的关键词搜索接口与异步数据去重存储参考 | https://github.com/superboyyy/xianyu_spider |
| **awesome-chinese-secondhand-slang** | — | 中文二手平台/谷圈黑话词典，可用于优化大模型生成或解析文案 | https://github.com/Domainsun/awesome-chinese-secondhand-slang |

## 2. 煤炉（Mercari JP）Python 查价参考

[marvinody/mercari](https://github.com/marvinody/mercari) 不解析网页 HTML，而是直接模拟 Mercari JP API 请求并生成 Token，抗页面改版能力更强：

```python
import mercari

# 检索在售商品
for item in mercari.search("ハイキュー 缶バッジ 日向翔陽"):
    print(item.id, item.price, item.productName, item.productURL)
```

- **使用注意**：
  - 历史或已下架商品请求可能抛出 403/404，需在代码中做好异常捕获与重试退避。
  - 查价模块务必区分“在售价”与“已售出（SOLD_OUT）”，已售出中位数更具真实成交参考价值。
