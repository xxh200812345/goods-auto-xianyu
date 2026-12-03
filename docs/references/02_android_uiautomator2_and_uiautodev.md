# Android 真机自动化与控件调试参考（uiautomator2 + uiautodev）

来源：[openatx/uiautomator2](https://github.com/openatx/uiautomator2) | [codeskyblue/uiautodev](https://github.com/codeskyblue/uiautodev)

## 1. 环境安装与初始化

```bash
pip install uiautomator2 adbutils
# 控件树可视化查看器（替代老旧的 uiautomatorviewer）
pip install uiautodev
# 如需支持纯鸿蒙或部分特殊特性
pip install "uiautodev[harmony]"
```

初始化设备守护进程与查看当前页面包名/Activity：
```bash
python -m uiautomator2 init
uiautomator2 doctor
uiautomator2 current
```

## 2. 浏览器端查看闲鱼 App 控件树（uiautodev）

开发闲鱼自动上架脚本时，用以下命令启动本地控件检查器，直接在浏览器点选闲鱼页面元素并自动生成 XPath：
```bash
uiautodev
# 或离线模式启动（访问一次 http://localhost:20242 后可断网使用）
uiautodev server --offline
```

## 3. uiautomator2 核心 API 速查

### 连接设备
```python
import uiautomator2 as u2

d = u2.connect()  # 或指定序列号 u2.connect("device_serial")
print(d.info)
```

### 元素定位与点击（优先用 text / resourceId，避免写死坐标）
```python
# 判断元素是否存在并点击
if d(text="发闲置").exists(timeout=5):
    d(text="发闲置").click()

# 多实例索引与遍历
count = d(text="添加图片").count
d(text="添加图片", instance=0).click()
```

### 中文与文本输入（内置 AdbKeyboard，无需额外装输入法 APK）
`uiautomator2 init` 或 `d.set_input_ime()` 会自动启用内置 `com.github.uiautomator2/.AdbKeyboard`：
```python
d.send_keys("排球少年 日向翔阳 吧唧 全新未拆", clear=True)
d.send_action("done")  # 支持 go, search, send, next, done, previous
d.hide_keyboard()
```

### 推送图片到手机相册并触发媒体库刷新
```python
d.push("./data/cropped/item_01.jpg", "/sdcard/Pictures/goods_auto/item_01.jpg")
d.shell([
    "am", "broadcast", "-a", "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
    "-d", "file:///sdcard/Pictures/goods_auto/item_01.jpg"
])
```

## 4. Agent 专用 CLI（u2cli）

`uiautomator2` 3.x 内置了轻量命令行工具 `u2cli`，方便本地 AI Coding CLI 直接调试设备：
```bash
u2cli device-info
u2cli screenshot screen.png
u2cli dump-hierarchy
u2cli click --text 设置
```
