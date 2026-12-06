"""可插拔谷子目标检测后端（统一契约，支持本地 4090 / Ollama / 云端 Vision API / OpenCV 无缝切换）。

后期分发给不同硬件条件的用户时，只需切换环境变量 `CROP_BACKEND` 或传入 `backend` 参数，
无需修改上层切图、去重、排序与裁剪逻辑：
- `grounding_dino`: 本地 PyTorch + HuggingFace Grounding DINO（RTX 显卡主力，精度最高）
- `ollama`: 本地 Ollama 视觉模型（如 qwen2.5vl:7b，免装 PyTorch）
- `openai`: 任意 OpenAI 兼容 Vision API（Gemini / GPT-4o / Qwen-VL 等，无显卡用户友好）
- `opencv`: 纯 OpenCV 轮廓检测（零模型兜底 / 离线单测）
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import cv2
import httpx
import numpy as np
from PIL import Image

DEFAULT_DINO_MODEL = "IDEA-Research/grounding-dino-base"
DEFAULT_DINO_PROMPT = "button . card . sticker . figure . box . frame ."
DEFAULT_OLLAMA_BASE = "http://localhost:11434"
DEFAULT_OLLAMA_CROP_MODEL = "qwen2.5vl:7b"

VLM_BBOX_PROMPT = """你是二次元周边（谷子）目标检测器。请找出图片中每一个独立的周边单品（包括吧唧/徽章、立牌、相卡/透卡、色纸、挂件、玩偶、手办、盒蛋、贴纸等）。
严格要求：
1. 忽略背景桌布/床单花纹、手绘红框/圈线、以及后期贴上去的文字水印。
2. 紧密相邻或轻微叠放的同类周边，请尽可能拆分成各自的独立边界框，不要把一整排合并成一个大框。
3. 坐标使用 0 到 1000 的归一化整数 [x1, y1, x2, y2]（左上角到右下角）。
4. 只输出合法 JSON 数组，不要输出任何解释，格式如下：
[{"bbox_2d": [100, 120, 260, 280], "label": "badge"}]
"""


@dataclass(frozen=True)
class DetectedBox:
    """统一检测框结果（像素坐标，相对于传入 detect() 的图像尺寸）。"""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0
    label: str = "item"

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_xywh(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.width, self.height)


class GoodsDetector(Protocol):
    """所有切图检测后端必须实现的最小协议。"""

    name: str
    supports_tiling: bool

    def detect(self, image: Image.Image) -> list[DetectedBox]:
        """对单张 RGB PIL 图像执行目标检测，返回像素坐标检测框列表。"""
        ...


# ---------------------------------------------------------------------------
# 1. Grounding DINO 后端（HuggingFace transformers，无需编译 C++ 扩展）
# ---------------------------------------------------------------------------
_DINO_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


class GroundingDINODetector:
    """基于 HuggingFace transformers 的零样本目标检测器（默认 Grounding DINO Base）。

    也兼容同接口的其它 HF Zero-Shot 模型（如 grounding-dino-tiny / owlv2）。
    """

    name = "grounding_dino"
    supports_tiling = True

    def __init__(
        self,
        model_id: str | None = None,
        prompt: str | None = None,
        box_threshold: float = 0.29,
        text_threshold: float = 0.22,
        device: str | None = None,
        max_side: int = 1280,
    ) -> None:
        self.model_id = (model_id or os.getenv("CROP_DINO_MODEL") or DEFAULT_DINO_MODEL).strip()
        self.prompt = _normalize_dino_prompt(prompt or os.getenv("CROP_PROMPT") or DEFAULT_DINO_PROMPT)
        self.box_threshold = float(os.getenv("CROP_BOX_THRESHOLD") or box_threshold)
        self.text_threshold = float(os.getenv("CROP_TEXT_THRESHOLD") or text_threshold)
        self.device = device or os.getenv("CROP_DEVICE") or ""
        self.max_side = max_side

    @staticmethod
    def is_available() -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self) -> tuple[Any, Any, str]:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        device = self.device.strip() if self.device else ("cuda" if torch.cuda.is_available() else "cpu")
        if device.startswith("cuda") and torch.cuda.is_available():
            frac = min(0.85, float(os.getenv("AI_MAX_VRAM_FRACTION", "0.85")))
            try:
                torch.cuda.set_per_process_memory_fraction(frac)
            except Exception:
                pass
        key = (self.model_id, device)
        if key not in _DINO_CACHE:
            processor = AutoProcessor.from_pretrained(self.model_id)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(device)
            model.eval()
            _DINO_CACHE[key] = (processor, model)
        processor, model = _DINO_CACHE[key]
        return processor, model, device

    def detect(self, image: Image.Image) -> list[DetectedBox]:
        import torch

        processor, model, device = self._load()
        orig_w, orig_h = image.size
        work_img, scale = _resize_for_inference(image, self.max_side)

        inputs = processor(images=work_img, text=self.prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = [(work_img.height, work_img.width)]
        try:
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=target_sizes,
            )
        except TypeError:
            # 兼容不同版本 transformers 的参数名（box_threshold vs threshold）
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=target_sizes,
            )

        if not results:
            return []
        res = results[0]
        boxes_tensor = res.get("boxes", [])
        scores_tensor = res.get("scores", [])
        labels = res.get("text_labels") or res.get("labels") or []

        detected: list[DetectedBox] = []
        inv_scale = 1.0 / scale
        for idx, (box, score) in enumerate(zip(boxes_tensor, scores_tensor)):
            x1, y1, x2, y2 = [float(v) * inv_scale for v in box.tolist()]
            label = str(labels[idx]) if idx < len(labels) else "item"
            ix1 = max(0, min(orig_w, int(round(x1))))
            iy1 = max(0, min(orig_h, int(round(y1))))
            ix2 = max(0, min(orig_w, int(round(x2))))
            iy2 = max(0, min(orig_h, int(round(y2))))
            if ix2 > ix1 and iy2 > iy1:
                detected.append(DetectedBox(ix1, iy1, ix2, iy2, score=float(score), label=label.strip() or "item"))
        return detected


def _normalize_dino_prompt(prompt: str) -> str:
    """Grounding DINO 要求提示词小写并以句号结尾。"""
    p = prompt.strip().lower()
    if p and not p.endswith("."):
        p += "."
    return p


# ---------------------------------------------------------------------------
# 2. Ollama 本地 VLM 检测后端（免装 PyTorch，支持 qwen2.5vl 等）
# ---------------------------------------------------------------------------
class OllamaVLMDetector:
    """调用本地 Ollama 视觉模型输出 2D 检测框。"""

    name = "ollama"
    supports_tiling = True

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        max_side: int = 1024,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE).rstrip("/")
        self.model = (
            model
            or os.getenv("CROP_OLLAMA_MODEL")
            or os.getenv("LOCAL_VISION_MODEL")
            or DEFAULT_OLLAMA_CROP_MODEL
        ).strip()
        self.max_side = max_side
        self._timeout = timeout
        self._client = client

    def is_available(self) -> bool:
        own = self._client is None
        http = self._client or httpx.Client(timeout=2.0)
        try:
            resp = http.get(f"{self.base_url}/api/version")
            return resp.status_code == 200
        except Exception:
            return False
        finally:
            if own:
                http.close()

    def detect(self, image: Image.Image) -> list[DetectedBox]:
        orig_w, orig_h = image.size
        b64 = _pil_to_jpeg_base64(image, max_side=self.max_side, quality=85)
        payload = {
            "model": self.model,
            "prompt": VLM_BBOX_PROMPT,
            "images": [b64],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 1024},
        }
        own = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = http.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            raw_text = str(resp.json().get("response") or "")
        finally:
            if own:
                http.close()
        return _parse_vlm_boxes(raw_text, orig_w, orig_h)


# ---------------------------------------------------------------------------
# 3. OpenAI 兼容云端 Vision API 后端（无显卡用户的零部署替代方案）
# ---------------------------------------------------------------------------
class OpenAIVisionDetector:
    """调用任意 OpenAI 兼容 Vision API（Gemini / GPT-4o / Qwen-VL / 豆包等）做目标检测。"""

    name = "openai"
    supports_tiling = True

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_side: int = 1280,
        client: Any | None = None,
    ) -> None:
        self.api_key = (
            api_key
            if api_key is not None
            else (os.getenv("CROP_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") or "")
        ).strip()
        self.base_url = (
            base_url
            or os.getenv("CROP_OPENAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or ""
        ).strip() or None
        self.model = (
            model
            or os.getenv("CROP_OPENAI_MODEL")
            or os.getenv("OPENAI_VISION_MODEL")
            or "gpt-4o-mini"
        ).strip()
        self.max_side = max_side
        self._client = client

    def is_available(self) -> bool:
        return self._client is not None or bool(self.api_key)

    def detect(self, image: Image.Image) -> list[DetectedBox]:
        if not self.is_available():
            raise RuntimeError("OpenAIVisionDetector 需要配置 CROP_OPENAI_API_KEY 或 OPENAI_API_KEY")
        orig_w, orig_h = image.size
        b64 = _pil_to_jpeg_base64(image, max_side=self.max_side, quality=85)

        client = self._client
        if client is None:
            from openai import OpenAI

            kwargs: dict[str, Any] = {"api_key": self.api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            client = OpenAI(**kwargs)

        resp = client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VLM_BBOX_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        )
        raw_text = str(resp.choices[0].message.content or "")
        return _parse_vlm_boxes(raw_text, orig_w, orig_h)


# ---------------------------------------------------------------------------
# 4. OpenCV 轮廓检测兜底后端（零模型依赖）
# ---------------------------------------------------------------------------
class OpenCVDetector:
    """传统 OpenCV 轮廓检测（零依赖兜底，适合纯白底测试或无模型环境）。"""

    name = "opencv"
    supports_tiling = False

    def detect(self, image: Image.Image) -> list[DetectedBox]:
        bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blurred, 30, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[DetectedBox] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw > 0 and bh > 0:
                boxes.append(DetectedBox(x, y, x + bw, y + bh, score=1.0, label="contour"))
        return boxes


# ---------------------------------------------------------------------------
# 后端注册表与工厂（支持后期无缝扩展自定义模型）
# ---------------------------------------------------------------------------
DetectorFactory = Callable[..., GoodsDetector]
_CUSTOM_REGISTRY: dict[str, DetectorFactory] = {}


def register_detector(name: str, factory: DetectorFactory) -> None:
    """注册自定义切图检测后端，方便后续替换任意新模型（如 SAM 3 / YOLO-World / Florence-2）。"""
    _CUSTOM_REGISTRY[name.strip().lower()] = factory


def list_backends() -> list[str]:
    base = ["auto", "grounding_dino", "ollama", "openai", "opencv"]
    for k in sorted(_CUSTOM_REGISTRY):
        if k not in base:
            base.append(k)
    return base


def create_detector(backend: str | None = None, **kwargs: Any) -> GoodsDetector:
    """根据名称或环境变量 `CROP_BACKEND` 创建检测器实例。"""
    chosen = (backend or os.getenv("CROP_BACKEND") or "auto").strip().lower()

    if chosen in _CUSTOM_REGISTRY:
        return _CUSTOM_REGISTRY[chosen](**kwargs)

    if chosen == "auto":
        if GroundingDINODetector.is_available():
            return GroundingDINODetector(**kwargs)
        ollama = OllamaVLMDetector(**kwargs)
        if ollama.is_available():
            return ollama
        openai_det = OpenAIVisionDetector(**kwargs)
        if openai_det.is_available():
            return openai_det
        return OpenCVDetector()

    if chosen in ("grounding_dino", "dino", "gdino"):
        if not GroundingDINODetector.is_available():
            raise RuntimeError(
                "未检测到 torch / transformers，无法使用 grounding_dino 后端。"
                "请安装 PyTorch 与 transformers，或切换 --backend ollama / openai / opencv。"
            )
        return GroundingDINODetector(**kwargs)

    if chosen == "ollama":
        return OllamaVLMDetector(**kwargs)

    if chosen == "openai":
        return OpenAIVisionDetector(**kwargs)

    if chosen == "opencv":
        return OpenCVDetector()

    raise ValueError(f"未知的切图后端: {chosen!r}，可选: {', '.join(list_backends())}")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _resize_for_inference(image: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS), scale


def _pil_to_jpeg_base64(image: Image.Image, max_side: int = 1024, quality: int = 85) -> str:
    work, _ = _resize_for_inference(image.convert("RGB"), max_side)
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_vlm_boxes(raw_text: str, img_w: int, img_h: int) -> list[DetectedBox]:
    """容错解析 VLM 输出的 JSON 框数组（兼容 0~1000 归一化坐标与绝对像素坐标）。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        items = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []

    raw_coords: list[tuple[float, float, float, float, float, str]] = []
    max_val = 0.0
    for obj in items:
        if not isinstance(obj, dict):
            continue
        bbox = obj.get("bbox_2d") or obj.get("bbox") or obj.get("box")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        max_val = max(max_val, x1, y1, x2, y2)
        score = float(obj.get("score") or 0.9)
        label = str(obj.get("label") or "item").strip() or "item"
        raw_coords.append((x1, y1, x2, y2, score, label))

    # 判断坐标系：<= 1.0 按 0~1，<= 1000 按千分比，否则按绝对像素
    if max_val <= 1.0:
        sx, sy = float(img_w), float(img_h)
    elif max_val <= 1000.0:
        sx, sy = img_w / 1000.0, img_h / 1000.0
    else:
        sx, sy = 1.0, 1.0

    boxes: list[DetectedBox] = []
    for x1, y1, x2, y2, score, label in raw_coords:
        ix1 = max(0, min(img_w, int(round(x1 * sx))))
        iy1 = max(0, min(img_h, int(round(y1 * sy))))
        ix2 = max(0, min(img_w, int(round(x2 * sx))))
        iy2 = max(0, min(img_h, int(round(y2 * sy))))
        if ix2 > ix1 and iy2 > iy1:
            boxes.append(DetectedBox(ix1, iy1, ix2, iy2, score=score, label=label))
    return boxes
