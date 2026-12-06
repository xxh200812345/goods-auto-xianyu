"""闲鱼真机发布器。默认 dry_run，只打印步骤；真机依赖延迟 import，离线可测试。"""
from __future__ import annotations

import random
import sqlite3
import time
from typing import Callable

from src import models

OP_DELAY = (1.2, 3.5)
ITEM_DELAY = (15.0, 45.0)


class Publisher:
    def __init__(self, conn: sqlite3.Connection, mode: str = "dry_run",
                 serial: str | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 log: Callable[[str], None] = print):
        if mode not in ("dry_run", "save_draft", "publish"):
            raise ValueError(f"未知模式: {mode}")
        self.conn, self.mode, self.serial = conn, mode, serial
        self.sleep, self.log = sleep, log
        self.device = None

    def _pause(self, rng: tuple[float, float] = OP_DELAY) -> None:
        self.sleep(random.uniform(*rng))

    def _connect(self):
        import uiautomator2 as u2  # 延迟导入
        from src.publisher.device import discover_or_connect

        serial = discover_or_connect(self.serial, try_mumu=True)
        if not serial:
            raise RuntimeError("未检测到已连接的真机或 MuMu 12 模拟器，请先开启 USB/ADB 调试")
        self.serial = serial
        self.device = u2.connect(serial)

    def run(self) -> dict[str, int]:
        # 安全红线：只读取 approved
        items = models.list_items(self.conn, "approved")
        result = {"ok": 0, "failed": 0}
        if self.mode != "dry_run" and items:
            self._connect()
        for i, item in enumerate(items):
            try:
                self._post_item(item)
                if self.mode != "dry_run":
                    models.transition(
                        self.conn, item["id"],
                        "drafted" if self.mode == "save_draft" else "published")
                result["ok"] += 1
            except Exception as e:  # noqa: BLE001
                models.transition(self.conn, item["id"], "failed", error_msg=str(e))
                result["failed"] += 1
            if i < len(items) - 1:
                self._pause(ITEM_DELAY)
        return result

    def _post_item(self, item: dict) -> None:
        if item["status"] != "approved":
            raise models.InvalidTransition("仅允许发布 approved 商品")
        steps = [
            ("打开闲鱼并进入发布页", self._open_publish),
            (f"上传图片 {item['image_paths']}", self._upload_images),
            (f"填写标题: {item['title']}", lambda: self._input("title", item["title"])),
            (f"填写描述: {item['description']}", lambda: self._input("description", item["description"])),
            (f"填写价格: {item['final_price']}", lambda: self._input("price", str(item["final_price"]))),
            ("存草稿" if self.mode == "save_draft" else "发布", self._finish),
        ]
        for text, action in steps:
            self.log(f"[{self.mode}][#{item['id']}] {text}")
            if self.mode != "dry_run":
                action()
            self._pause()

    # 以下为真机步骤，控件定位需在真机上用 uiautodev 确认后补全
    def _open_publish(self):
        raise NotImplementedError("待真机确认控件 resourceId/text")

    def _upload_images(self):
        raise NotImplementedError

    def _input(self, field: str, value: str):
        raise NotImplementedError

    def _finish(self):
        raise NotImplementedError
