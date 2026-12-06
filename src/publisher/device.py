"""ADB 设备与 MuMu 12 模拟器连接辅助工具（传图、设备检测、UI 控件树导出）。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

MUMU_DEFAULT_PORTS = (16384, 16416, 16448)
REMOTE_PHOTO_DIR = "/sdcard/Pictures/goods_auto"


def discover_or_connect(
    serial: str | None = None,
    try_mumu: bool = True,
) -> str | None:
    """返回可用的 ADB 设备 serial；未发现真机时自动尝试连接本机 MuMu 12 模拟器端口。"""
    import adbutils

    adb = adbutils.adb
    target = (serial or os.getenv("ADB_DEVICE_SERIAL") or "").strip()

    if target:
        if ":" in target:
            try:
                adb.connect(target, timeout=3.0)
            except Exception:
                pass
        devices = [d.serial for d in adb.device_list()]
        return target if target in devices else None

    devices = [d.serial for d in adb.device_list()]
    if devices:
        return devices[0]

    if try_mumu:
        for port in MUMU_DEFAULT_PORTS:
            addr = f"127.0.0.1:{port}"
            try:
                out = adb.connect(addr, timeout=2.0)
                if "connected" in out.lower():
                    return addr
            except Exception:
                continue

    return None


def list_connected_devices() -> list[dict[str, str]]:
    """列出当前 ADB 已连接设备及基础型号信息。"""
    import adbutils

    result: list[dict[str, str]] = []
    for dev in adbutils.adb.device_list():
        try:
            model = dev.shell("getprop ro.product.model").strip()
            android_ver = dev.shell("getprop ro.build.version.release").strip()
        except Exception:
            model, android_ver = "unknown", "unknown"
        result.append(
            {
                "serial": dev.serial,
                "model": model,
                "android": android_ver,
            }
        )
    return result


def push_images_to_device(
    serial: str,
    local_paths: Iterable[str | Path],
    remote_dir: str = REMOTE_PHOTO_DIR,
) -> list[str]:
    """将本地单品图推送到手机/模拟器相册目录，并触发媒体库刷新。"""
    import adbutils

    dev = adbutils.adb.device(serial=serial)
    dev.shell(f"mkdir -p {remote_dir}")
    pushed: list[str] = []
    for raw in local_paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"待上传图片不存在: {p}")
        remote_path = f"{remote_dir}/{p.name}"
        dev.sync.push(str(p), remote_path)
        dev.shell(
            f"am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE "
            f"-d file://{remote_path}"
        )
        pushed.append(remote_path)
    return pushed


def dump_ui_hierarchy(serial: str, output_path: str | Path) -> Path:
    """导出当前前台 App 的 UI 控件树 XML，供适配闲鱼控件 resourceId/text。"""
    import uiautomator2 as u2

    d = u2.connect(serial)
    xml_text = d.dump_hierarchy(compressed=False)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml_text, encoding="utf-8")
    return out
