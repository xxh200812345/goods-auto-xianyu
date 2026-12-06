"""工作台后端操作层：结构化日志落盘、.env 读写、硬件/网络体检、去重簇手动拆分与一键流水线编排。"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
from PIL import Image, ImageOps

from src import models
from src.identifier.char_gallery import DEFAULT_GALLERY_ROOT
from src.identifier.cropper import crop_goods_photo_detailed
from src.identifier.dedup import deduplicate_crops
from src.identifier.refiner import OllamaRefiner
from src.identifier.service import IdentifierService, _expand_image_paths
from src.identifier.vision import OllamaVisionIdentifier, OpenAIVisionIdentifier, create_vision_identifier
from src.pricing.fx import get_jpy_to_cny_rate
from src.pricing.service import PriceService

WORKBENCH_LOG_PATH = Path("data") / "logs" / "workbench.log"
DEFAULT_ENV_PATH = Path(".env")


def get_workbench_logger() -> logging.Logger:
    """获取写入 data/logs/workbench.log 的结构化日志记录器（幂等防重复挂载）。"""
    logger = logging.getLogger("goods.workbench")
    logger.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) and getattr(h, "_workbench_file", False) for h in logger.handlers):
        WORKBENCH_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(WORKBENCH_LOG_PATH, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        setattr(fh, "_workbench_file", True)
        logger.addHandler(fh)
    return logger


def log_event(action: str, message: str, *, level: str = "INFO", **extra: Any) -> None:
    """写入一条带动作标签的结构化事件日志，便于用户模拟操作后复盘。"""
    logger = get_workbench_logger()
    extra_txt = " | ".join(f"{k}={v}" for k, v in extra.items() if v is not None and v != "")
    line = f"[{action}] {message}" + (f" | {extra_txt}" if extra_txt else "")
    lvl = getattr(logging, level.upper(), logging.INFO)
    logger.log(lvl, line)


def read_recent_logs(max_lines: int = 200, log_path: Path = WORKBENCH_LOG_PATH) -> str:
    """读取最近 N 行工作台日志。"""
    if not log_path.is_file():
        return "（尚无运行日志）"
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:]) if lines else "（日志为空）"
    except Exception as exc:
        return f"读取日志失败: {exc}"


def clear_logs(log_path: Path = WORKBENCH_LOG_PATH) -> None:
    if log_path.is_file():
        log_path.write_text("", encoding="utf-8")
    log_event("system", "用户清空了工作台日志")


# ---------------------------------------------------------------------------
# .env 配置安全读写
# ---------------------------------------------------------------------------

def load_env_map(env_path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """解析 .env 文件中的键值对（跳过注释与空行）。"""
    result: dict[str, str] = {}
    if not env_path.is_file():
        return result
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            result[key] = val
    return result


def save_env_updates(updates: dict[str, str], env_path: Path = DEFAULT_ENV_PATH) -> Path:
    """原地更新 .env 中的指定键（保留原有注释与未修改键），并同步刷新当前进程 os.environ。"""
    existing_lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines() if env_path.is_file() else []
    remaining = {k.strip(): str(v).strip() for k, v in updates.items() if k.strip()}
    new_lines: list[str] = []

    for raw in existing_lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in remaining:
                new_lines.append(f"{k}={remaining.pop(k)}")
                continue
        new_lines.append(raw)

    if remaining:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        new_lines.append("# --- 工作台设置更新 ---")
        for k, v in remaining.items():
            new_lines.append(f"{k}={v}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    for k, v in updates.items():
        os.environ[k.strip()] = str(v).strip()
    log_event("settings", "已保存 .env 配置", keys=",".join(sorted(updates.keys())))
    return env_path


# ---------------------------------------------------------------------------
# 一键硬件与网络体检
# ---------------------------------------------------------------------------

def run_health_check(gallery_root: Path = DEFAULT_GALLERY_ROOT) -> list[dict[str, str]]:
    """检查 GPU/显存、Ollama、云端 Vision、煤炉/骏河屋/汇率网络与本地特征库状态。"""
    checks: list[dict[str, str]] = []
    t0 = time.time()

    # 1. PyTorch / CUDA / VRAM
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            used_gb = (total_b - free_b) / (1024**3)
            total_gb = total_b / (1024**3)
            pct = used_gb / total_gb * 100 if total_gb > 0 else 0.0
            st_level = "ok" if pct < 90 else "warn"
            checks.append({
                "name": "GPU 与显存 (CUDA)",
                "status": st_level,
                "detail": f"{gpu_name} · 已用 {used_gb:.1f} / {total_gb:.1f} GB ({pct:.1f}%)",
            })
        else:
            checks.append({
                "name": "GPU 与显存 (CUDA)",
                "status": "warn",
                "detail": "未检测到 CUDA GPU（无独显模式：建议使用云端 Vision API + phash 去重）",
            })
    except ImportError:
        checks.append({
            "name": "GPU 与显存 (CUDA)",
            "status": "warn",
            "detail": "未安装 PyTorch（轻装模式正常，切图/去重可走 openai/opencv + phash）",
        })
    except Exception as exc:
        checks.append({"name": "GPU 与显存 (CUDA)", "status": "warn", "detail": f"探测异常: {exc}"})

    # 2. 本地 Ollama
    ollama = OllamaVisionIdentifier()
    try:
        with httpx.Client(timeout=3.5) as client:
            r = client.get(f"{ollama.base_url}/api/tags")
            if r.status_code == 200:
                models_list = [m.get("name", "") for m in (r.json().get("models") or [])]
                has_v = any(ollama.model.split(":")[0] in m for m in models_list)
                checks.append({
                    "name": "本地 Ollama 视觉服务",
                    "status": "ok" if has_v else "warn",
                    "detail": f"在线 ({ollama.base_url}) · 已装 {len(models_list)} 个模型 · 目标 `{ollama.model}` {'就绪' if has_v else '未找到'}",
                })
            else:
                checks.append({"name": "本地 Ollama 视觉服务", "status": "warn", "detail": f"HTTP {r.status_code}"})
    except Exception as exc:
        checks.append({
            "name": "本地 Ollama 视觉服务",
            "status": "warn",
            "detail": f"未运行或不可达 ({ollama.base_url}): {type(exc).__name__}",
        })

    # 3. 云端 OpenAI 兼容 Vision API
    cloud_v = OpenAIVisionIdentifier()
    if cloud_v.is_available():
        checks.append({
            "name": "云端 Vision API (OpenAI 兼容)",
            "status": "ok",
            "detail": f"已配置 Key · 模型 `{cloud_v.model}` · 端点 `{cloud_v.base_url}`",
        })
    else:
        checks.append({
            "name": "云端 Vision API (OpenAI 兼容)",
            "status": "warn",
            "detail": "未配置 VISION_API_KEY / LLM_API_KEY（有本地 Ollama 时可忽略）",
        })

    # 4. 煤炉 Mercari JP & 骏河屋连通性
    for name, url in [
        ("日本煤炉 Mercari JP 网络", "https://api.mercari.jp/"),
        ("骏河屋 Surugaya 网络", "https://www.suruga-ya.jp/"),
    ]:
        try:
            with httpx.Client(timeout=5.0, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                ok = r.status_code < 500
                checks.append({
                    "name": name,
                    "status": "ok" if ok else "warn",
                    "detail": f"可连通 (HTTP {r.status_code})",
                })
        except Exception as exc:
            checks.append({"name": name, "status": "error", "detail": f"连接失败: {type(exc).__name__} ({exc})"})

    # 5. 汇率接口
    try:
        rate = get_jpy_to_cny_rate()
        checks.append({"name": "JPY→CNY 汇率服务", "status": "ok", "detail": f"当前汇率 1 JPY = {rate:.4f} CNY"})
    except Exception as exc:
        checks.append({"name": "JPY→CNY 汇率服务", "status": "warn", "detail": f"获取失败，将使用回退汇率 ({exc})"})

    # 6. 本地角色特征库
    galleries = list_char_galleries(gallery_root)
    if galleries:
        summary = " / ".join(f"{g['ip_key']}({g['char_count']}人·{g['image_count']}图)" for g in galleries)
        checks.append({"name": "本地角色特征库 (.npz)", "status": "ok", "detail": summary})
    else:
        checks.append({
            "name": "本地角色特征库 (.npz)",
            "status": "warn",
            "detail": f"目录 {gallery_root} 尚无预建特征库，可在 Tab 4 一键构建",
        })

    ok_cnt = sum(1 for c in checks if c["status"] == "ok")
    log_event("health_check", f"完成体检 ({ok_cnt}/{len(checks)} 正常)", elapsed_s=f"{time.time() - t0:.2f}")
    return checks


# ---------------------------------------------------------------------------
# 角色特征库 & 历史导出包清单
# ---------------------------------------------------------------------------

def list_char_galleries(gallery_root: Path = DEFAULT_GALLERY_ROOT) -> list[dict[str, Any]]:
    """列出本地已建好的角色特征库信息。"""
    if not gallery_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(gallery_root.iterdir()):
        if not sub.is_dir():
            continue
        npz_path = sub / "gallery_index.npz"
        if not npz_path.is_file():
            continue
        char_count = 0
        image_count = 0
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                if "embeddings" in data:
                    image_count = int(data["embeddings"].shape[0])
                for key in ("canonical_jp", "canonical_cn", "labels", "char_names"):
                    if key in data:
                        char_count = len(set(str(x) for x in data[key]))
                        break
        except Exception:
            pass
        stat = npz_path.stat()
        out.append({
            "ip_key": sub.name,
            "npz_path": str(npz_path),
            "char_count": char_count,
            "image_count": image_count,
            "size_kb": round(stat.st_size / 1024, 1),
            "updated_at": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        })
    return out


def list_export_packs(exports_root: Path = Path("data") / "exports") -> list[dict[str, Any]]:
    """列出 data/exports/ 下的历史导出包与报告文件。"""
    if not exports_root.is_dir():
        return []
    packs: list[dict[str, Any]] = []
    for entry in sorted(exports_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            report_html = entry / "report.html"
            if not report_html.is_file():
                report_html = entry / "recognition_report.html"
            payload_json = entry / "automation_payload.json"
            csv_file = entry / "approved_items.csv"
            item_count = None
            if payload_json.is_file():
                try:
                    d = json.loads(payload_json.read_text(encoding="utf-8"))
                    item_count = len(d.get("items") or [])
                except Exception:
                    pass
            packs.append({
                "name": entry.name,
                "path": str(entry),
                "updated_at": datetime.fromtimestamp(entry.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                "report_html": str(report_html) if report_html.is_file() else "",
                "payload_json": str(payload_json) if payload_json.is_file() else "",
                "csv_file": str(csv_file) if csv_file.is_file() else "",
                "item_count": item_count,
            })
    return packs


# ---------------------------------------------------------------------------
# Tab 2: 去重簇手动拆分（把误合并的单品拆成独立子单品）
# ---------------------------------------------------------------------------

def split_dedup_member(
    conn: sqlite3.Connection,
    group: dict[str, Any],
    children: list[dict[str, Any]],
    manifest_path: Path,
    cluster_idx: int,
    member_filename: str,
) -> dict[str, Any]:
    """将复数去重簇中指定成员拆出为独立单品，同步更新 dedup_manifest.json 与 SQLite 子项。"""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    clusters = data.get("clusters") or []
    if cluster_idx < 0 or cluster_idx >= len(clusters):
        raise ValueError(f"无效簇索引: {cluster_idx}")

    cl = clusters[cluster_idx]
    members = cl.get("members") or []
    if len(members) <= 1:
        raise ValueError("该簇仅剩 1 张图片，无需拆分")

    rep_name = str(cl.get("representative_filename") or Path(str(cl.get("representative") or "")).name)
    target_member = None
    remaining_members = []
    for m in members:
        mf = str(m.get("filename") if isinstance(m, dict) else Path(str(m)).name)
        if mf == member_filename and target_member is None:
            target_member = m
        else:
            remaining_members.append(m)

    if target_member is None:
        raise ValueError(f"未在簇中找到成员: {member_filename}")

    # 解析原切图文件路径
    crop_dir = manifest_path.parent.parent
    raw_member_path = (
        Path(target_member["path"])
        if isinstance(target_member, dict) and target_member.get("path")
        else crop_dir / member_filename
    )
    if not raw_member_path.is_file():
        cand = crop_dir / member_filename
        if cand.is_file():
            raw_member_path = cand

    # 如果被拆出的是代表图，让剩余第一张成为新代表图
    if member_filename == rep_name and remaining_members:
        new_rep = remaining_members[0]
        new_rep_fname = str(new_rep.get("filename") if isinstance(new_rep, dict) else Path(str(new_rep)).name)
        cl["representative_filename"] = new_rep_fname
        if isinstance(new_rep, dict) and new_rep.get("path"):
            cl["representative"] = new_rep["path"]

    cl["members"] = remaining_members
    cl["count"] = len(remaining_members)

    # 新建独立单人簇
    new_cluster_id = f"C{len(clusters) + 1:04d}"
    rep_dir = manifest_path.parent / "representatives"
    new_item_img_path = raw_member_path
    if rep_dir.is_dir() and raw_member_path.is_file():
        copied = rep_dir / f"{new_cluster_id}_x1_{raw_member_path.name}"
        shutil.copy2(raw_member_path, copied)
        new_item_img_path = copied

    new_cluster = {
        "cluster_id": new_cluster_id,
        "count": 1,
        "representative": str(raw_member_path),
        "representative_filename": member_filename,
        "min_similarity": 1.0,
        "members": [target_member],
    }
    clusters.append(new_cluster)
    data["clusters"] = clusters
    data["unique_count"] = len(clusters)
    data["merged_count"] = max(0, int(data.get("total_crops") or 0) - len(clusters))
    manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # 更新 SQLite：原对应子项数量 -1，并新增独立子单品（状态 raw，便于后续单独识别/查价）
    source_child = None
    for ch in children:
        c_imgs = ch.get("image_paths") or []
        if c_imgs and Path(c_imgs[0]).name.endswith(rep_name):
            source_child = ch
            break
    if source_child is not None:
        old_qty = max(1, int(source_child.get("quantity") or 1))
        models.update_item(conn, source_child["id"], quantity=max(1, old_qty - 1))

    new_child_id = models.add_item(
        conn,
        [str(new_item_img_path)],
        batch_id=group.get("batch_id"),
        parent_id=group["id"],
        item_type="set_child",
        sell_mode="undecided",
        ip_name=group.get("ip_name") or "",
        series_name=group.get("series_name") or "",
        condition=group.get("condition") or "仅拆检无明显瑕",
        quantity=1,
    )
    log_event(
        "dedup_split",
        f"Group #{group['id']} 已将 {member_filename} 从簇 #{cluster_idx + 1} 拆出为独立子单品 #{new_child_id}",
        source_child_id=source_child["id"] if source_child else None,
    )
    return {
        "new_child_id": new_child_id,
        "new_image_path": str(new_item_img_path),
        "source_child_id": source_child["id"] if source_child else None,
    }


# ---------------------------------------------------------------------------
# Tab 1: 一键流水线（导入 -> 切图/去重 -> 识别 -> 查价）
# ---------------------------------------------------------------------------

def run_workbench_pipeline(
    db_path: str,
    input_paths: list[Path],
    *,
    batch_id: str | None = None,
    ip_scope: str | None = None,
    from_crops: bool = False,
    crop_backend: str = "auto",
    dedup_backend: str = "dinov2",
    vision_provider: str = "auto",
    auto_orient: bool = True,
    enable_image_search: bool = True,
    enable_refiner: bool = False,
    enable_pricing: bool = True,
    condition: str = "仅拆检无明显瑕",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """一键全流程：直接复用与测试模式完全一致的 4 个单步函数（导入 -> 切图扶正去重 -> 识别 -> 查价），保证两条路径行为 100% 一致。"""
    t0 = time.time()
    bid = (batch_id or "").strip() or f"wb_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    cb = progress_cb or (lambda pct, msg: None)

    log_event(
        "pipeline_start",
        f"启动一键全流程 batch={bid}",
        inputs=len(input_paths),
        ip_scope=(ip_scope or "").strip() or "auto",
        from_crops=from_crops,
        crop_backend=crop_backend,
        dedup_backend=dedup_backend,
        vision_provider=vision_provider,
        auto_orient=auto_orient,
    )

    # Step 1: 导入全部原图（不截断数量）
    cb(0.05, "第 1/4 步：正在导入原图到数据库...")
    r1 = step_import_only(
        db_path,
        input_paths,
        batch_id=bid,
        ip_scope=ip_scope,
        from_crops=from_crops,
        max_photos=10**6,
        dedup_backend=dedup_backend,
    )
    created_ids = r1["created_ids"]
    if not created_ids:
        cb(1.0, "未导入任何图片，流水线结束。")
        return {"batch_id": bid, "imported": 0, "identified": 0, "priced": 0, "elapsed_s": round(time.time() - t0, 2)}

    # Step 2: 切图 + 自动扶正方向 + 单图内去重
    if not from_crops:
        cb(0.15, "第 2/4 步：正在切图、自动扶正方向与单图内去重...")
        step_crop_and_dedup_only(
            db_path,
            bid,
            crop_backend=crop_backend,
            dedup_backend=dedup_backend,
            auto_orient=auto_orient,
            progress_cb=lambda f, m: cb(0.15 + 0.25 * f, f"第 2/4 步：{m}"),
        )

    # Step 3: 识别（视觉 + 煤炉搜图 + 角色特征库）
    cb(0.42, "第 3/4 步：正在执行识别...")
    r3 = step_identify_only(
        db_path,
        bid,
        ip_scope=ip_scope,
        vision_provider=vision_provider,
        enable_image_search=enable_image_search,
        enable_refiner=enable_refiner,
        condition=condition,
        progress_cb=lambda f, m: cb(0.42 + 0.35 * f, f"第 3/4 步：{m}"),
    )

    # Step 4: 跨平台查价
    priced_count = 0
    if enable_pricing:
        cb(0.78, "第 4/4 步：正在跨平台查价（煤炉 + 骏河屋）...")
        r4 = step_price_only(
            db_path,
            bid,
            progress_cb=lambda f, m: cb(0.78 + 0.20 * f, f"第 4/4 步：{m}"),
        )
        priced_count = int(r4.get("priced", 0))

    elapsed = round(time.time() - t0, 2)
    cb(1.0, f"全部完成！导入 {len(created_ids)} 组/张，识别 {r3['identified']} 条，查价 {priced_count} 条，耗时 {elapsed}s")
    log_event(
        "pipeline_done",
        f"一键全流程结束 batch={bid}",
        imported=len(created_ids),
        identified=r3["identified"],
        priced=priced_count,
        elapsed_s=elapsed,
    )
    return {
        "batch_id": bid,
        "imported": len(created_ids),
        "identified": r3["identified"],
        "priced": priced_count,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# 测试模式：4 个独立单步执行函数（每步只做一件事，详细落盘 workbench.log）
# ---------------------------------------------------------------------------

def step_import_only(
    db_path: str,
    input_paths: list[Path],
    *,
    batch_id: str | None = None,
    ip_scope: str | None = None,
    from_crops: bool = False,
    max_photos: int = 3,
    dedup_backend: str = "dinov2",
) -> dict[str, Any]:
    """测试模式 Step 1：仅导入指定数量的原图到数据库（状态 raw）。"""
    t0 = time.time()
    bid = (batch_id or "").strip() or f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ip_clean = (ip_scope or "").strip() or None
    all_imgs = _expand_image_paths(input_paths)
    selected = all_imgs[: max(1, int(max_photos))] if not from_crops else input_paths

    conn = models.connect(db_path)
    try:
        svc = IdentifierService(dedup_backend=dedup_backend)
        created_ids = svc.import_photos(
            conn,
            selected,
            batch_id=bid,
            auto_crop=False,
            from_crops=from_crops,
            ip_scope=ip_clean,
        )
        elapsed = round(time.time() - t0, 2)
        log_event(
            "step1_import",
            f"测试导入完成 batch={bid}",
            total_found=len(all_imgs),
            imported=len(created_ids),
            item_ids=created_ids,
            elapsed_s=elapsed,
        )
        return {
            "batch_id": bid,
            "total_found": len(all_imgs),
            "created_ids": created_ids,
            "elapsed_s": elapsed,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 图像方向自动扶正（Step 2）与手动旋转工具（Tab 2）
# ---------------------------------------------------------------------------

def _rotate_pil_cw(im: Image.Image, cw_degrees: int) -> Image.Image:
    deg = int(cw_degrees) % 360
    if deg == 0:
        return im
    return im.rotate(-deg, expand=True)


def rotate_image_file_cw(img_path: Path, cw_degrees: int) -> bool:
    """原地按顺时针旋转单张切图/代表图（不触碰用户原始相册原图）。"""
    deg = int(cw_degrees) % 360
    if deg == 0 or not img_path.is_file():
        return False
    with Image.open(img_path) as im:
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        rotated = _rotate_pil_cw(oriented, deg)
        rotated.save(img_path, format="JPEG", quality=92, optimize=True)
    return True


def auto_orient_crops_in_dir(
    crop_paths: list[Path],
    boxes_json_path: Path | None = None,
    *,
    min_score: float = 0.55,
    min_margin: float = 0.02,
) -> dict[str, Any]:
    """用动漫人脸 4 角度置信度自动判别并扶正切图方向，同时在 *_boxes.json 记录原图预览旋转角。"""
    if not crop_paths:
        return {"rotated_count": 0, "group_cw": 0}
    try:
        from imgutils.detect import detect_faces
    except Exception:
        return {"rotated_count": 0, "group_cw": 0}

    per_crop_deg: dict[Path, int] = {}
    per_crop_margin: dict[Path, float] = {}
    votes: Counter[int] = Counter()

    for cp in crop_paths:
        if not cp.is_file():
            continue
        try:
            with Image.open(cp) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            # 缩小到 512px 内加速 4 角度推理
            probe = rgb.copy()
            probe.thumbnail((512, 512), Image.Resampling.BILINEAR)
            scores: dict[int, float] = {}
            for deg in (0, 90, 180, 270):
                test_im = _rotate_pil_cw(probe, deg)
                dets = detect_faces(test_im)
                scores[deg] = max((float(s) for _, _, s in dets), default=0.0)
            best_deg = max(scores, key=lambda d: scores[d])
            best_score = scores[best_deg]
            margin = best_score - scores[0]
            if best_deg != 0 and best_score >= min_score and margin >= min_margin:
                per_crop_deg[cp] = best_deg
                per_crop_margin[cp] = margin
                votes[best_deg] += 1
            elif scores[0] >= min_score:
                per_crop_deg[cp] = 0
                per_crop_margin[cp] = 0.0
                votes[0] += 1
        except Exception:
            continue

    group_cw = votes.most_common(1)[0][0] if votes else 0
    total_votes = sum(votes.values())
    # 1) 若多数切图指向同一个非零角度（≥50%），说明整张照片拍歪/拍倒，整组统一按主角度旋转；
    # 2) 若整张照片本身是正的（group_cw == 0），则只对高置信明显歪斜的单品（差值 ≥ 0.12）做单独旋转，防止误转。
    use_uniform_group_rot = bool(group_cw != 0 and total_votes > 0 and votes[group_cw] * 2 >= total_votes)

    rotated_count = 0
    for cp in crop_paths:
        if use_uniform_group_rot:
            deg = group_cw
        elif group_cw == 0:
            deg = per_crop_deg.get(cp, 0) if per_crop_margin.get(cp, 0.0) >= 0.12 else 0
        else:
            deg = per_crop_deg.get(cp, group_cw)
        if deg:
            if rotate_image_file_cw(cp, deg):
                rotated_count += 1

    if group_cw and boxes_json_path is not None and boxes_json_path.is_file():
        try:
            meta = json.loads(boxes_json_path.read_text(encoding="utf-8"))
            meta["display_rotate_cw"] = (int(meta.get("display_rotate_cw") or 0) + group_cw) % 360
            boxes_json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    return {"rotated_count": rotated_count, "group_cw": group_cw}


def rotate_crop_and_rep(crop_dir: Path, manifest_path: Path, filename: str, cw_degrees: int) -> int:
    """旋转单个切图及其在 _dedup/representatives/ 中对应的代表图副本。"""
    count = 0
    raw_p = crop_dir / filename
    if rotate_image_file_cw(raw_p, cw_degrees):
        count += 1
    rep_dir = manifest_path.parent / "representatives"
    if rep_dir.is_dir():
        for rp in rep_dir.glob(f"*{filename}"):
            if rotate_image_file_cw(rp, cw_degrees):
                count += 1
    log_event("manual_rotate", f"手动旋转单图 {filename} 顺时针 {cw_degrees}°", files_updated=count)
    return count


def rotate_group_crops_and_boxes(
    group: dict[str, Any],
    crop_dir: Path,
    manifest_path: Path,
    cw_degrees: int,
) -> int:
    """整组一键旋转：同步旋转该组全部切图、代表图，并在 *_boxes.json 更新总图预览旋转角（不改原始照片）。"""
    count = 0
    for p in sorted(crop_dir.glob("*_crop_*.jpg")):
        if rotate_image_file_cw(p, cw_degrees):
            count += 1
    rep_dir = manifest_path.parent / "representatives"
    if rep_dir.is_dir():
        for rp in sorted(rep_dir.glob("*.jpg")):
            if rotate_image_file_cw(rp, cw_degrees):
                count += 1

    imgs = group.get("image_paths") or []
    if imgs:
        boxes_json = crop_dir / f"{Path(imgs[0]).stem}_boxes.json"
        if boxes_json.is_file():
            try:
                meta = json.loads(boxes_json.read_text(encoding="utf-8"))
                meta["display_rotate_cw"] = (int(meta.get("display_rotate_cw") or 0) + int(cw_degrees)) % 360
                boxes_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass
    log_event("manual_rotate_group", f"整组 Group #{group['id']} 顺时针旋转 {cw_degrees}°", files_updated=count)
    return count


def step_crop_and_dedup_only(
    db_path: str,
    batch_id: str,
    *,
    crop_backend: str = "auto",
    dedup_backend: str = "dinov2",
    auto_orient: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """测试模式 Step 2：仅对当前批次顶层 raw 原图执行切图（保存 *_boxes.json）与单图内去重，不调视觉识别。"""
    t0 = time.time()
    cb = progress_cb or (lambda pct, msg: None)
    conn = models.connect(db_path)
    try:
        tops = [
            x for x in models.list_top_level_items(conn, "raw")
            if x.get("batch_id") == batch_id and not models.list_children(conn, x["id"])
        ]
        if not tops:
            cb(1.0, "当前测试批次没有待切图的顶层 raw 原图。")
            return {"processed": 0, "total_boxes": 0, "unique_children": 0, "elapsed_s": 0.0}

        total_boxes = 0
        total_children = 0
        eff_crop = None if crop_backend == "auto" else crop_backend
        eff_dedup = None if dedup_backend == "auto" else dedup_backend

        for idx, g in enumerate(tops, start=1):
            gid = g["id"]
            imgs = g.get("image_paths") or []
            if not imgs:
                continue
            orig = Path(imgs[0])
            cb((idx - 1) / len(tops), f"[{idx}/{len(tops)}] 切图 & 去重 Group #{gid} ({orig.name})...")
            crop_dir = Path("data") / "cropped" / batch_id / f"item_{gid}"
            res = crop_goods_photo_detailed(
                orig,
                crop_dir,
                backend=eff_crop,
                save_debug=False,
            )
            n_boxes = len(res.boxes)
            total_boxes += n_boxes
            if len(res.crop_paths) <= 1:
                log_event("step2_crop", f"#{gid} 检出 {n_boxes} 件，视为单品不拆组", file=orig.name)
                continue

            if auto_orient:
                cb((idx - 0.5) / len(tops), f"[{idx}/{len(tops)}] 自动扶正切图方向 Group #{gid} ({n_boxes} 张)...")
                boxes_json = crop_dir / f"{orig.stem}_boxes.json"
                orient_info = auto_orient_crops_in_dir(res.crop_paths, boxes_json_path=boxes_json)
                if orient_info["rotated_count"] > 0:
                    log_event(
                        "step2_orient",
                        f"Group #{gid} 自动扶正 {orient_info['rotated_count']}/{len(res.crop_paths)} 张切图（主角度 顺时针 {orient_info['group_cw']}°）",
                        file=orig.name,
                    )

            dedup_out = crop_dir / "_dedup"
            manifest = deduplicate_crops(
                crop_dir,
                dedup_out,
                scope="per_photo",
                backend=eff_dedup,
                save_gallery=False,
            )
            clusters = manifest.get("clusters") or []
            models.update_item(conn, gid, item_type="set_group", sell_mode="undecided")
            for cl in clusters:
                rep_str = cl.get("representative_copy") or cl.get("representative") or ""
                if not rep_str:
                    continue
                models.add_item(
                    conn,
                    [str(Path(rep_str))],
                    batch_id=batch_id,
                    parent_id=gid,
                    item_type="set_child",
                    sell_mode="undecided",
                    ip_name=g.get("ip_name") or "",
                    quantity=max(1, int(cl.get("count", 1))),
                )
                total_children += 1
            log_event(
                "step2_crop_dedup",
                f"Group #{gid} 切出 {n_boxes} 框 -> 去重为 {len(clusters)} 款子单品",
                file=orig.name,
                backend=res.backend_name,
            )

        elapsed = round(time.time() - t0, 2)
        cb(1.0, f"Step 2 完成：处理 {len(tops)} 张，共切出 {total_boxes} 框，去重生成 {total_children} 款子单品（耗时 {elapsed}s）")
        return {
            "processed": len(tops),
            "total_boxes": total_boxes,
            "unique_children": total_children,
            "elapsed_s": elapsed,
        }
    finally:
        conn.close()


def step_identify_only(
    db_path: str,
    batch_id: str,
    *,
    ip_scope: str | None = None,
    vision_provider: str = "auto",
    enable_image_search: bool = True,
    enable_refiner: bool = False,
    condition: str = "仅拆检无明显瑕",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """测试模式 Step 3：仅对当前批次 raw 商品执行识别（视觉 + 煤炉搜图 + 角色特征库），不查价。"""
    t0 = time.time()
    cb = progress_cb or (lambda pct, msg: None)
    ip_clean = (ip_scope or "").strip() or None
    conn = models.connect(db_path)
    try:
        vision = create_vision_identifier(vision_provider)
        refiner = None
        if enable_refiner:
            cand_r = OllamaRefiner()
            if cand_r.is_available():
                refiner = cand_r
        svc = IdentifierService(
            vision=vision,
            refiner=refiner,
            enable_image_search=enable_image_search,
        )

        # 先识别顶层 raw，再识别子项 raw（确保子项能继承父组 IP/柄名上下文）
        raw_tops = [x for x in models.list_top_level_items(conn, "raw") if x.get("batch_id") == batch_id]
        raw_children = [
            x for x in models.list_items(conn, "raw")
            if x.get("batch_id") == batch_id and x.get("parent_id") is not None
        ]
        total_tasks = len(raw_tops) + len(raw_children)
        if total_tasks == 0:
            cb(1.0, "当前测试批次没有待识别的 raw 商品。")
            return {"identified": 0, "elapsed_s": 0.0}

        done = 0
        for g in raw_tops:
            done += 1
            cb(done / total_tasks * 0.95, f"[{done}/{total_tasks}] 识别顶层 #{g['id']}...")
            cur_g = models.get_item(conn, g["id"])
            if not cur_g or cur_g["status"] != "raw":
                continue
            has_kids = bool(models.list_children(conn, g["id"]))
            try:
                it = svc.identify_item(
                    conn,
                    g["id"],
                    ip_scope=ip_clean,
                    condition=condition,
                    split_groups=not has_kids,
                )
                log_event(
                    "step3_identify",
                    f"顶层 #{g['id']} -> {it.get('title') or '(无标题)'}",
                    ip=it.get("ip_name"),
                    series=it.get("series_name"),
                    conf=it.get("confidence"),
                )
            except Exception as exc:
                log_event("step3_identify", f"顶层 #{g['id']} 识别失败（已跳过继续）: {exc}", level="ERROR")

        # 重新查询所有仍为 raw 的子项（兼容 Step 2 已切好的子项）
        raw_children = [
            x for x in models.list_items(conn, "raw")
            if x.get("batch_id") == batch_id and x.get("parent_id") is not None
        ]
        for ch in raw_children:
            done += 1
            cb(min(0.98, done / max(1, total_tasks)), f"[{done}/{max(done, total_tasks)}] 识别子项 #{ch['id']}...")
            cur_ch = models.get_item(conn, ch["id"])
            if not cur_ch or cur_ch["status"] != "raw":
                continue
            parent = models.get_item(conn, ch["parent_id"]) if ch.get("parent_id") else None
            p_ctx = (
                {
                    "ip_name": parent.get("ip_name") or "",
                    "series_name": parent.get("series_name") or "",
                    "category": parent.get("category") or "",
                }
                if parent
                else None
            )
            try:
                it = svc.identify_item(
                    conn,
                    ch["id"],
                    ip_scope=ip_clean or (parent.get("ip_name") if parent else None),
                    parent_context=p_ctx,
                    condition=condition,
                    split_groups=False,
                )
                log_event(
                    "step3_identify",
                    f"子项 #{ch['id']} -> {it.get('character_name') or '-'} | {it.get('category') or '-'} | {it.get('title') or ''}",
                    conf=it.get("confidence"),
                    tier=it.get("confidence_tier"),
                )
            except Exception as exc:
                log_event("step3_identify", f"子项 #{ch['id']} 识别失败（已跳过继续）: {exc}", level="ERROR")

        elapsed = round(time.time() - t0, 2)
        cb(1.0, f"Step 3 识别完成：共识别 {done} 条（耗时 {elapsed}s）")
        return {"identified": done, "elapsed_s": elapsed}
    finally:
        conn.close()


def step_price_only(
    db_path: str,
    batch_id: str,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """测试模式 Step 4：仅对当前批次 identified 商品执行跨平台查价（煤炉 + 骏河屋）→ pending_review。"""
    t0 = time.time()
    cb = progress_cb or (lambda pct, msg: None)
    conn = models.connect(db_path)
    try:
        targets = [x for x in models.list_items(conn, "identified") if x.get("batch_id") == batch_id]
        if not targets:
            cb(1.0, "当前测试批次没有待查价的 identified 商品。")
            return {"priced": 0, "elapsed_s": 0.0}

        psvc = PriceService()
        priced = 0
        for idx, it in enumerate(targets, start=1):
            cb((idx - 1) / len(targets), f"[{idx}/{len(targets)}] 查价 #{it['id']} {it.get('title') or ''}...")
            try:
                summary = psvc.price_item(conn, it["id"], platforms=("mercari", "surugaya"), limit_per_platform=12)
                priced += 1
                log_event(
                    "step4_price",
                    f"#{it['id']} {it.get('title') or ''} -> 建议价 ¥{summary.suggested_price}",
                    samples=len(getattr(summary, "records", []) or []),
                )
            except Exception as exc:
                log_event("step4_price", f"#{it['id']} 查价失败: {exc}", level="WARNING")

        elapsed = round(time.time() - t0, 2)
        cb(1.0, f"Step 4 查价完成：共完成 {priced}/{len(targets)} 条（耗时 {elapsed}s），可切到「③ 审核与导出台」核对！")
        return {"priced": priced, "total": len(targets), "elapsed_s": elapsed}
    finally:
        conn.close()


def delete_batch_data(db_path: str, batch_id: str) -> dict[str, Any]:
    """一键撤销/清除指定批次在数据库中的全部记录及对应切图临时目录（不删除用户原始相册照片）。"""
    bid = (batch_id or "").strip()
    if not bid:
        return {"deleted_rows": 0, "removed_crop_dir": False}
    conn = models.connect(db_path)
    try:
        cur = conn.execute("DELETE FROM items WHERE batch_id = ?", (bid,))
        deleted_rows = cur.rowcount or 0
        conn.commit()
    finally:
        conn.close()

    removed_dir = False
    crop_batch_dir = Path("data") / "cropped" / bid
    if crop_batch_dir.is_dir():
        shutil.rmtree(crop_batch_dir, ignore_errors=True)
        removed_dir = True

    log_event(
        "batch_clear",
        f"已撤销并清除批次 {bid}",
        deleted_rows=deleted_rows,
        removed_crop_dir=removed_dir,
    )
    return {"deleted_rows": deleted_rows, "removed_crop_dir": removed_dir}
