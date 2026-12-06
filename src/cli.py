"""统一命令行入口：串联 导入 -> 识别 -> 查价 -> 人工确认 -> 演练/上架 -> 设备检测。"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src import models
from src.identifier.refiner import OllamaRefiner
from src.identifier.service import IdentifierService
from src.identifier.vision import OllamaVisionIdentifier
from src.pricing.cli import render_summary
from src.pricing.service import PriceService
from src.publisher.device import discover_or_connect, dump_ui_hierarchy, list_connected_devices
from src.publisher.xianyu import Publisher
from src.reviewer.cli import review_all
from src.reviewer.exporter import export_approved_pack


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="谷子自动识别、跨平台查价与闲鱼上架统一 CLI",
    )
    parser.add_argument("--db", type=Path, default=models.DEFAULT_DB_PATH, help="SQLite 数据库路径")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. import
    p_imp = sub.add_parser("import", help="导入谷子照片（可选指定 --ip 范围先验与自动切图）")
    p_imp.add_argument("paths", nargs="+", help="图片路径或包含图片的目录")
    p_imp.add_argument("--batch", dest="batch_id", help="批次号（默认按当前时间生成）")
    p_imp.add_argument("--ip", dest="ip_scope", help="批次 IP 先验范围（如 にじさんじ / 彩虹社 / 学マス）")
    p_imp.add_argument("--crop", action="store_true", help="导入阶段即切分为父组 + 子单品")

    # 2. identify
    p_id = sub.add_parser("identify", help="识别 raw 商品（判Set/查Set -> 切单品 -> 词典与qwen3纠偏）")
    p_id.add_argument("--id", dest="item_id", type=int, help="仅识别指定商品 ID")
    p_id.add_argument("--ip", dest="ip_scope", help="IP 范围先验（如 にじさんじ / 彩虹社 / 学マス）")
    p_id.add_argument("--hint", help="人工关键词提示（例如：にじさんじ 健屋花那 にじフェス2025 缶バッジ）")
    p_id.add_argument("--condition", default="仅拆检无明显瑕", help="默认成色描述")
    p_id.add_argument("--no-vision", action="store_true", help="禁用本地 Ollama 视觉模型识图")
    p_id.add_argument("--no-refiner", action="store_true", help="禁用本地 Ollama qwen3:30b 约束纠偏")
    p_id.add_argument("--no-image-search", action="store_true", help="禁用 Mercari JP 原生以图搜图")
    p_id.add_argument("--no-split", action="store_true", help="禁用合照自动切分为 Group 子单品")

    # 3. price
    p_pr = sub.add_parser("price", help="查价：传关键词实时查，或不传参数批量给 identified 商品查价")
    p_pr.add_argument("keyword", nargs="?", help="可选：直接查单个关键词或 JAN 码")
    p_pr.add_argument("--platforms", default="mercari,surugaya", help="平台列表，默认 mercari,surugaya")
    p_pr.add_argument("--limit", type=int, default=12, help="每个平台抓取条数")

    # 4. review / review-ui / export
    sub.add_parser("review", help="命令行逐条确认 pending_review 商品（核心安全卡点）")
    p_rui = sub.add_parser("review-ui", help="启动 Streamlit Group 可视化审核界面")
    p_rui.add_argument("--port", type=int, default=8501, help="Streamlit 端口，默认 8501")

    p_exp = sub.add_parser("export", help="将已批准（approved）商品一键导出为闲鱼上架包")
    p_exp.add_argument("--out", type=Path, help="导出目录（留空自动在 data/exports/ 按时间创建）")

    # 5. publish
    p_pub = sub.add_parser("publish", help="处理 approved 商品（默认 dry_run 演练）")
    p_pub.add_argument(
        "--mode",
        choices=("dry_run", "save_draft", "publish"),
        default="dry_run",
        help="发布模式，默认 dry_run",
    )
    p_pub.add_argument("--serial", help="ADB 设备号或模拟器地址（如 127.0.0.1:16384）")

    # 6. status
    p_st = sub.add_parser("status", help="查看数据库商品状态总览")
    p_st.add_argument("--filter", dest="status_filter", choices=models.STATUSES, help="仅显示指定状态")

    # 7. device
    p_dev = sub.add_parser("device", help="检测真机 / MuMu 12 模拟器 ADB 连接或导出 UI 控件树")
    p_dev.add_argument("action", choices=("check", "dump-ui"), default="check", nargs="?")
    p_dev.add_argument("--serial", help="指定设备号（留空自动探测真机或 MuMu 12）")
    p_dev.add_argument("--out", type=Path, default=Path("data/exports/ui_dump.xml"), help="dump-ui 输出路径")

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    console = Console()

    if args.command == "device":
        return _handle_device(args, console)

    conn = models.connect(args.db)
    try:
        if args.command == "import":
            svc = IdentifierService()
            ids = svc.import_photos(
                conn,
                args.paths,
                batch_id=args.batch_id,
                auto_crop=args.crop,
                ip_scope=args.ip_scope,
            )
            console.print(f"[green]已导入 {len(ids)} 条商品[/green] (IDs: {ids})")
            return 0

        if args.command == "identify":
            vision = None
            if not args.no_vision:
                candidate_vision = OllamaVisionIdentifier()
                if candidate_vision.is_available():
                    vision = candidate_vision
            refiner = None
            if not args.no_refiner:
                candidate_refiner = OllamaRefiner()
                if candidate_refiner.is_available():
                    refiner = candidate_refiner
            svc = IdentifierService(
                vision=vision,
                refiner=refiner,
                enable_image_search=not args.no_image_search,
            )
            if args.item_id is not None:
                item = svc.identify_item(
                    conn,
                    args.item_id,
                    hint=args.hint,
                    ip_scope=args.ip_scope,
                    condition=args.condition,
                    split_groups=not args.no_split,
                )
                children = models.list_children(conn, item["id"])
                console.print(
                    f"[green]#{item['id']} 已识别[/green] [{item['item_type']}] "
                    f"标题: {item['title']} | 柄名: {item['series_name'] or '-'} | 子项: {len(children)}"
                )
            else:
                items = svc.identify_all_raw(
                    conn,
                    hint=args.hint,
                    ip_scope=args.ip_scope,
                    condition=args.condition,
                    split_groups=not args.no_split,
                )
                console.print(f"[green]批量识别完成：{len(items)} 条[/green]")
                for it in items:
                    console.print(
                        f"  #{it['id']} [{it['item_type']}] -> {it['title']} "
                        f"(柄名={it['series_name'] or '-'}, JAN={it['jan_code'] or '-'})"
                    )
            return 0

        if args.command == "price":
            platforms = [p.strip() for p in args.platforms.split(",") if p.strip()]
            svc = PriceService()
            if args.keyword:
                summary = svc.price_keyword(
                    args.keyword,
                    platforms=platforms,
                    limit_per_platform=args.limit,
                    conn=conn,
                    save_to_db=True,
                )
                render_summary(summary, console)
            else:
                results = svc.price_all_identified(
                    conn,
                    platforms=platforms,
                    limit_per_platform=args.limit,
                )
                if not results:
                    console.print("[yellow]没有 status=identified 的待查价商品[/yellow]")
                for item_id, summary in results:
                    console.print(f"\n[bold]=== 商品 #{item_id} ===[/bold]")
                    render_summary(summary, console)
            return 0

        if args.command == "review":
            counts = review_all(conn)
            console.print(f"[cyan]确认完成：{counts}[/cyan]")
            return 0

        if args.command == "review-ui":
            env = dict(os.environ)
            env["GOODS_DB_PATH"] = str(args.db)
            web_script = Path(__file__).resolve().parent / "reviewer" / "web.py"
            cmd = [sys.executable, "-m", "streamlit", "run", str(web_script), "--server.port", str(args.port)]
            console.print(f"[green]正在启动 Group 可视化审核台[/green]: http://localhost:{args.port}")
            return subprocess.call(cmd, env=env)

        if args.command == "export":
            res = export_approved_pack(conn, output_dir=args.out)
            console.print(
                f"[green]已导出 {res['count']} 件已批准商品[/green]\n"
                f"  目录: {res['output_dir']}\n"
                f"  表格: {res['csv_path']}\n"
                f"  文案: {res['md_path']}"
            )
            return 0

        if args.command == "publish":
            pub = Publisher(conn, mode=args.mode, serial=args.serial)
            res = pub.run()
            console.print(f"[cyan]执行结束 ({args.mode})：{res}[/cyan]")
            return 0

        if args.command == "status":
            _print_status_table(conn, console, args.status_filter)
            return 0

        return 1
    finally:
        conn.close()


def _handle_device(args: argparse.Namespace, console: Console) -> int:
    serial = discover_or_connect(args.serial, try_mumu=True)
    if not serial:
        console.print(
            "[yellow]未检测到在线真机或 MuMu 12 模拟器。[/yellow]\n"
            "提示：启动 MuMu 12 后，在模拟器设置中开启 ADB 调试（默认端口 16384），再重新运行本命令。"
        )
        return 1

    if args.action == "check":
        console.print(f"[green]已连接设备[/green]: {serial}")
        for d in list_connected_devices():
            console.print(f"  - {d['serial']} | {d['model']} | Android {d['android']}")
        return 0

    out = dump_ui_hierarchy(serial, args.out)
    console.print(f"[green]已导出当前界面 UI 控件树至[/green]: {out}")
    return 0


def _print_status_table(conn, console: Console, status_filter: str | None) -> None:
    items = models.list_items(conn, status_filter)
    if not items:
        console.print("[yellow]当前数据库暂无匹配商品[/yellow]")
        return
    table = Table(title=f"商品列表（共 {len(items)} 条）", show_header=True)
    table.add_column("ID", justify="right", width=4)
    table.add_column("类型/父组", width=13)
    table.add_column("状态", width=14)
    table.add_column("柄名/系列", width=16)
    table.add_column("参考价", width=15)
    table.add_column("建议/终价", width=14)
    table.add_column("标题", overflow="fold")
    for it in items:
        ref = (
            f"¥{it['ref_price_min']}~{it['ref_price_max']}"
            if it["ref_price_min"] is not None
            else "-"
        )
        pr = f"{it['suggested_price'] or '-'} / {it['final_price'] or '-'}"
        kind = it.get("item_type") or "single"
        if it.get("parent_id"):
            kind = f"↳#{it['parent_id']}"
        table.add_row(
            str(it["id"]),
            kind,
            it["status"],
            (it.get("series_name") or "-")[:16],
            ref,
            pr,
            (it["title"] or "(未识别)")[:35],
        )
    console.print(table)


if __name__ == "__main__":
    raise SystemExit(main())
