"""查价模块命令行工具：支持单关键词实时查价、历史记录查看与批量查价入库。"""
from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src import models
from src.pricing.service import PriceService
from src.pricing.types import PriceSummary


def render_summary(summary: PriceSummary, console: Console, max_rows: int = 12) -> None:
    console.print(
        f"\n[bold cyan]关键词[/bold cyan]: {summary.keyword}  "
        f"[dim](汇率 1 JPY = {summary.fx_rate_jpy_cny:.5f} CNY)[/dim]"
    )
    console.print(
        f"样本: 共 [bold]{summary.total_count}[/bold] 条 "
        f"（已售 [green]{summary.sold_count}[/green] / 在售 {summary.on_sale_count}）"
    )
    if summary.suggested_price is not None:
        console.print(
            f"参考区间: [bold yellow]¥{summary.ref_price_min} ~ ¥{summary.ref_price_max}[/bold yellow]  "
            f"建议挂价: [bold green]¥{summary.suggested_price}[/bold green] (RMB)"
        )
    else:
        console.print("[yellow]未能估算出有效参考价[/yellow]")

    for plat, err in summary.errors.items():
        console.print(f"[red][{plat}] 查询失败: {err}[/red]")

    if not summary.listings:
        return

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("平台", width=9)
    table.add_column("状态", width=6)
    table.add_column("原价", justify="right", width=11)
    table.add_column("折合RMB", justify="right", width=9)
    table.add_column("标题", overflow="fold")

    sorted_rows = sorted(
        summary.listings,
        key=lambda x: (not x.is_sold, x.price_cny if x.price_cny is not None else 1e9),
    )
    for item in sorted_rows[:max_rows]:
        status_label = "[green]已售[/green]" if item.is_sold else "在售"
        raw_str = f"{item.price_raw:,.0f} {item.currency}"
        cny_str = f"¥{item.price_cny:.1f}" if item.price_cny is not None else "-"
        table.add_row(item.platform, status_label, raw_str, cny_str, item.listing_title[:60])

    console.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.pricing.cli",
        description="谷子跨平台查价与历史行情工具（Mercari JP / Surugaya）",
    )
    parser.add_argument("keyword", nargs="?", help="检索关键词或 JAN 条形码")
    parser.add_argument(
        "--platforms",
        default="mercari,surugaya",
        help="逗号分隔的平台列表，默认 mercari,surugaya",
    )
    parser.add_argument("--limit", type=int, default=12, help="每个平台最大抓取条数（默认 12）")
    parser.add_argument("--db", type=Path, default=models.DEFAULT_DB_PATH, help="SQLite 数据库路径")
    parser.add_argument("--no-save", action="store_true", help="仅查看结果，不写入 price_history")
    parser.add_argument(
        "--all-identified",
        action="store_true",
        help="批量为数据库中所有 identified 状态商品查价并推进到 pending_review",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="查看数据库 price_history 中的历史采集记录",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    console = Console()
    platforms = [p.strip() for p in args.platforms.split(",") if p.strip()]

    conn = models.connect(args.db)
    try:
        if args.history:
            rows = models.list_price_history(conn, keyword=args.keyword, limit=30)
            if not rows:
                console.print("[yellow]暂无历史查价记录[/yellow]")
                return 0
            table = Table(title="历史价格记录", show_header=True)
            table.add_column("时间", width=19)
            table.add_column("平台", width=9)
            table.add_column("状态", width=5)
            table.add_column("RMB", justify="right", width=8)
            table.add_column("关键词", width=20)
            table.add_column("标题", overflow="fold")
            for r in rows:
                table.add_row(
                    str(r["scraped_at"]),
                    r["platform"],
                    "已售" if r["is_sold"] else "在售",
                    f"¥{r['price_cny']:.1f}" if r["price_cny"] is not None else "-",
                    r["keyword"],
                    (r["listing_title"] or "")[:45],
                )
            console.print(table)
            return 0

        service = PriceService()
        if args.all_identified:
            results = service.price_all_identified(
                conn,
                platforms=platforms,
                limit_per_platform=args.limit,
            )
            if not results:
                console.print("[yellow]当前没有 status=identified 的待查价商品[/yellow]")
                return 0
            for item_id, summary in results:
                console.print(f"\n[bold]=== 商品 #{item_id} ===[/bold]")
                render_summary(summary, console)
            return 0

        if not args.keyword:
            build_parser().print_help()
            return 1

        summary = service.price_keyword(
            args.keyword,
            platforms=platforms,
            limit_per_platform=args.limit,
            conn=None if args.no_save else conn,
            save_to_db=not args.no_save,
        )
        render_summary(summary, console)
        if not args.no_save and summary.listings:
            console.print(f"[dim]已写入 {len(summary.listings)} 条行情至 {args.db}[/dim]")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
