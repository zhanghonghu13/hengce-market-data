import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "market.json"
STOCK_COUNT = int(os.getenv("MARKET_STOCK_COUNT", "50"))

# 实际持仓：即使不在市值前 STOCK_COUNT 名（非 ST）内，也要追加进股票池
HOLDINGS = ("sh600103", "sh601899", "sz002685")
HOLDING_NAMES = {"sh600103": "青山纸业", "sh601899": "紫金矿业", "sz002685": "华东重机"}

# 研究覆盖：实际持仓优先，其余按技术面评分补足，最多 MAX_RESEARCH 只（上限即 12）
MAX_RESEARCH = 12
RESEARCH_DELAY = float(os.getenv("MARKET_RESEARCH_DELAY", "0.8"))
RESEARCH_WINDOW_DAYS = 30
NEWS_LIMIT = 5
ANNOUNCEMENT_LIMIT = 5


def research_limit() -> int:
    try:
        requested = int(os.getenv("MARKET_RESEARCH_MAX", str(MAX_RESEARCH)))
    except ValueError:
        requested = MAX_RESEARCH
    return max(0, min(MAX_RESEARCH, requested))


def select_universe() -> list[tuple[str, str, str]]:
    frame = ak.stock_zh_a_spot_tx()
    required = {"code", "name", "zsz"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("腾讯现货列表未返回代码、名称和总市值")
    all_stocks = frame.loc[frame["code"].astype(str).str.match(r"^(sh|sz)\d{6}$")].copy()
    stocks = all_stocks.loc[~all_stocks["name"].astype(str).str.contains("ST|退", regex=True)].copy()
    stocks["marketCap"] = pd.to_numeric(stocks["zsz"], errors="coerce")
    stocks = stocks.dropna(subset=["marketCap"]).sort_values("marketCap", ascending=False)
    selected = stocks.head(STOCK_COUNT)
    if len(selected) < STOCK_COUNT:
        raise RuntimeError(f"有效股票池仅有 {len(selected)} 只，目标为 {STOCK_COUNT} 只")
    universe = [(str(row["code"])[2:], str(row["code"]), str(row["name"])) for _, row in selected.iterrows()]
    present = {symbol for _, symbol, _ in universe}
    spot_names = {str(row["code"]): str(row["name"]) for _, row in all_stocks.iterrows()}
    for symbol in HOLDINGS:
        if symbol in present:
            continue
        name = spot_names.get(symbol) or HOLDING_NAMES.get(symbol)
        if not name:
            raise RuntimeError(f"实际持仓 {symbol} 缺少可用名称，无法加入股票池")
        universe.append((symbol[2:], symbol, name))
        present.add(symbol)
    return universe


def fetch_stock(code: str, symbol: str, name: str, start: str, end: str) -> dict:
    frame = ak.stock_zh_a_hist_tx(symbol=symbol, start_date=start, end_date=end, adjust="qfq")
    required = {"date", "open", "close", "high", "low", "volume"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError(f"{code} 未返回有效日 K 数据")

    candles = []
    for row in frame.sort_values("date").to_dict(orient="records"):
        candle = {
            "date": str(row["date"])[:10],
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        }
        if all(candle[key] > 0 for key in ("open", "high", "low", "close")) and candle["volume"] >= 0:
            candles.append(candle)
    if len(candles) < 60:
        raise RuntimeError(f"{code} 有效日 K 不足 60 根")
    return {"code": code, "name": name, "candles": candles}


def _sma(closes: list[float], index: int, period: int) -> float | None:
    if index < period - 1:
        return None
    return sum(closes[index - period + 1:index + 1]) / period


def technical_score(candles: list[dict]) -> float:
    """技术面评分：沿用 dev/scan-candidates.ts 的均线/量价/动量/波动规则（不含回测项）。"""
    closes = [candle["close"] for candle in candles]
    index = len(closes) - 1
    latest = candles[index]
    ma5 = _sma(closes, index, 5)
    ma10 = _sma(closes, index, 10)
    ma20 = _sma(closes, index, 20)
    ma60 = _sma(closes, index, 60)
    window = candles[-20:]
    average_volume = sum(candle["volume"] for candle in window) / len(window)
    volume_ratio = latest["volume"] / average_volume if average_volume > 0 else 0.0
    high20 = max(candle["high"] for candle in window)
    ret5 = latest["close"] / closes[index - 5] - 1 if index >= 5 else 0.0
    ret20 = latest["close"] / closes[index - 20] - 1 if index >= 20 else 0.0

    rsi_window = closes[-15:]
    gains = 0.0
    losses = 0.0
    for position in range(1, len(rsi_window)):
        change = rsi_window[position] - rsi_window[position - 1]
        if change >= 0:
            gains += change
        else:
            losses -= change
    if losses == 0:
        rsi14 = 50.0 if gains == 0 else 100.0
    else:
        rsi14 = 100 - 100 / (1 + gains / losses)

    ranges = []
    for position in range(max(1, len(candles) - 14), len(candles)):
        current = candles[position]
        previous_close = candles[position - 1]["close"]
        ranges.append(max(
            current["high"] - current["low"],
            abs(current["high"] - previous_close),
            abs(current["low"] - previous_close),
        ))
    atr14 = sum(ranges) / len(ranges) if ranges else 0.0

    score = 0.0
    if ma20 is not None and latest["close"] > ma20:
        score += 18
    if ma20 is not None and ma60 is not None and ma20 > ma60:
        score += 15
    if ma5 is not None and ma10 is not None and ma5 > ma10:
        score += 12
    if ma60 is not None and latest["close"] > ma60:
        score += 10
    if 0 < ret20 < 0.25:
        score += 10
    if 0.9 <= volume_ratio <= 2.5:
        score += 8
    if latest["close"] >= high20 * 0.96:
        score += 8
    if rsi14 > 75:
        score -= 15
    if ret5 > 0.18:
        score -= 12
    if latest["close"] > 0 and atr14 / latest["close"] > 0.07:
        score -= 10
    return score


def select_research_targets(stocks: list[dict], symbol_by_code: dict[str, str], limit: int) -> list[str]:
    """研究目标：实际持仓优先，剩余名额按技术面评分从高到低补足。"""
    if limit <= 0:
        return []
    holdings = [stock["code"] for stock in stocks if symbol_by_code.get(stock["code"]) in HOLDINGS]
    targets = holdings[:limit]
    candidates = sorted(
        ((technical_score(stock["candles"]), stock["code"]) for stock in stocks if stock["code"] not in holdings),
        key=lambda item: (-item[0], item[1]),
    )
    for _, code in candidates:
        if len(targets) >= limit:
            break
        targets.append(code)
    return targets


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _research_call(call):
    """单个研究请求：失败后间隔重试 1 次，且每次调用后固定节流，控制请求速率与次数。"""
    try:
        try:
            return call()
        except Exception:
            time.sleep(RESEARCH_DELAY * 2)
            return call()
    finally:
        time.sleep(RESEARCH_DELAY)


def fetch_valuation(code: str) -> tuple[float | None, float | None]:
    frame = _research_call(lambda: ak.stock_value_em(symbol=code))
    required = {"数据日期", "PE(TTM)", "市净率"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("东方财富估值分析未返回 PE(TTM)/市净率")
    frame = frame.dropna(subset=["数据日期"])
    if frame.empty:
        raise RuntimeError("东方财富估值分析无有效数据日期")
    latest = frame.sort_values("数据日期").iloc[-1]
    return _finite(latest["PE(TTM)"]), _finite(latest["市净率"])


def fetch_fundamentals(code: str, symbol: str) -> tuple[dict, list[str]]:
    fundamentals = {"peTtm": None, "pb": None, "reportDate": None, "revenueYoy": None, "profitYoy": None, "roe": None}
    problems = []
    try:
        pe_ttm, pb = fetch_valuation(code)
        fundamentals["peTtm"] = pe_ttm
        fundamentals["pb"] = pb
        missing = [name for name, value in (("peTtm", pe_ttm), ("pb", pb)) if value is None]
        if missing:
            problems.append(f"估值缺失字段: {', '.join(missing)}")
    except Exception as error:
        problems.append(f"估值获取失败: {str(error)[:200]}")

    secucode = f"{code}.{symbol[:2].upper()}"
    try:
        frame = _research_call(lambda: ak.stock_financial_analysis_indicator_em(symbol=secucode, indicator="按报告期"))
        if frame is None or frame.empty or "REPORT_DATE" not in frame.columns:
            raise RuntimeError("东方财富主要指标未返回报告期数据")
        frame = frame.assign(REPORT_DATE=pd.to_datetime(frame["REPORT_DATE"], errors="coerce")).dropna(subset=["REPORT_DATE"])
        if frame.empty:
            raise RuntimeError("东方财富主要指标无有效报告期")
        latest = frame.sort_values("REPORT_DATE", ascending=False).iloc[0]
        fundamentals["reportDate"] = latest["REPORT_DATE"].strftime("%Y-%m-%d")
        fundamentals["revenueYoy"] = _finite(latest.get("TOTALOPERATEREVETZ"))
        fundamentals["profitYoy"] = _finite(latest.get("PARENTNETPROFITTZ"))
        fundamentals["roe"] = _finite(latest.get("ROEJQ"))
        missing = [name for name in ("revenueYoy", "profitYoy", "roe") if fundamentals[name] is None]
        if missing:
            problems.append(f"主要指标缺失字段: {', '.join(missing)}")
    except Exception as error:
        problems.append(f"主要指标获取失败: {str(error)[:200]}")
    return fundamentals, problems


def _within_window(published, start: str, end: str) -> str | None:
    if pd.isna(published):
        return None
    day = published.strftime("%Y-%m-%d")
    return day if start <= day <= end else None


def _latest_items(rows: list[tuple], limit: int) -> list[dict]:
    rows.sort(key=lambda item: item[0], reverse=True)
    items = []
    seen = set()
    for _, day, title, url in rows:
        if url in seen:
            continue
        seen.add(url)
        items.append({"date": day, "title": title, "url": url})
        if len(items) >= limit:
            break
    return items


def fetch_news(code: str, start: str, end: str) -> list[dict]:
    frame = _research_call(lambda: ak.stock_news_em(symbol=code))
    required = {"新闻标题", "发布时间", "新闻链接"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("东方财富个股新闻未返回标题、发布时间或链接")
    rows = []
    for row in frame.to_dict(orient="records"):
        published = pd.to_datetime(row.get("发布时间"), errors="coerce")
        title = str(row.get("新闻标题") or "").strip()
        url = str(row.get("新闻链接") or "").strip()
        day = _within_window(published, start, end)
        if day is None or not title or not url.startswith("http"):
            continue
        rows.append((published, day, title, url))
    return _latest_items(rows, NEWS_LIMIT)


def fetch_announcements(code: str, start: str, end: str) -> list[dict]:
    frame = _research_call(lambda: ak.stock_individual_notice_report(symbol=code, indicator="全部", start_date=start, end_date=end))
    required = {"公告标题", "公告日期", "网址"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("东方财富个股公告未返回标题、公告日期或链接")
    rows = []
    for row in frame.to_dict(orient="records"):
        published = pd.to_datetime(row.get("公告日期"), errors="coerce")
        title = str(row.get("公告标题") or "").strip()
        url = str(row.get("网址") or "").strip()
        day = _within_window(published, start, end)
        if day is None or not title or not url.startswith("http"):
            continue
        rows.append((published, day, title, url))
    return _latest_items(rows, ANNOUNCEMENT_LIMIT)


def empty_research() -> dict:
    return {"peTtm": None, "pb": None, "reportDate": None, "revenueYoy": None, "profitYoy": None, "roe": None, "news": [], "announcements": []}


def fetch_research(code: str, symbol: str, start: str, end: str) -> tuple[dict, list[dict]]:
    problems: list[dict] = []
    fundamentals, fundamentals_problems = fetch_fundamentals(code, symbol)
    for message in fundamentals_problems:
        problems.append({"code": code, "section": "fundamentals", "message": message})
    research = {**fundamentals, "news": [], "announcements": []}
    try:
        research["news"] = fetch_news(code, start, end)
        if not research["news"]:
            problems.append({"code": code, "section": "news", "message": f"近 {RESEARCH_WINDOW_DAYS} 天无个股新闻"})
    except Exception as error:
        problems.append({"code": code, "section": "news", "message": str(error)[:200]})
    try:
        research["announcements"] = fetch_announcements(code, start, end)
        if not research["announcements"]:
            problems.append({"code": code, "section": "announcements", "message": f"近 {RESEARCH_WINDOW_DAYS} 天无公告"})
    except Exception as error:
        problems.append({"code": code, "section": "announcements", "message": str(error)[:200]})
    return research, problems


def main() -> None:
    if not 3 <= STOCK_COUNT <= 300:
        raise RuntimeError("MARKET_STOCK_COUNT 必须在 3 到 300 之间")
    now = datetime.now(timezone(timedelta(hours=8)))
    universe = select_universe()
    holding_set = set(HOLDINGS)
    print(f"已选择 {len(universe)} 只股票：腾讯 A 股总市值前 {STOCK_COUNT}（非 ST）+ 实际持仓补充", flush=True)
    stocks = []
    failures = []
    for index, (code, symbol, name) in enumerate(universe):
        try:
            stock = fetch_stock(code, symbol, name, "20240101", now.strftime("%Y%m%d"))
            stocks.append(stock)
            tag = " [持仓]" if symbol in holding_set else ""
            print(f"{index + 1}/{len(universe)} {code} {name}{tag}: {len(stock['candles'])} 根", flush=True)
        except Exception as error:
            failures.append({"code": code, "message": str(error)})
            print(f"{code} 获取失败: {error}", flush=True)
        if index < len(universe) - 1:
            time.sleep(0.35)

    minimum = max(3, int(STOCK_COUNT * 0.8))
    if len(stocks) < minimum:
        raise RuntimeError(f"可用股票仅 {len(stocks)} 只，低于要求的 {minimum} 只，未覆盖行情快照")

    # 研究数据属于增强信息：任何单只/单类失败只记入 researchFailures，不影响行情快照输出
    symbol_by_code = {code: symbol for code, symbol, _ in universe}
    targets = select_research_targets(stocks, symbol_by_code, research_limit())
    stock_by_code = {stock["code"]: stock for stock in stocks}
    research_failures = []
    start_day = (now - timedelta(days=RESEARCH_WINDOW_DAYS)).strftime("%Y-%m-%d")
    end_day = now.strftime("%Y-%m-%d")
    if targets:
        print(f"研究覆盖 {len(targets)} 只：{', '.join(targets)}（窗口 {start_day} ~ {end_day}）", flush=True)
    for position, code in enumerate(targets, start=1):
        try:
            research, problems = fetch_research(code, symbol_by_code[code], start_day, end_day)
        except Exception as error:
            research = empty_research()
            problems = [{"code": code, "section": "research", "message": str(error)[:200]}]
        stock_by_code[code]["research"] = research
        research_failures.extend(problems)
        pending = len(research["news"]) + len(research["announcements"])
        print(
            f"研究 {position}/{len(targets)} {code}: 新闻 {len(research['news'])} 条，公告 {len(research['announcements'])} 条，问题 {len(problems)} 项（条目合计 {pending}）",
            flush=True,
        )

    payload = {
        "source": "AKShare",
        "provider": "腾讯行情 / stock_zh_a_hist_tx",
        "researchProvider": "东方财富 / stock_value_em、stock_financial_analysis_indicator_em、stock_news_em、stock_individual_notice_report",
        "universe": f"腾讯 A 股总市值前 {STOCK_COUNT}（非 ST）+ 实际持仓补充（{'、'.join(HOLDINGS)}）",
        "generatedAt": now.isoformat(timespec="seconds"),
        "dataAsOf": max(stock["candles"][-1]["date"] for stock in stocks),
        "adjust": "qfq",
        "stocks": stocks,
        "failures": failures,
        "researchFailures": research_failures,
    }
    if OUTPUT.exists():
        previous = json.loads(OUTPUT.read_text(encoding="utf-8"))
        # research 位于每只 stock 内，stocks 比较已覆盖研究字段；researchFailures 一并比较，研究变化可触发提交
        if previous.get("stocks") == stocks and previous.get("researchFailures") == research_failures:
            print("NO_CHANGE: 行情、股票池与研究数据没有变化", flush=True)
            return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"已写入 {OUTPUT}，共 {len(stocks)} 只股票，{len(failures)} 只失败，研究问题 {len(research_failures)} 项", flush=True)


if __name__ == "__main__":
    main()
