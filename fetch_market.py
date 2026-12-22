import gzip
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT
OUTPUT_MARKET = OUTPUT_DIR / "market.json"
OUTPUT_SCREENER = OUTPUT_DIR / "screener.json"
OUTPUT_MANIFEST = OUTPUT_DIR / "manifest.json"

# 实际持仓：即使不在粗筛前 DEEP_LIMIT 名内，也要追加进深度池
HOLDINGS = ("sh600103", "sh601899", "sz002685", "sh600988")
HOLDING_NAMES = {"sh600103": "青山纸业", "sh601899": "紫金矿业", "sz002685": "华东重机", "sh600988": "赤峰黄金"}

# 第一层：全市场粗筛 → 深度池
DEEP_DEFAULT = 80
DEEP_MIN = 20
DEEP_MAX = 120
SCREENER_VERSION = "mf-v1"
WEIGHTS = {"momentum": 0.35, "volumePrice": 0.25, "volatility": 0.20, "liquidity": 0.20}
EXTREME_RET60 = 300.0  # 近 60 日涨幅超过该值(%)视为极端上涨，不选
RET_OVERHEAT_START = 10.0  # 5 日涨幅超过该值(%)后扣分

# 量比 / 换手率甜点映射（分段线性，横坐标: 量比(倍) / 换手率(%)，纵坐标: 0..100 分）
VOLUME_RATIO_KNOTS = ((0.3, 5), (0.5, 25), (0.8, 55), (1.0, 70), (1.3, 85), (1.8, 95), (2.5, 100), (3.5, 95), (5.0, 80), (7.0, 55), (10.0, 30), (15.0, 10), (25.0, 0))
TURNOVER_KNOTS = ((0.2, 5), (0.5, 20), (1.0, 45), (1.5, 62), (2.5, 82), (4.0, 94), (6.0, 100), (9.0, 88), (12.0, 72), (18.0, 48), (25.0, 28), (35.0, 10), (50.0, 0))

FILTER_NOTES = [
    "样本：腾讯沪深京 A 股快照（sh/sz/bj 六位代码）；剔除名称含 ST/退市标记、名称以 N/C 开头的新股、停牌或成交额为 0、价格/成交额/换手率/市值无效的股票",
    "剔除一字涨停（振幅为 0 且涨幅达到所在板块涨停幅度：主板 10%、创业板/科创板 20%、北交所 30%）无法买入的股票",
    "剔除近 60 日涨幅超过 300% 的极端上涨股票",
    "缺失值：5/20/60 日涨幅恰为 0.00 视为快照缺失；20/60 日动量缺失按中性 50 分参与加权，5 日缺失不扣分；无法获取的数值输出 null",
    "动量 Momentum 35%：20 日涨幅百分位×0.55 + 60 日涨幅百分位×0.45；5 日涨幅超过 10% 后线性扣分（10%→20% 扣 0→15 分，超过 20% 每 1% 再扣 2 分，最多扣 35 分）",
    "量价 VolumePrice 25%：量比甜点映射×0.40（1.0–2.5 倍较优）+ 换手率甜点映射×0.25（2.5%–6% 较优）+ 量价配合×0.35（50 + 50×涨跌方向×量比相对 1 倍的扩张：放量上涨加分、放量下跌减分）",
    "波动 Volatility 20%：有效振幅 = max(当日振幅, |当日涨跌幅|)，横截面百分位越低越好；|涨跌幅| 超过 7%、有效振幅超过 10% 后线性扣分，避免异常波动",
    "流动性 Liquidity 20%：ln(成交额)×0.6 + ln(流通市值)×0.4，分别按中位数/MAD 稳健标准化并截断在 ±2.5 后线性映射到 0–100",
    "研究观察分 = 0.35×动量 + 0.25×量价 + 0.20×波动 + 0.20×流动性（因子保留 1 位小数，观察分保留 2 位）；按观察分降序、代码升序做研究排序；前 N 名 + 实际持仓 + 临时自选（MARKET_EXTRA_SYMBOLS）进入研究池，仅决定后续行情覆盖，不是推荐名单",
    "口径与声明：涨跌幅/换手率/振幅为百分数数值（2.02 即 +2.02%），成交额/总市值/流通市值为元，量比为倍；全部来自腾讯实时快照；当前因子权重未通过样本外验证，观察分只用于研究排序、缩小观察范围，不代表上涨概率或收益，不应单独作为买入依据",
]

# 第二层：深度池行情（腾讯 qfq 日 K，基础历史 2024 起 + 每日增量合并）
HIST_START = "20240101"
INCREMENTAL_LOOKBACK_DAYS = 5
HIST_DELAY = 0.25  # 串行抓取，每只之间节流 0.2–0.35s
MIN_CANDLES = 60
MIN_COVERAGE_NUM, MIN_COVERAGE_DEN = 4, 5  # 有效历史（新抓 + 旧历史兜底）至少覆盖 80% 才允许覆盖快照

# 研究覆盖：实际持仓优先，其余按深度池粗筛排名补足，最多 MAX_RESEARCH 只（上限即 12）
MAX_RESEARCH = 12
RESEARCH_DELAY = float(os.getenv("MARKET_RESEARCH_DELAY", "0.8"))
RESEARCH_WINDOW_DAYS = 30
NEWS_LIMIT = 5
ANNOUNCEMENT_LIMIT = 5

SPOT_REQUIRED = {"code", "name", "zxj", "zdf", "zdf_d5", "zdf_d20", "zdf_d60", "zdf_y", "hsl", "lb", "zf", "turnover", "volume", "zsz", "ltsz", "pe_ttm", "pn", "state"}


def deep_limit() -> int:
    raw = os.getenv("MARKET_DEEP_COUNT", str(DEEP_DEFAULT))
    try:
        requested = int(raw)
    except ValueError:
        print(f"MARKET_DEEP_COUNT={raw!r} 无效，使用默认 {DEEP_DEFAULT}", flush=True)
        return DEEP_DEFAULT
    clamped = max(DEEP_MIN, min(DEEP_MAX, requested))
    if clamped != requested:
        print(f"MARKET_DEEP_COUNT={requested} 超出 {DEEP_MIN}..{DEEP_MAX}，已限制为 {clamped}", flush=True)
    return clamped


def extra_symbols() -> list[str]:
    """临时自选：MARKET_EXTRA_SYMBOLS 逗号分隔，支持 sh600103 / 600103 两种写法。"""
    result: list[str] = []
    for token in os.getenv("MARKET_EXTRA_SYMBOLS", "").split(","):
        item = token.strip().lower()
        if not item:
            continue
        if re.fullmatch(r"(sh|sz|bj)\d{6}", item):
            symbol = item
        elif re.fullmatch(r"\d{6}", item):
            symbol = ("sh" if item[0] == "6" else "sz" if item[0] in ("0", "3") else "bj") + item
        else:
            print(f"忽略无效的临时自选代码: {token.strip()!r}", flush=True)
            continue
        if symbol not in result:
            result.append(symbol)
    return result


def research_limit() -> int:
    try:
        requested = int(os.getenv("MARKET_RESEARCH_MAX", str(MAX_RESEARCH)))
    except ValueError:
        requested = MAX_RESEARCH
    return max(0, min(MAX_RESEARCH, requested))


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _number(value, digits: int = 2) -> float | None:
    number = _finite(value)
    return None if number is None else round(number, digits)


def _money(value) -> int | None:
    """转为以元为单位的整数金额，避免浮点尾差。"""
    number = _finite(value)
    return None if number is None else int(round(number))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def limit_ratio(symbol: str, code: str) -> float:
    """所在板块涨跌停幅度(%)；symbol 为带交易所前缀的腾讯代码（如 sh600519 / bj920097）。"""
    if symbol.startswith("bj"):
        return 30.0
    if code.startswith(("300", "301", "302", "688", "689")):
        return 20.0
    return 10.0


def board_name(symbol: str, stock_type: str) -> str:
    kind = str(stock_type or "").strip().upper()
    if kind == "GP-A-KCB":
        return "科创板"
    if kind == "GP-A-CYB":
        return "创业板"
    if symbol.startswith("bj") or kind == "GP":
        return "北交所"
    return "沪市主板" if symbol.startswith("sh") else "深市主板"


# ---------------------------------------------------------------------------
# 第一层：全市场腾讯快照 → 过滤 → 四因子打分 → 排名
# ---------------------------------------------------------------------------

def load_spot() -> tuple[list[dict], dict[str, str]]:
    """拉取沪深京全部 A 股实时快照（stock_zh_a_spot_tx，字段为腾讯原始列）。"""
    frame = ak.stock_zh_a_spot_tx()
    if frame is None or frame.empty or not SPOT_REQUIRED.issubset(frame.columns):
        raise RuntimeError("腾讯全市场快照未返回预期的沪深京 A 股字段")
    records: list[dict] = []
    names: dict[str, str] = {}
    seen: set[str] = set()
    for row in frame.to_dict(orient="records"):
        symbol = str(row.get("code") or "").strip().lower()
        name = str(row.get("name") or "").strip()
        if not re.fullmatch(r"(sh|sz|bj)\d{6}", symbol) or symbol in seen or not name:
            continue
        seen.add(symbol)
        names[symbol] = name
        records.append({
            "symbol": symbol,
            "code": symbol[2:],
            "name": name,
            "price": _finite(row.get("zxj")),            # 最新价（元）
            "change_pct": _finite(row.get("zdf")),       # 当日涨跌幅（%）
            "ret5": _finite(row.get("zdf_d5")),          # 5 日涨跌幅（%）
            "ret20": _finite(row.get("zdf_d20")),        # 20 日涨跌幅（%）
            "ret60": _finite(row.get("zdf_d60")),        # 60 日涨跌幅（%）
            "ytd": _finite(row.get("zdf_y")),            # 年初至今涨跌幅（%）
            "turnover_rate": _finite(row.get("hsl")),    # 换手率（%）
            "volume_ratio": _finite(row.get("lb")),      # 量比（倍）
            "amplitude": _finite(row.get("zf")),         # 振幅（%）
            "amount_wan": _finite(row.get("turnover")),  # 成交额（万元）
            "volume": _finite(row.get("volume")),        # 成交量（手）
            "mkt_cap_yi": _finite(row.get("zsz")),       # 总市值（亿元）
            "float_cap_yi": _finite(row.get("ltsz")),    # 流通市值（亿元）
            "pe_ttm": _finite(row.get("pe_ttm")),        # 市盈率 TTM
            "pb": _finite(row.get("pn")),                # 市净率
            "state": str(row.get("state") or "").strip(),
            "stock_type": str(row.get("stock_type") or "").strip(),
        })
    if len(records) < 1000:
        raise RuntimeError(f"腾讯全市场快照仅返回 {len(records)} 只沪深京 A 股，数量异常")
    return records, names


def coarse_filter(records: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """粗筛过滤：剔除 ST/退市、N/C 新股、停牌无成交、一字涨停、极端上涨。"""
    rows: list[dict] = []
    dropped = {"name": 0, "new": 0, "suspended": 0, "limit_up": 0, "extreme": 0}
    for item in records:
        name = item["name"]
        if "ST" in name.upper() or "退" in name:
            dropped["name"] += 1
            continue
        # 腾讯名称前缀：N = 上市首日，C = 上市次日至第 5 日
        if re.match(r"^[NC]", name):
            dropped["new"] += 1
            continue
        if (
            item["price"] is None or item["price"] <= 0
            or item["amount_wan"] is None or item["amount_wan"] <= 0
            or item["volume"] is None or item["volume"] <= 0
            or item["turnover_rate"] is None or item["turnover_rate"] <= 0
            or item["mkt_cap_yi"] is None or item["mkt_cap_yi"] <= 0
            or item["float_cap_yi"] is None or item["float_cap_yi"] <= 0
            or item["state"] == "S"
        ):
            dropped["suspended"] += 1
            continue
        change_pct = item["change_pct"] if item["change_pct"] is not None else 0.0
        amplitude = item["amplitude"] if item["amplitude"] is not None else 0.0
        # 一字涨停：全天振幅为 0 且涨幅达到涨停幅度，买不进去
        if amplitude <= 0 and change_pct >= limit_ratio(item["symbol"], item["code"]) - 0.5:
            dropped["limit_up"] += 1
            continue
        if item["ret60"] is not None and item["ret60"] > EXTREME_RET60:
            dropped["extreme"] += 1
            continue
        rows.append(item)
    return rows, dropped


def _interp(value: float, knots: tuple[tuple[float, float], ...]) -> float:
    if value <= knots[0][0]:
        return float(knots[0][1])
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if value <= x1:
            return y0 + (y1 - y0) * (value - x0) / (x1 - x0)
    return float(knots[-1][1])


def _pct_ranks(values: list[float | None]) -> list[float | None]:
    """横截面百分位：最低 0、最高 100，并列取平均名次；None 保持 None。"""
    indexed = sorted((value, index) for index, value in enumerate(values) if value is not None)
    out: list[float | None] = [None] * len(values)
    count = len(indexed)
    if count == 0:
        return out
    if count == 1:
        out[indexed[0][1]] = 50.0
        return out
    start = 0
    while start < count:
        end = start
        while end + 1 < count and indexed[end + 1][0] == indexed[start][0]:
            end += 1
        average_rank = (start + 1 + end + 1) / 2.0  # 1 基名次
        score = (average_rank - 1.0) / (count - 1.0) * 100.0
        for position in range(start, end + 1):
            out[indexed[position][1]] = score
        start = end + 1
    return out


def _robust_scores(values: list[float | None]) -> list[float | None]:
    """对数 + 中位数/MAD 稳健标准化，截断 ±2.5 后线性映射到 0..100。"""
    logs = {index: math.log(value) for index, value in enumerate(values) if value is not None and value > 0}
    out: list[float | None] = [None] * len(values)
    if len(logs) < 2:
        return out
    samples = list(logs.values())
    median = statistics.median(samples)
    mad = statistics.median([abs(sample - median) for sample in samples])
    scale = 1.4826 * mad
    if scale <= 0:
        return _pct_ranks([math.log(value) if value is not None and value > 0 else None for value in values])
    for index, sample in logs.items():
        z = _clamp((sample - median) / scale, -2.5, 2.5)
        out[index] = (z + 2.5) * 20.0
    return out


def _zero_as_missing(value: float | None) -> float | None:
    """腾讯快照里 5/20/60 日涨幅恰为 0.00 多为缺失占位（次新、长期停牌、字段缺算），按缺失处理。"""
    return None if value is None or value == 0 else value


def overheat_penalty(ret5: float | None) -> float:
    """5 日过热扣分：<=10% 不扣；10%→20% 线性扣 0→15 分；>20% 每 1% 再扣 2 分，最多 35 分。"""
    if ret5 is None or ret5 <= RET_OVERHEAT_START:
        return 0.0
    if ret5 <= 20.0:
        return (ret5 - RET_OVERHEAT_START) * 1.5
    return min(35.0, 15.0 + (ret5 - 20.0) * 2.0)


def compute_factors(rows: list[dict]) -> None:
    """给每行写入 factors(momentum/volumePrice/volatility/liquidity，0..100) 与 score。"""
    ret5 = [_zero_as_missing(row["ret5"]) for row in rows]
    ret20 = [_zero_as_missing(row["ret20"]) for row in rows]
    ret60 = [_zero_as_missing(row["ret60"]) for row in rows]
    rank20 = _pct_ranks(ret20)
    rank60 = _pct_ranks(ret60)
    effective_amplitude = []
    for row in rows:
        change = row["change_pct"] if row["change_pct"] is not None else 0.0
        amplitude = row["amplitude"] if row["amplitude"] is not None else 0.0
        effective_amplitude.append(max(amplitude, abs(change)))
    amplitude_high = _pct_ranks(effective_amplitude)
    amount_scores = _robust_scores([row["amount_wan"] for row in rows])
    cap_scores = _robust_scores([row["float_cap_yi"] for row in rows])

    for index, row in enumerate(rows):
        change = row["change_pct"] if row["change_pct"] is not None else 0.0
        ratio = row["volume_ratio"] if row["volume_ratio"] is not None and row["volume_ratio"] > 0 else None
        turnover = row["turnover_rate"]

        # 动量 35%：20 日(0.55) + 60 日(0.45) 百分位，缺失按中性 50 计，5 日过热扣分
        base = 0.55 * (rank20[index] if rank20[index] is not None else 50.0) \
            + 0.45 * (rank60[index] if rank60[index] is not None else 50.0)
        momentum = _clamp(base - overheat_penalty(ret5[index]), 0.0, 100.0)

        # 量价 25%：量比甜点 0.40 + 换手率甜点 0.25 + 量价配合 0.35
        ratio_score = _interp(ratio, VOLUME_RATIO_KNOTS) if ratio is not None else 50.0
        turnover_score = _interp(turnover, TURNOVER_KNOTS) if turnover is not None else 50.0
        expansion = _clamp((ratio - 1.0) / 1.5, -1.0, 1.0) if ratio is not None else 0.0
        coherence = 50.0 + 50.0 * _clamp(change / 5.0, -1.0, 1.0) * expansion
        volume_price = 0.40 * ratio_score + 0.25 * turnover_score + 0.35 * coherence

        # 波动 20%：有效振幅百分位越低越好，异常波动（|涨跌幅|、振幅过大）扣分
        penalty = min(30.0, max(0.0, (abs(change) - 7.0) * 2.0)) \
            + min(20.0, max(0.0, (effective_amplitude[index] - 10.0) * 2.0))
        volatility = _clamp(100.0 - amplitude_high[index] - penalty, 0.0, 100.0)

        # 流动性 20%：成交额 0.6 + 流通市值 0.4（对数稳健归一）
        liquidity = 0.6 * amount_scores[index] + 0.4 * cap_scores[index]

        factors = {
            "momentum": round(momentum, 1),
            "volumePrice": round(volume_price, 1),
            "volatility": round(volatility, 1),
            "liquidity": round(liquidity, 1),
        }
        row["factors"] = factors
        # 综合分直接由保留 1 位小数的因子加权，保证输出可复算
        row["score"] = round(
            WEIGHTS["momentum"] * factors["momentum"]
            + WEIGHTS["volumePrice"] * factors["volumePrice"]
            + WEIGHTS["volatility"] * factors["volatility"]
            + WEIGHTS["liquidity"] * factors["liquidity"],
            2,
        )


def build_screener_stocks(rows: list[dict]) -> list[dict]:
    """按 score 降序、code 升序排名，生成 screener.json 的 stocks（全量有效市场股票）。"""
    ordered = sorted(rows, key=lambda row: (-row["score"], row["code"]))
    stocks: list[dict] = []
    for position, row in enumerate(ordered, start=1):
        row["rank"] = position
        amount_wan = row["amount_wan"]
        mkt_cap_yi = row["mkt_cap_yi"]
        float_cap_yi = row["float_cap_yi"]
        stocks.append({
            "code": row["code"],
            "symbol": row["symbol"],
            "name": row["name"],
            "price": _number(row["price"], 2),
            "changePct": _number(row["change_pct"], 2),
            "ret5": _number(_zero_as_missing(row["ret5"]), 2),
            "ret20": _number(_zero_as_missing(row["ret20"]), 2),
            "ret60": _number(_zero_as_missing(row["ret60"]), 2),
            "ytd": _number(_zero_as_missing(row["ytd"]), 2),
            "turnoverRate": _number(row["turnover_rate"], 2),
            "volumeRatio": _number(_zero_as_missing(row["volume_ratio"]), 2),
            "amplitude": _number(row["amplitude"], 2),
            "amount": _money(amount_wan * 10000) if amount_wan is not None else None,
            "mktCap": _money(mkt_cap_yi * 100000000) if mkt_cap_yi is not None else None,
            "floatMktCap": _money(float_cap_yi * 100000000) if float_cap_yi is not None else None,
            "peTtm": _number(row["pe_ttm"], 2),
            "pb": _number(row["pb"], 2),
            "score": row["score"],
            "rank": position,
            "factors": row["factors"],
            "selectedDeep": False,
            "board": board_name(row["symbol"], row["stock_type"]),
        })
    return stocks


def build_deep_pool(screener_stocks: list[dict], names: dict[str, str], limit: int, holdings: tuple[str, ...], extras: list[str]) -> list[tuple[str, str, str, int | None]]:
    """深度池 = 粗筛前 limit 名 + 实际持仓 + 临时自选（去重）；返回 (symbol, code, name, rank|None)。"""
    rank_by_symbol = {stock["symbol"]: stock["rank"] for stock in screener_stocks}
    selected = screener_stocks[:limit]
    pool = [(stock["symbol"], stock["code"], stock["name"], stock["rank"]) for stock in selected]
    present = {symbol for symbol, _, _, _ in pool}
    for symbol in holdings:
        if symbol in present:
            continue
        name = names.get(symbol) or HOLDING_NAMES.get(symbol)
        if not name:
            raise RuntimeError(f"实际持仓 {symbol} 缺少可用名称，无法加入深度池")
        pool.append((symbol, symbol[2:], name, rank_by_symbol.get(symbol)))
        present.add(symbol)
    for symbol in extras:
        if symbol in present:
            continue
        name = names.get(symbol)
        if not name:
            print(f"忽略临时自选 {symbol}：腾讯全市场快照中不存在该代码", flush=True)
            continue
        pool.append((symbol, symbol[2:], name, rank_by_symbol.get(symbol)))
        present.add(symbol)
    for stock in screener_stocks:
        if stock["symbol"] in present:
            stock["selectedDeep"] = True
    return pool


# ---------------------------------------------------------------------------
# 第二层：深度池 qfq 日 K（基础历史 + 每日增量合并 + 旧历史兜底）
# ---------------------------------------------------------------------------

def fetch_hist(symbol: str, start: str, end: str) -> list[dict]:
    """腾讯前复权日 K（stock_zh_a_hist_tx），返回按日期升序的有效 K 线。"""
    frame = ak.stock_zh_a_hist_tx(symbol=symbol, start_date=start, end_date=end, adjust="qfq")
    required = {"date", "open", "close", "high", "low", "volume"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("未返回有效日 K 数据")
    by_date: dict[str, dict] = {}
    for row in frame.sort_values("date").to_dict(orient="records"):
        try:
            candle = {
                "date": str(row["date"])[:10],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
        except (TypeError, ValueError):
            continue
        values = (candle["open"], candle["high"], candle["low"], candle["close"], candle["volume"])
        if all(math.isfinite(value) for value in values) and min(candle["open"], candle["high"], candle["low"], candle["close"]) > 0 and candle["volume"] >= 0:
            by_date[candle["date"]] = candle
    if not by_date:
        raise RuntimeError("日 K 数据全部无效")
    return [by_date[day] for day in sorted(by_date)]


def _valid_previous(candles) -> bool:
    if not isinstance(candles, list) or len(candles) < MIN_CANDLES:
        return False
    for candle in candles:
        if not isinstance(candle, dict) or not isinstance(candle.get("date"), str):
            return False
        for key in ("open", "high", "low", "close", "volume"):
            value = candle.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return False
    return True


def _qfq_basis_changed(previous: list[dict], fresh: list[dict]) -> bool:
    """重叠交易日收盘价是否偏离（前复权基准随除权除息变化，需整段重抓）。"""
    fresh_close = {candle["date"]: candle["close"] for candle in fresh}
    for candle in previous:
        other = fresh_close.get(candle["date"])
        if other is not None and abs(other - candle["close"]) > max(0.02, abs(candle["close"]) * 0.003):
            return True
    return False


def resolve_history(symbol: str, prev_candles, end: str) -> tuple[list[dict] | None, bool, str | None, str]:
    """解析单只深度池历史：已有历史增量合并，新股票全量抓取；失败用旧历史兜底。

    返回 (candles|None, stale, error|None, mode)。
    """
    if _valid_previous(prev_candles):
        last_day = date.fromisoformat(prev_candles[-1]["date"][:10])
        start = (last_day - timedelta(days=INCREMENTAL_LOOKBACK_DAYS)).strftime("%Y%m%d")
        try:
            fresh = fetch_hist(symbol, start, end)
            if _qfq_basis_changed(prev_candles, fresh):
                # 前复权基准变化（如除权除息）：整段重抓，避免新旧复权价拼接错位
                merged = fetch_hist(symbol, HIST_START, end)
                mode = "qfq基准变化整段重抓"
            else:
                by_date = {candle["date"]: candle for candle in prev_candles}
                for candle in fresh:
                    by_date[candle["date"]] = candle
                merged = [by_date[day] for day in sorted(by_date)]
                mode = f"增量合并+{len(fresh)}根"
            if len(merged) < MIN_CANDLES:
                raise RuntimeError(f"合并后有效日 K 仅 {len(merged)} 根")
            return merged, False, None, mode
        except Exception as error:
            last_date = prev_candles[-1]["date"]
            return prev_candles, True, f"{str(error)[:160]}（沿用上次历史，截至 {last_date}，共 {len(prev_candles)} 根）", "旧历史兜底"
    try:
        fresh = fetch_hist(symbol, HIST_START, end)
        if len(fresh) < MIN_CANDLES:
            raise RuntimeError(f"有效日 K 不足 {MIN_CANDLES} 根（仅 {len(fresh)} 根）")
        return fresh, False, None, "全量"
    except Exception as error:
        return None, False, str(error)[:200], "失败"


# ---------------------------------------------------------------------------
# 研究数据（仅持仓 + 深度池高分，最多 MAX_RESEARCH 只；失败不阻塞）
# ---------------------------------------------------------------------------

def select_research_targets(stocks: list[dict], rank_by_code: dict[str, int], holding_symbols: tuple[str, ...], limit: int) -> list[str]:
    """研究目标：实际持仓优先，其余按粗筛综合分排名（深度池高分）补足。"""
    if limit <= 0:
        return []
    stock_codes = {stock["code"] for stock in stocks}
    targets = [symbol[2:] for symbol in holding_symbols if symbol[2:] in stock_codes]
    candidates = [stock["code"] for stock in stocks if stock["code"] not in targets]
    candidates.sort(key=lambda code: (0, rank_by_code[code], code) if code in rank_by_code else (1, 0, code))
    for code in candidates:
        if len(targets) >= limit:
            break
        targets.append(code)
    return targets[:limit]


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


# ---------------------------------------------------------------------------
# 输出与 NO_CHANGE
# ---------------------------------------------------------------------------

def load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        print(f"读取旧文件 {path.name} 失败（将按首次生成处理）: {error}", flush=True)
        return None


def _comparable(payload: dict) -> dict:
    """NO_CHANGE 比较：除 generatedAt 外的全部内容（覆盖 stocks、researchFailures、failures、staleCodes、selection 等）。"""
    return {key: value for key, value in payload.items() if key != "generatedAt"}


def write_json(path: Path, payload: dict) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def write_archive_json(path: Path, payload: dict) -> bool:
    if path.exists():
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                existing = json.load(handle)
            if isinstance(existing, dict) and _comparable(existing) == _comparable(payload):
                print(f"归档无变化：{path.relative_to(ROOT)}", flush=True)
                return False
        except Exception as error:
            print(f"读取旧归档 {path} 失败，将重新生成: {error}", flush=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    compressed = gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(compressed)
    print(f"已归档 {path.relative_to(ROOT)}（{len(compressed) / 1024:.1f} KiB）", flush=True)
    return True


def archive_daily_snapshots(data_as_of: str, generated_at: str, spot_records: list[dict], screener_payload: dict) -> None:
    archive_dir = OUTPUT_DIR / "archive"
    spot_payload = {
        "source": "AKShare",
        "provider": "腾讯行情 / stock_zh_a_spot_tx（过滤前沪深京全市场快照）",
        "generatedAt": generated_at,
        "dataAsOf": data_as_of,
        "marketCount": len(spot_records),
        "stocks": spot_records,
    }
    write_archive_json(archive_dir / "spot" / f"{data_as_of}.json.gz", spot_payload)
    write_archive_json(archive_dir / "screener" / f"{data_as_of}.json.gz", screener_payload)


def sha256_file(path: Path) -> tuple[str, int]:
    """按文件原始字节计算 sha256（小写十六进制）与字节数。"""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def manifest_version(market_hash: str, screener_hash: str) -> str:
    """版本号 = 两个数据文件 hash 的组合 sha256；任一文件变化都会产生新 version。"""
    return hashlib.sha256(f"{market_hash}:{screener_hash}".encode("ascii")).hexdigest()


def build_manifest(market_hash: str, market_bytes: int, screener_hash: str, screener_bytes: int, generated_at: str, data_as_of: str | None) -> dict:
    return {
        "version": manifest_version(market_hash, screener_hash),
        "generatedAt": generated_at,
        "dataAsOf": data_as_of,
        "marketHash": market_hash,
        "screenerHash": screener_hash,
        "marketBytes": market_bytes,
        "screenerBytes": screener_bytes,
    }


def _manifest_matches(existing, market_hash: str, screener_hash: str) -> bool:
    return (
        isinstance(existing, dict)
        and existing.get("marketHash") == market_hash
        and existing.get("screenerHash") == screener_hash
    )


def sync_manifest(generated_at: str, data_as_of: str | None, data_changed: bool) -> None:
    """按磁盘上 market.json / screener.json 的原始字节生成或校验 manifest.json。

    - 任一数据文件本次有变化（data_changed=True）：写 manifest.json（version 随之变化）。
    - 数据文件均 NO_CHANGE 且现有 manifest 的两个 hash 与磁盘文件一致：不改写 manifest，打印 NO_CHANGE。
    - 数据文件均 NO_CHANGE 但 manifest 缺失或 hash 不一致：只补写 manifest.json，不改写数据文件。
    """
    for path in (OUTPUT_MARKET, OUTPUT_SCREENER):
        if not path.exists():
            raise RuntimeError(f"缺少 {path.name}，无法生成 manifest.json")
    market_hash, market_bytes = sha256_file(OUTPUT_MARKET)
    screener_hash, screener_bytes = sha256_file(OUTPUT_SCREENER)
    existing = load_json(OUTPUT_MANIFEST)
    if not data_changed and _manifest_matches(existing, market_hash, screener_hash):
        print(
            f"NO_CHANGE: manifest.json 的 marketHash/screenerHash 与磁盘文件一致（version={existing.get('version')}），未改写任何文件",
            flush=True,
        )
        return
    manifest = build_manifest(market_hash, market_bytes, screener_hash, screener_bytes, generated_at, data_as_of)
    size = write_json(OUTPUT_MANIFEST, manifest)
    reason = "数据文件有变化" if data_changed else "现有 manifest 缺失或与磁盘文件 hash 不一致"
    print(
        f"已写入 {OUTPUT_MANIFEST}（{size} 字节，{reason}）：version={manifest['version']}，dataAsOf={data_as_of}，"
        f"market.json {market_bytes} 字节，screener.json {screener_bytes} 字节",
        flush=True,
    )


def manifest_only() -> None:
    """只校验/补写 manifest.json：不抓取网络、不改写 market.json 与 screener.json。"""
    now = datetime.now(timezone(timedelta(hours=8)))
    generated_at = now.isoformat(timespec="seconds")
    data_as_of = None
    for path in (OUTPUT_MARKET, OUTPUT_SCREENER):
        payload = load_json(path)
        if isinstance(payload, dict) and isinstance(payload.get("dataAsOf"), str):
            data_as_of = payload["dataAsOf"]
            break
    sync_manifest(generated_at, data_as_of, data_changed=False)


def main() -> None:
    started = time.time()
    limit = deep_limit()
    extras = extra_symbols()
    now = datetime.now(timezone(timedelta(hours=8)))
    end_day = now.strftime("%Y%m%d")
    generated_at = now.isoformat(timespec="seconds")

    previous_market = load_json(OUTPUT_MARKET)
    previous_screener = load_json(OUTPUT_SCREENER)
    previous_stocks: dict[str, dict] = {}
    if isinstance(previous_market, dict) and isinstance(previous_market.get("stocks"), list):
        for item in previous_market["stocks"]:
            if isinstance(item, dict) and isinstance(item.get("code"), str):
                previous_stocks[item["code"]] = item

    # 1) 全市场粗筛
    spot_records, names = load_spot()
    rows, dropped = coarse_filter(spot_records)
    if len(rows) < DEEP_MIN:
        raise RuntimeError(f"粗筛后有效股票仅 {len(rows)} 只，无法生成全市场筛选结果")
    compute_factors(rows)
    screener_stocks = build_screener_stocks(rows)
    pool = build_deep_pool(screener_stocks, names, limit, HOLDINGS, extras)
    deep_codes = [code for _, code, _, _ in pool]
    selected_symbols = {stock["symbol"] for stock in screener_stocks[:limit]} | set(HOLDINGS)
    extra_used = [symbol for symbol in extras if symbol in names and symbol not in selected_symbols]
    symbol_by_code = {code: symbol for symbol, code, _, _ in pool}
    print(
        f"全市场快照 {len(spot_records)} 只（沪深京）→ 过滤 ST/退 {dropped['name']}、N/C 新股 {dropped['new']}、停牌/无成交 {dropped['suspended']}、"
        f"一字涨停 {dropped['limit_up']}、60日极端上涨 {dropped['extreme']} → 有效样本 {len(rows)} 只",
        flush=True,
    )
    print("粗筛前10: " + "；".join(f"#{s['rank']} {s['name']}({s['code']}) {s['score']:.2f}" for s in screener_stocks[:10]), flush=True)
    print(
        f"深度池 {len(pool)} 只 = 粗筛前 {min(limit, len(screener_stocks))} 名 + 实际持仓/临时自选补充（{'、'.join(HOLDINGS)}{'、' + '、'.join(extra_used) if extra_used else ''}），开始抓取腾讯 qfq 日K",
        flush=True,
    )

    # 2) 深度池日 K：基础历史 + 每日增量合并；单只失败用旧历史兜底
    holding_set = set(HOLDINGS)
    extra_set = set(extra_used)
    stocks: list[dict] = []
    failures: list[dict] = []
    stale_codes: list[str] = []
    for index, (symbol, code, name, _rank) in enumerate(pool):
        previous = previous_stocks.get(code)
        prev_candles = previous.get("candles") if previous else None
        candles, stale, error, mode = resolve_history(symbol, prev_candles, end_day)
        tag = " [持仓]" if symbol in holding_set else (" [自选]" if symbol in extra_set else "")
        if candles is not None and not stale:
            stocks.append({"code": code, "name": name, "candles": candles})
            print(f"{index + 1}/{len(pool)} {code} {name}{tag}: {len(candles)} 根 · {mode} · 截至 {candles[-1]['date']}", flush=True)
        elif candles is not None:
            stocks.append({"code": code, "name": name, "candles": candles})
            stale_codes.append(code)
            failures.append({"code": code, "message": error})
            print(f"{index + 1}/{len(pool)} {code} {name}{tag}: 抓取失败，改用旧历史（截至 {candles[-1]['date']}，{len(candles)} 根）: {error}", flush=True)
        else:
            failures.append({"code": code, "message": error})
            print(f"{index + 1}/{len(pool)} {code} {name}{tag}: 获取失败: {error}", flush=True)
        if index < len(pool) - 1:
            time.sleep(HIST_DELAY)

    data_as_of = max(stock["candles"][-1]["date"] for stock in stocks)
    for stock in stocks:
        code = stock["code"]
        latest = stock["candles"][-1]["date"]
        if code in stale_codes or latest >= data_as_of:
            continue
        refreshed, _stale, error, mode = resolve_history(symbol_by_code[code], stock["candles"], end_day)
        if refreshed is not None and refreshed[-1]["date"] >= data_as_of:
            stock["candles"] = refreshed
            print(f"{code} 日K补抓成功：{mode} · 截至 {refreshed[-1]['date']}", flush=True)
        else:
            latest = stock["candles"][-1]["date"]
            stale_codes.append(code)
            message = f"日K落后于快照日期 {data_as_of}，补抓后仍截至 {latest}"
            if error:
                message += f"；{str(error)[:120]}"
            failures.append({"code": code, "message": message})
            print(f"{code} {message}", flush=True)
        time.sleep(HIST_DELAY)

    total = len(pool)
    fresh_count = len(stocks) - len(stale_codes)
    required = (total * MIN_COVERAGE_NUM + MIN_COVERAGE_DEN - 1) // MIN_COVERAGE_DEN
    if fresh_count == 0:
        raise RuntimeError(f"深度池日 K 本次全部抓取失败（{len(failures)} 只），拒绝用旧历史覆盖快照")
    if len(stocks) < required:
        raise RuntimeError(
            f"深度池日 K 有效 {len(stocks)}/{total} 只（新抓 {fresh_count} 只、旧历史兜底 {len(stale_codes)} 只），"
            f"低于 {MIN_COVERAGE_NUM * 100 // MIN_COVERAGE_DEN}% 覆盖要求（至少 {required} 只），保留既有快照不覆盖"
        )
    print(f"深度池行情完成：有效 {len(stocks)}/{total} 只（新抓 {fresh_count}、旧历史兜底 {len(stale_codes)}、失败 {len(failures)}），数据截至 {data_as_of}", flush=True)

    # 3) 研究数据：仅持仓 + 深度池高分，最多 12 只；失败只记入 researchFailures
    rank_by_code = {stock["code"]: stock["rank"] for stock in screener_stocks}
    targets = select_research_targets(stocks, rank_by_code, HOLDINGS, research_limit())
    stock_by_code = {stock["code"]: stock for stock in stocks}
    research_failures: list[dict] = []
    start_day = (now - timedelta(days=RESEARCH_WINDOW_DAYS)).strftime("%Y-%m-%d")
    research_end_day = now.strftime("%Y-%m-%d")
    if targets:
        print(f"研究覆盖 {len(targets)} 只：{', '.join(targets)}（窗口 {start_day} ~ {research_end_day}）", flush=True)
    for position, code in enumerate(targets, start=1):
        try:
            research, problems = fetch_research(code, symbol_by_code[code], start_day, research_end_day)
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

    # 4) 组装 market.json 与 screener.json
    selection = {
        "method": f"全市场腾讯快照四因子粗筛（动量35%/量价25%/波动20%/流动性20%）前 {limit} 名 + 实际持仓 + 临时自选进入深度池；深度池抓取腾讯 qfq 日K（2024-01-01 起，已有历史按最后日期前 {INCREMENTAL_LOOKBACK_DAYS} 自然日增量合并）",
        "coarseCount": len(screener_stocks),
        "deepLimit": limit,
        "deepCodes": deep_codes,
        "screenerVersion": SCREENER_VERSION,
    }
    universe = f"全市场 A 股多因子粗筛（有效样本 {len(screener_stocks)} 只）前 {limit} 名 + 实际持仓补充（{'、'.join(HOLDINGS)}）"
    if extra_used:
        universe += f" + 临时自选（{'、'.join(extra_used)}）"

    market_payload = {
        "source": "AKShare",
        "provider": "腾讯行情 / stock_zh_a_spot_tx（沪深京全市场快照）+ stock_zh_a_hist_tx（qfq 日K）",
        "researchProvider": "东方财富 / stock_value_em、stock_financial_analysis_indicator_em、stock_news_em、stock_individual_notice_report",
        "universe": universe,
        "generatedAt": generated_at,
        "dataAsOf": data_as_of,
        "adjust": "qfq",
        "selection": selection,
        "stocks": stocks,
        "failures": failures,
        "staleCodes": stale_codes,
        "researchFailures": research_failures,
    }
    screener_payload = {
        "source": "AKShare",
        "provider": "腾讯行情 / stock_zh_a_spot_tx（沪深京全市场快照）",
        "generatedAt": generated_at,
        "dataAsOf": data_as_of,
        "marketCount": len(screener_stocks),
        "deepLimit": limit,
        "deepCodes": deep_codes,
        "method": {
            "version": SCREENER_VERSION,
            "weights": dict(WEIGHTS),
            "filters": list(FILTER_NOTES),
        },
        "stocks": screener_stocks,
    }

    archive_daily_snapshots(data_as_of, generated_at, spot_records, screener_payload)

    # 5) NO_CHANGE：同时比较 market.json 与 screener.json（忽略 generatedAt），无变化的数据文件不改写
    market_changed = not (isinstance(previous_market, dict) and _comparable(previous_market) == _comparable(market_payload))
    screener_changed = not (isinstance(previous_screener, dict) and _comparable(previous_screener) == _comparable(screener_payload))
    elapsed = time.time() - started
    if not market_changed and not screener_changed:
        print(f"NO_CHANGE: market.json 的股票/研究/筛选元数据与 screener.json 均无变化，未改写数据文件（耗时 {elapsed:.1f}s）", flush=True)
    else:
        if market_changed:
            size = write_json(OUTPUT_MARKET, market_payload)
            print(
                f"已写入 {OUTPUT_MARKET}（{size / 1024 / 1024:.2f} MB）：{len(stocks)} 只深度池行情，失败 {len(failures)} 只（其中旧历史兜底 {len(stale_codes)} 只），研究 {len(targets)} 只，研究问题 {len(research_failures)} 项",
                flush=True,
            )
        else:
            print("market.json 内容无变化，未改写", flush=True)
        if screener_changed:
            size = write_json(OUTPUT_SCREENER, screener_payload)
            print(f"已写入 {OUTPUT_SCREENER}（{size / 1024 / 1024:.2f} MB）：全市场有效样本 {len(screener_stocks)} 只，深度池 {len(deep_codes)} 只（粗筛前 {limit} + 持仓/自选补充）", flush=True)
        else:
            print("screener.json 内容无变化，未改写", flush=True)

    # 6) manifest.json：按磁盘原始字节记录 market.json / screener.json 的 sha256、大小与组合版本
    sync_manifest(generated_at, data_as_of, market_changed or screener_changed)
    print(f"完成，总耗时 {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    if "--manifest-only" in sys.argv[1:]:
        manifest_only()
    else:
        main()
