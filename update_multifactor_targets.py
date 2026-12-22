import argparse
import bisect
import gzip
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "multifactor-targets.json"
VERSION = "multifactor-cloud-targets-v6-scores"
NAMES_PATH = ROOT / "universe-names.json"
LISTING_PATH = ROOT / "listing-dates.json"
INDUSTRY_PATH = ROOT / "industry-map.json"
CALENDAR_PATH = ROOT / "benchmark-calendar.json"
TX_URL = "https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get"
HEADERS = {"User-Agent": "Mozilla/5.0 multifactor-shadow/1.0"}
TLS = threading.local()

if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def atomic_write(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, path)


def symbol(code: str) -> str:
    return ("sh" if code.startswith(("6", "9")) else "bj" if code.startswith(("4", "8", "92")) else "sz") + code


def session():
    if not hasattr(TLS, "session"):
        TLS.session = requests.Session()
        TLS.session.headers.update(HEADERS)
    return TLS.session


def fetch_bars(code: str, start: str, end: str) -> list:
    ticker = symbol(code)
    params = {"param": f"{ticker},day,{start},{end},100,qfq"}
    last_error = None
    for attempt in range(3):
        try:
            response = session().get(TX_URL, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
            node = payload.get("data", {}).get(ticker, {})
            rows = node.get("qfqday") or node.get("day") or []
            parsed = []
            for row in rows:
                try:
                    amount = float(row[8]) * 10000.0 if len(row) > 8 and row[8] not in (None, "", {}) else None
                    turnover = float(row[7]) if len(row) > 7 and row[7] not in (None, "", {}) else None
                    close = float(row[2])
                    parsed.append({"date": str(row[0])[:10], "close": close, "amount": amount, "turnover": turnover})
                except (TypeError, ValueError, IndexError):
                    continue
            return parsed
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(str(last_error)[:160])


def current_universe() -> dict[str, str]:
    frame = ak.stock_zh_a_spot_sina()
    result = {}
    for row in frame.to_dict(orient="records"):
        ticker = str(row.get("代码") or "").lower()
        code = ticker[-6:]
        if len(ticker) == 8 and ticker[:2] in ("sh", "sz", "bj") and code.isdigit():
            result[code] = str(row.get("名称") or code)
    if len(result) < 4000:
        raise RuntimeError(f"全市场名单仅 {len(result)} 只")
    return result


def benchmark_calendar() -> tuple[list[str], dict[str, float]]:
    if os.getenv("MF_META_CACHE") == "1" and CALENDAR_PATH.exists():
        cached = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
        return cached["dates"], cached["closes"]
    try:
        frame = ak.index_zh_daily_tx(symbol="sh000300", start_date="19900101", end_date="20991231")
        rows = frame.sort_values("date").to_dict(orient="records")
        dates = [str(row["date"])[:10] for row in rows]
        closes = {str(row["date"])[:10]: float(row["close"]) for row in rows}
        atomic_write(CALENDAR_PATH, {"dates": dates, "closes": closes})
        return dates, closes
    except Exception as error:
        if CALENDAR_PATH.exists():
            print(f"[multifactor] 指数日历在线更新失败，使用缓存：{error}", flush=True)
            cached = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
            return cached["dates"], cached["closes"]
        raise


def listing_dates() -> dict[str, str]:
    if os.getenv("MF_META_CACHE") == "1" and LISTING_PATH.exists():
        return json.loads(LISTING_PATH.read_text(encoding="utf-8"))
    try:
        frames = [ak.stock_info_sh_name_code("主板A股"), ak.stock_info_sh_name_code("科创板"), ak.stock_info_sz_name_code("A股列表")]
        result = {}
        for frame in frames:
            code_col = "证券代码" if "证券代码" in frame.columns else "A股代码"
            date_col = "上市日期" if "上市日期" in frame.columns else "A股上市日期"
            for row in frame.to_dict(orient="records"):
                code = str(row.get(code_col) or "").zfill(6)
                value = str(row.get(date_col) or "")[:10]
                if len(code) == 6 and code.isdigit() and len(value) == 10:
                    result[code] = value
        if len(result) < 4000:
            raise RuntimeError(f"上市日期仅 {len(result)} 条")
        atomic_write(LISTING_PATH, result)
        return result
    except Exception as error:
        if LISTING_PATH.exists():
            print(f"[multifactor] 上市日期在线更新失败，使用缓存：{error}", flush=True)
            return json.loads(LISTING_PATH.read_text(encoding="utf-8"))
        raise


def industry_map() -> dict[str, str]:
    if os.getenv("MF_META_CACHE") == "1" and INDUSTRY_PATH.exists():
        return json.loads(INDUSTRY_PATH.read_text(encoding="utf-8"))
    try:
        frame = ak.stock_industry_clf_hist_sw()
        frame = frame.copy()
        frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
        frame["start_date"] = frame["start_date"].astype(str).str[:10]
        frame = frame.sort_values(["symbol", "start_date"])
        result = {code: str(group.iloc[-1]["industry_code"])[:2] for code, group in frame.groupby("symbol")}
        atomic_write(INDUSTRY_PATH, result)
        return result
    except Exception as error:
        if INDUSTRY_PATH.exists():
            print(f"[multifactor] 行业在线更新失败，使用缓存：{error}", flush=True)
            return json.loads(INDUSTRY_PATH.read_text(encoding="utf-8"))
        raise


def winsor_z(values: np.ndarray) -> np.ndarray:
    out = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    if valid.sum() < 30:
        return out
    sample = values[valid]
    lo, hi = np.quantile(sample, [0.01, 0.99])
    clipped = np.clip(sample, lo, hi)
    sd = clipped.std(ddof=0)
    if sd > 1e-12:
        out[valid] = (clipped - clipped.mean()) / sd
    return out


def neutralize(values: np.ndarray, industries: np.ndarray, market_cap: np.ndarray, by_size: bool) -> np.ndarray:
    out = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    if valid.sum() < 30:
        return out
    y = values[valid]
    lo, hi = np.quantile(y, [0.01, 0.99])
    y = np.clip(y, lo, hi)
    labels = industries[valid]
    columns = [np.ones(len(y))]
    for category in sorted(set(labels))[1:]:
        columns.append((labels == category).astype(float))
    if by_size:
        mc = market_cap[valid]
        ok = np.isfinite(mc) & (mc > 0)
        log_mc = np.full(len(y), np.nan)
        log_mc[ok] = np.log(mc[ok])
        if ok.any():
            log_mc[~ok] = np.median(log_mc[ok])
            columns.append(log_mc - log_mc.mean())
    x = np.column_stack(columns)
    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ beta
    sd = residual.std(ddof=0)
    if sd > 1e-12:
        out[valid] = (residual - residual.mean()) / sd
    return out


def cap_single(weights: dict[int, float], cap: float) -> dict[int, float]:
    result = dict(weights)
    for _ in range(len(result) + 2):
        over = [index for index, weight in result.items() if weight > cap + 1e-12]
        if not over:
            break
        excess = sum(result[index] - cap for index in over)
        for index in over:
            result[index] = cap
        free = [index for index, weight in result.items() if weight < cap - 1e-12]
        base = sum(result[index] for index in free)
        if not free or base <= 1e-15:
            break
        for index in free:
            result[index] += excess * result[index] / base
    return result


def cap_industry(weights: dict[int, float], labels: dict[int, str], cap: float) -> dict[int, float]:
    result = dict(weights)
    for _ in range(len(result) + 2):
        totals = {}
        for index, weight in result.items():
            key = labels.get(index, "UNKNOWN")
            totals[key] = totals.get(key, 0.0) + weight
        over = {key for key, total in totals.items() if total > cap + 1e-12}
        if not over:
            break
        excess = 0.0
        for index in list(result):
            key = labels.get(index, "UNKNOWN")
            if key in over:
                factor = cap / totals[key]
                excess += result[index] * (1.0 - factor)
                result[index] *= factor
        under = [index for index in result if labels.get(index, "UNKNOWN") not in over]
        base = sum(result[index] for index in under)
        if not under or base <= 1e-15:
            break
        for index in under:
            result[index] += excess * result[index] / base
    return result


def capped_weights(codes: list[str], industries: dict[str, str], max_weight: float) -> dict[str, float]:
    weights = {index: 1.0 / len(codes) for index in range(len(codes))}
    labels = {index: industries.get(code, "UNKNOWN") for index, code in enumerate(codes)}
    for _ in range(6):
        before = dict(weights)
        weights = cap_single(weights, max_weight)
        weights = cap_industry(weights, labels, 0.25)
        if all(abs(before[index] - weights[index]) <= 1e-12 for index in weights):
            break
    totals = {}
    for index, weight in weights.items():
        key = labels.get(index, "UNKNOWN")
        totals[key] = totals.get(key, 0.0) + weight
    for index in list(weights):
        key = labels.get(index, "UNKNOWN")
        if totals[key] > 0.25 + 1e-12:
            weights[index] *= 0.25 / totals[key]
        weights[index] = min(weights[index], max_weight)
    return {code: round(weights[index], 8) for index, code in enumerate(codes)}


def select_with_buffer(eligible: list[tuple[float, str]], top_n: int, held_codes: set[str]) -> list[str]:
    selected = [code for _, code in eligible[:top_n]]
    threshold = math.floor(top_n * 1.25)
    ranks = {code: rank for rank, (_, code) in enumerate(eligible)}
    for code in sorted(held_codes):
        rank = ranks.get(code)
        if rank is not None and rank < threshold and code not in selected:
            selected.append(code)
    return selected


def ma20_above_ma60(bars: list[dict]) -> bool:
    if len(bars) < 60:
        return False
    closes = np.array([bar["close"] for bar in bars[-60:]], dtype=float)
    return bool(np.isfinite(closes).all() and closes[-20:].mean() > closes.mean())


def market_breadth20(names: dict[str, str], bars_by_code: dict[str, list], signal_date: str) -> dict:
    valid = 0
    above = 0
    for code in sorted(names):
        if code.startswith(("4", "8", "92", "688", "689")):
            continue
        bars = [bar for bar in bars_by_code.get(code, []) if bar["date"] <= signal_date and bar.get("close", 0) > 0]
        if len(bars) < 20 or bars[-1]["date"] != signal_date:
            continue
        closes = np.array([bar["close"] for bar in bars[-20:]], dtype=float)
        if not np.isfinite(closes).all():
            continue
        valid += 1
        above += int(closes[-1] > closes.mean())
    breadth = above / valid if valid else 0.0
    return {
        "window": 20, "threshold": 0.50, "validCount": valid, "aboveCount": above,
        "breadth20": round(breadth, 8), "riskOn": bool(valid > 0 and breadth >= 0.50),
    }


def build_targets(names: dict[str, str], calendar: list[str], signal_date: str, listing: dict[str, str], industries: dict[str, str], bars_by_code: dict[str, list], previous_holdings: dict[str, set[str]], market: dict) -> dict:
    if not market["riskOn"]:
        return {
            name: {
                "asOf": signal_date, "codes": [], "weights": {}, "scores": {}, "ranks": {}, "riskOn": False, "marketState": market,
                "note": "市场宽度低于50%，本期目标为空仓；组合在下一调仓执行日转为现金",
            }
            for name in ("UPGRADE_NOBJ_1M_N50", "UPGRADE_NOBJ_100K_N40")
        }
    codes = sorted(names)
    amount20 = np.full(len(codes), np.nan)
    market_cap = np.full(len(codes), np.nan)
    industry_values = np.array([industries.get(code, "UNKNOWN") for code in codes], dtype=object)
    for index, code in enumerate(codes):
        bars = [bar for bar in bars_by_code.get(code, []) if bar["date"] <= signal_date and bar["amount"] and bar["amount"] > 0]
        if len(bars) < 60 or bars[-1]["date"] != signal_date or not ma20_above_ma60(bars):
            continue
        latest = bars[-1]
        amount20[index] = math.log(np.mean([bar["amount"] for bar in bars[-20:]]))
        if latest["turnover"] and latest["turnover"] > 0:
            market_cap[index] = latest["amount"] / (latest["turnover"] / 100.0)
    amt_factor = neutralize(winsor_z(amount20), industry_values, market_cap, True)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_size = -np.log(np.where(market_cap > 0, market_cap, np.nan))
    size_factor = neutralize(raw_size, industry_values, market_cap, False)
    score = 0.5 * size_factor - 0.5 * amt_factor
    eligible = []
    signal_position = bisect.bisect_right(calendar, signal_date)
    for index, code in enumerate(codes):
        if not np.isfinite(score[index]) or code.startswith(("4", "8", "92", "688", "689")):
            continue
        listed = listing.get(code)
        if not listed:
            continue
        age = signal_position - bisect.bisect_left(calendar, listed)
        if age >= 250:
            eligible.append((float(score[index]), code))
    eligible.sort(key=lambda item: (-item[0], item[1]))
    if not eligible:
        raise RuntimeError(f"没有符合规则的目标股票：amount={int(np.isfinite(amount20).sum())}, amt={int(np.isfinite(amt_factor).sum())}, size={int(np.isfinite(size_factor).sum())}, score={int(np.isfinite(score).sum())}, listing={len(listing)}")
    score_by_code = {code: value for value, code in eligible}
    rank_by_code = {code: rank for rank, (_, code) in enumerate(eligible, 1)}
    targets = {}
    for name, top_n, max_weight in (("UPGRADE_NOBJ_1M_N50", 50, 0.04), ("UPGRADE_NOBJ_100K_N40", 40, 0.06)):
        selected = sorted(select_with_buffer(eligible, top_n, previous_holdings.get(name, set())))
        targets[name] = {
            "asOf": signal_date, "codes": selected, "weights": capped_weights(selected, industries, max_weight),
            "scores": {code: round(score_by_code[code], 8) for code in selected},
            "ranks": {code: rank_by_code[code] for code in selected},
            "riskOn": True, "marketState": market,
            "note": "每日收盘信号，市场宽度至少50%，MA20>MA60 且满足多因子排名；组合每5个交易日调仓",
        }
    return targets


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    today = str(date.today())
    calendar, _ = benchmark_calendar()
    available_days = [day for day in calendar if day <= today]
    if not available_days:
        raise RuntimeError("指数日历缺少可用交易日")
    signal_date = max(available_days)
    previous = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {}
    previous_date = previous.get("latestSignalTargets", {}).get("UPGRADE_NOBJ_100K_N40", {}).get("asOf", "")
    if not args.force and not args.sample and previous.get("version") == VERSION and previous_date >= signal_date:
        print(f"[multifactor] 最新交易日信号 {previous_date} 已生成，保留当前目标", flush=True)
        return 0
    names = current_universe()
    all_names = dict(names)
    if args.sample:
        names = dict(sorted(names.items())[:args.sample])
    atomic_write(NAMES_PATH, all_names)
    listing = listing_dates()
    industries = industry_map()
    start = str((datetime.fromisoformat(signal_date).date() - timedelta(days=160)).isoformat())
    bars_by_code = {}
    failures = []
    codes = sorted(names)
    workers = int(os.getenv("MF_WORKERS", "6"))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch_bars, code, start, signal_date): code for code in codes}
        for index, future in enumerate(as_completed(futures), 1):
            code = futures[future]
            try:
                bars_by_code[code] = future.result()
            except Exception as error:
                failures.append({"code": code, "message": str(error)[:160]})
            if index % 250 == 0 or index == len(codes):
                print(f"[multifactor] 日K {index}/{len(codes)}，失败 {len(failures)}", flush=True)
    coverage = len(bars_by_code) / len(codes)
    date_counts = {}
    for bars in bars_by_code.values():
        for bar in bars:
            date_counts[bar["date"]] = date_counts.get(bar["date"], 0) + 1
    eligible_dates = [day for day, count in date_counts.items() if count / len(codes) >= 0.75]
    if not eligible_dates and args.sample and date_counts:
        eligible_dates = [max(date_counts, key=date_counts.get)]
    if not eligible_dates:
        raise RuntimeError("没有覆盖率达到 75% 的共同信号日，不替换目标")
    signal_date = max(eligible_dates)
    if not args.force and not args.sample and previous.get("version") == VERSION and previous_date >= signal_date:
        print(f"[multifactor] 共同信号日 {signal_date} 未超过现有 {previous_date}，不回滚目标", flush=True)
        return 0
    signal_coverage = date_counts[signal_date] / len(codes)
    if not args.sample and (coverage < 0.85 or signal_coverage < 0.75):
        raise RuntimeError(f"行情覆盖不足：成功 {coverage:.1%}，信号日 {signal_coverage:.1%}，不替换目标")
    previous_holdings = {
        name: set(previous.get("latestSignalTargets", {}).get(name, {}).get("codes", []))
        for name in ("UPGRADE_NOBJ_1M_N50", "UPGRADE_NOBJ_100K_N40")
    }
    shadow_path = ROOT / "shadow-100k.json"
    if shadow_path.exists() and not args.sample:
        shadow = json.loads(shadow_path.read_text(encoding="utf-8"))
        previous_holdings["UPGRADE_NOBJ_100K_N40"] = set(shadow.get("holdings", {}))
    market = market_breadth20(names, bars_by_code, signal_date)
    targets = build_targets(names, calendar, signal_date, listing, industries, bars_by_code, previous_holdings, market)
    payload = {
        "version": VERSION, "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dataAsOf": signal_date, "strategy": "SIZE_CLEAN 50% + 反向AMT20 50%；MA20>MA60；剔除北交所/科创板；市场宽度≥50%否则空仓；每日计算/5交易日调仓；排名缓冲25%；行业上限25%",
        "coverage": {"universe": len(codes), "fetched": len(bars_by_code), "successRatio": coverage, "signalRatio": signal_coverage, "failures": failures[:100]},
        "marketState": market, "names": names, "latestSignalTargets": targets,
    }
    atomic_write(Path(args.output), payload)
    print(f"[multifactor] 信号 {signal_date} 已生成，Top40={len(targets['UPGRADE_NOBJ_100K_N40']['codes'])}，宽度={market['breadth20']:.1%}，风险开启={market['riskOn']}，覆盖 {coverage:.1%}/{signal_coverage:.1%}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
