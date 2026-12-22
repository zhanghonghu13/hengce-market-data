import json
import math
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import akshare as ak

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shadow import metrics, new_account, process_day

STATE_PATH = ROOT / "shadow-100k.json"
PUBLIC_PATH = ROOT / "shadow-validation.json"
STRATEGY_PATH = ROOT / "multifactor-targets.json"
SCREENER_PATH = ROOT / "screener.json"
UNIVERSE_PATH = ROOT / "universe-names.json"
TARGET_NAME = "UPGRADE_NOBJ_100K_N40"
STRATEGY_VERSION = "daily-ma20-ma60-breadth20-n5-v2"
REBALANCE_EVERY = 5

if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def scheduled_rebalance(benchmark: dict[str, float], anchor: str, signal_date: str) -> bool:
    positions = {day: index for index, day in enumerate(sorted(benchmark))}
    if anchor not in positions or signal_date not in positions:
        return False
    distance = positions[signal_date] - positions[anchor]
    return distance >= 0 and distance % REBALANCE_EVERY == 0


def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def symbol(code: str) -> str:
    return ("sh" if code.startswith(("6", "9")) else "sz") + code


def load_names() -> dict[str, str]:
    names = {}
    if UNIVERSE_PATH.exists():
        names = json.loads(UNIVERSE_PATH.read_text(encoding="utf-8"))
    payload = json.loads(SCREENER_PATH.read_text(encoding="utf-8"))
    names.update({str(row["code"]): str(row["name"]) for row in payload.get("stocks", []) if row.get("code") and row.get("name")})
    return names


def load_target() -> dict:
    payload = json.loads(STRATEGY_PATH.read_text(encoding="utf-8"))
    target = payload["latestSignalTargets"][TARGET_NAME]
    if not target.get("weights") and target.get("riskOn", True):
        raise RuntimeError("多因子风险开启信号缺少目标权重，请先运行 npm run research:multifactor")
    if target["asOf"] > str(date.today()):
        raise RuntimeError("多因子信号日期无效，请先运行 npm run research:multifactor")
    return target


def fetch_stock(code: str, start: str, end: str) -> dict[str, dict]:
    frame = ak.stock_zh_a_hist_tx(symbol=symbol(code), start_date=start.replace("-", ""), end_date=end.replace("-", ""), adjust="")
    rows = [] if frame is None or frame.empty else frame.sort_values("date").to_dict(orient="records")
    result = {}
    previous_close = None
    for row in rows:
        try:
            day = str(row["date"])[:10]
            candle = {
                "date": day, "open": float(row["open"]), "high": float(row["high"]),
                "low": float(row["low"]), "close": float(row["close"]), "volume": float(row["volume"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
        values = [candle[key] for key in ("open", "high", "low", "close", "volume")]
        if not all(math.isfinite(value) for value in values) or min(candle["open"], candle["high"], candle["low"], candle["close"]) <= 0:
            continue
        candle["previousClose"] = previous_close
        candle["volumeShares"] = candle["volume"]
        result[day] = candle
        previous_close = candle["close"]
    if not result:
        raise RuntimeError("未返回有效未复权日K")
    return result


def fetch_benchmark(start: str, end: str) -> dict[str, float]:
    frame = ak.index_zh_daily_tx(symbol="sh000300", start_date=start.replace("-", ""), end_date=end.replace("-", ""))
    if frame is None or frame.empty:
        raise RuntimeError("沪深300基准行情为空")
    return {str(row["date"])[:10]: float(row["close"]) for row in frame.sort_values("date").to_dict(orient="records") if float(row["close"]) > 0}


def public_view(state: dict, names: dict[str, str], warnings: list[str]) -> dict:
    summary = metrics(state)
    equity = summary["equity"] or state["initialCash"]
    holdings = []
    for code, holding in sorted(state["holdings"].items()):
        market_value = round(holding["shares"] * holding["lastPrice"], 2)
        holdings.append({
            "code": code, "name": names.get(code, code), "shares": holding["shares"],
            "lastPrice": holding["lastPrice"], "marketValue": market_value,
            "costTotal": holding["costTotal"], "unrealizedPnl": round(market_value - holding["costTotal"], 2),
            "weight": market_value / equity if equity > 0 else 0.0,
        })
    target = state.get("latestTargets") or state.get("pendingRebalance") or state.get("currentTargets") or {"signalDate": state["currentSignalDate"], "weights": {}}
    target_st = sorted(code for code in target["weights"] if "ST" in names.get(code, "").upper())
    holding_st = sorted(code for code in state["holdings"] if "ST" in names.get(code, "").upper())
    view_warnings = list(warnings)
    if target_st:
        view_warnings.append(f"当前目标含 {len(target_st)} 只 ST：{', '.join(target_st)}；历史策略未使用逐日 ST 过滤，需重点跟踪退市风险")
    return {
        "version": state["version"], "status": state["status"], "generatedAt": now_iso(),
        "dataAsOf": state["lastProcessedDate"], "deploymentDate": state["deploymentDate"],
        "strategy": {
            "name": "多因子改进版 · 10万影子盘", "initialCash": state["initialCash"],
            "rule": "SIZE_CLEAN 50% + 反向AMT20 50%；MA20>MA60；剔除北交所/科创板；市场宽度≥50%否则空仓；Top40；每日计算/5交易日调仓；排名缓冲25%",
            "execution": "每日更新名单；每5个交易日检查市场宽度，低于50%时空仓，否则按T日收盘信号在T+1未复权开盘价调仓；100股整手，佣金万3最低5元，卖出印花税万5，双边滑点5bp，信号日成交量上限10%",
        },
        "validation": {key: summary[key] for key in ("liveDays", "backfillDays", "targetDays", "progress")},
        "metrics": summary, "holdings": holdings,
        "targets": [
            {
                "code": code, "name": names.get(code, code), "weight": weight,
                "score": target.get("scores", {}).get(code), "rank": target.get("ranks", {}).get(code),
            }
            for code, weight in target["weights"].items()
        ],
        "targetSignalDate": target["signalDate"],
        "riskOn": target.get("riskOn", True),
        "marketState": target.get("marketState"),
        "pendingRebalance": state.get("pendingRebalance") is not None,
        "trades": list(reversed(state["trades"][-50:])),
        "orders": list(reversed(state["orders"][-80:])),
        "daily": state["daily"], "warnings": view_warnings,
        "riskFlags": {"targetStCount": len(target_st), "targetStCodes": target_st, "holdingStCount": len(holding_st), "holdingStCodes": holding_st},
        "limitations": [
            "影子盘不连接券商、不自动下单，不影响真实持仓。",
            "初始化复盘不计入正式前瞻天数；120个新交易日完成后才形成第一段前瞻证据。",
            "公司行动、非一字涨跌停排队和真实盘口冲击仍需人工复核；停牌持仓按最近有效价估值。",
        ],
    }


def main() -> int:
    today = str(date.today())
    names = load_names()
    target = load_target()
    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else None
    benchmark_start = target["asOf"]
    if state:
        benchmark_start = min(benchmark_start, state["lastProcessedDate"], state.get("rebalanceAnchorDate", target["asOf"]))
    benchmark = fetch_benchmark(benchmark_start, today)
    if target["asOf"] not in benchmark:
        raise RuntimeError("基准缺少信号日收盘，拒绝初始化影子盘")
    if state is None:
        state = new_account(target, today, benchmark[target["asOf"]])
    elif state.get("strategyVersion") == STRATEGY_VERSION and state["rebalanceAnchorDate"] not in benchmark:
        raise RuntimeError("基准缺少调仓锚点，拒绝更新影子盘")

    latest_target = {
        "signalDate": target["asOf"], "weights": target["weights"],
        "scores": target.get("scores", {}), "ranks": target.get("ranks", {}),
        "riskOn": target.get("riskOn", True), "marketState": target.get("marketState"),
    }
    state["latestTargets"] = latest_target
    if state.get("strategyVersion") != STRATEGY_VERSION:
        state["strategyVersion"] = STRATEGY_VERSION
        state["rebalanceEvery"] = REBALANCE_EVERY
        state["rebalanceAnchorDate"] = target["asOf"]
        state["currentSignalDate"] = target["asOf"]
        state["pendingRebalance"] = latest_target
    elif target["asOf"] > state["currentSignalDate"]:
        state["currentSignalDate"] = target["asOf"]
        if scheduled_rebalance(benchmark, state["rebalanceAnchorDate"], target["asOf"]):
            state["pendingRebalance"] = latest_target
    elif (state.get("pendingRebalance") or {}).get("signalDate") == target["asOf"]:
        state["pendingRebalance"] = latest_target

    codes = set(state["marketCache"]) | set(state["holdings"]) | set(target["codes"])
    if state.get("pendingRebalance"):
        codes |= set(state["pendingRebalance"]["weights"])
    if state.get("currentTargets"):
        codes |= set(state["currentTargets"]["weights"])
    start = min(target["asOf"], state["lastProcessedDate"])
    market_by_code = {}
    warnings = []
    for index, code in enumerate(sorted(codes), 1):
        try:
            market_by_code[code] = fetch_stock(code, start, today)
        except Exception as error:
            warnings.append(f"{code} 行情获取失败：{error}")
        if index % 10 == 0 or index == len(codes):
            print(f"[shadow] 行情 {index}/{len(codes)}，失败 {len(warnings)}", flush=True)
        time.sleep(0.08)
    if codes and not market_by_code:
        raise RuntimeError("全部影子盘行情获取失败，未修改账户")

    processed = []
    for day in sorted(day for day in benchmark if state["lastProcessedDate"] < day <= today):
        market = {code: candles[day] for code, candles in market_by_code.items() if day in candles}
        pending = state.get("pendingRebalance")
        if pending and pending["signalDate"] < day:
            for code, candle in market.items():
                signal_candle = market_by_code[code].get(pending["signalDate"])
                candle["signalVolumeShares"] = signal_candle["volumeShares"] if signal_candle else 0
        state = process_day(state, day, market, benchmark[day], names)
        processed.append(day)
    warnings.extend(f"数据缺口：{code} 缺少部分交易日，订单可能跳过" for code, candles in market_by_code.items() if len(candles) < len(benchmark))
    atomic_write(STATE_PATH, state)
    view = public_view(state, names, warnings)
    atomic_write(PUBLIC_PATH, view)
    print(f"[shadow] 完成：新增 {len(processed)} 日 {processed}；正式前瞻 {view['validation']['liveDays']}/120；复盘 {view['validation']['backfillDays']} 日", flush=True)
    print(f"[shadow] 权益 {view['metrics']['equity']:.2f}，收益 {view['metrics']['totalReturn']:.4%}，成交 {view['metrics']['tradeCount']} 笔", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
