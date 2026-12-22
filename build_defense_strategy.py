import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "etf510300.csv"
OUTPUT = ROOT / "defense-strategy.json"
VERSION = "defense-510300-ma200-v1"
REFRESH_WARNING = ""
WINDOWS = {
    "train": ("2019-01-02", "2022-12-30"),
    "validation": ("2023-01-03", "2024-12-31"),
    "test": ("2025-01-02", "2026-12-18"),
}


def load_candles(refresh: bool = False) -> pd.DataFrame:
    global REFRESH_WARNING
    if refresh or not INPUT.exists():
        try:
            frame = ak.fund_etf_hist_em(
                symbol="510300", period="daily", start_date="20180101", end_date="20991231", adjust="qfq"
            )
            frame = frame.rename(columns={"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "成交量": "volume"})
            frame = frame[["date", "open", "high", "low", "close", "volume"]]
            frame["date"] = frame["date"].astype(str)
            frame.sort_values("date").reset_index(drop=True).to_csv(INPUT, index=False)
        except Exception as error:
            if not INPUT.exists():
                raise
            REFRESH_WARNING = f"510300 在线刷新失败，使用缓存：{str(error)[:180]}"
            print(f"[defense] {REFRESH_WARNING}", flush=True)
    frame = pd.read_csv(INPUT)
    frame["date"] = frame["date"].astype(str)
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame.empty or len(frame) < 200:
        raise RuntimeError("510300 历史数据不足 200 根")
    return frame


def affordable_shares(cash: float, price: float) -> int:
    lots = int(cash // (price * 100))
    while lots > 0:
        amount = price * lots * 100
        if amount + max(5.0, amount * 0.0003) <= cash:
            return lots * 100
        lots -= 1
    return 0


def run_backtest(frame: pd.DataFrame, rule: str, start: str, end: str, initial_cash: float = 100_000, slippage_bps: float = 10) -> dict:
    data = frame.copy()
    data["ma200"] = data.close.rolling(200).mean()
    signal = data.close > data.ma200 if rule == "ma200" else pd.Series(rule == "hold", index=data.index)
    dates = data.date.astype(str).to_numpy()
    opens = data.open.to_numpy(dtype=float)
    closes = data.close.to_numpy(dtype=float)
    starts = np.flatnonzero(dates >= start)
    ends = np.flatnonzero(dates <= end)
    if not len(starts) or not len(ends):
        raise ValueError(f"空回测区间 {start}..{end}")
    start_i, end_i = int(starts[0]), int(ends[-1])
    cash = float(initial_cash)
    shares = 0
    nav = []
    daily_dates = []
    trades = 0
    fees = 0.0
    invested_days = 0
    slip = slippage_bps / 10_000

    for i in range(start_i, end_i + 1):
        target_invested = bool(signal.iloc[i - 1])
        if target_invested and shares == 0:
            price = opens[i] * (1 + slip)
            quantity = affordable_shares(cash, price)
            if quantity > 0:
                amount = price * quantity
                fee = max(5.0, amount * 0.0003)
                cash -= amount + fee
                shares = quantity
                trades += 1
                fees += fee
        elif not target_invested and shares > 0:
            price = opens[i] * (1 - slip)
            amount = price * shares
            fee = max(5.0, amount * 0.0003)
            cash += amount - fee
            shares = 0
            trades += 1
            fees += fee
        invested_days += int(shares > 0)
        nav.append((cash + shares * closes[i]) / initial_cash)
        daily_dates.append(str(dates[i]))

    values = np.asarray(nav, dtype=float)
    previous = np.r_[1.0, values[:-1]]
    returns = values / previous - 1.0
    running_max = np.maximum.accumulate(np.r_[1.0, values])[1:]
    drawdown = values / running_max - 1.0
    volatility = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    return {
        "rule": rule,
        "start": start,
        "end": end,
        "initialCash": initial_cash,
        "slippageBps": slippage_bps,
        "totalReturn": round(float(values[-1] - 1.0), 6),
        "annualizedReturn": round(float(values[-1] ** (252 / len(values)) - 1.0), 6),
        "maxDrawdown": round(float(-drawdown.min()), 6),
        "sharpe": round(float(returns.mean() / volatility * np.sqrt(252)), 4) if volatility > 0 else None,
        "trades": trades,
        "fees": round(fees, 2),
        "investedDayRatio": round(invested_days / len(values), 4),
        "finalCash": round(cash, 2),
        "finalShares": shares,
        "_nav": values,
        "_dates": daily_dates,
    }


def public_metrics(result: dict) -> dict:
    return {key: value for key, value in result.items() if not key.startswith("_")}


def build_payload(frame: pd.DataFrame) -> dict:
    results = {}
    for window, (start, end) in WINDOWS.items():
        results[window] = public_metrics(run_backtest(frame, "ma200", start, end))
        results[f"{window}BuyHold"] = public_metrics(run_backtest(frame, "hold", start, end))
    results["test10k"] = public_metrics(run_backtest(frame, "ma200", *WINDOWS["test"], initial_cash=10_000))
    results["test20bp"] = public_metrics(run_backtest(frame, "ma200", *WINDOWS["test"], slippage_bps=20))

    gates = {
        "trainPositive": results["train"]["totalReturn"] > 0,
        "validationNonNegative": results["validation"]["totalReturn"] >= 0,
        "testPositive": results["test"]["totalReturn"] > 0,
        "testBeatsBuyHold": results["test"]["totalReturn"] > results["testBuyHold"]["totalReturn"],
        "testDrawdownWithin20Pct": results["test"]["maxDrawdown"] <= 0.20,
        "smallAccountPositive": results["test10k"]["totalReturn"] > 0,
        "stress20bpPositive": results["test20bp"]["totalReturn"] > 0,
    }
    with_ma = frame.copy()
    with_ma["ma200"] = with_ma.close.rolling(200).mean()
    latest = with_ma.iloc[-1]
    invested = bool(latest.close > latest.ma200)
    generated_at = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    candles = frame.to_dict(orient="records")
    return {
        "version": VERSION,
        "name": "510300 MA200 防守策略",
        "status": "basic-validated" if all(gates.values()) else "validation-failed",
        "generatedAt": generated_at,
        "dataAsOf": str(latest.date),
        "symbol": "510300",
        "nameCn": "沪深300ETF",
        "adjust": "qfq",
        "source": "东方财富 fund_etf_hist_em",
        "refreshWarning": REFRESH_WARNING,
        "rules": {
            "maWindow": 200,
            "signal": "T 日收盘价 > MA200 时，T+1 开盘持有；否则 T+1 开盘空仓",
            "lotSize": 100,
            "commissionRate": 0.0003,
            "minCommission": 5.0,
            "stampTaxRate": 0.0,
            "slippageBps": 10,
            "t1": True,
        },
        "signal": {
            "date": str(latest.date),
            "close": round(float(latest.close), 4),
            "ma200": round(float(latest.ma200), 4),
            "invested": invested,
            "action": "次日开盘按可用资金买入或继续持有 510300" if invested else "次日开盘空仓；若持有 510300 则卖出",
        },
        "metrics": results,
        "gates": gates,
        "limitations": [
            "历史检验不代表未来收益；该策略目标是控制回撤，不承诺持续跑赢指数。",
            "前复权行情、固定滑点和日线开盘成交仍是近似；未模拟盘口冲击与极端流动性。",
            "2023–2024 验证期仅基本持平，策略可能长期空仓或反复小亏。",
            *([REFRESH_WARNING] if REFRESH_WARNING else []),
        ],
        "candles": candles,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="重新抓取 510300 行情")
    args = parser.parse_args()
    frame = load_candles(refresh=args.refresh)
    payload = build_payload(frame)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    test = payload["metrics"]["test"]
    print(
        f"{payload['version']} {payload['status']} asOf={payload['dataAsOf']} "
        f"signal={'INVESTED' if payload['signal']['invested'] else 'CASH'} "
        f"test={test['totalReturn']:.2%} mdd={test['maxDrawdown']:.2%} output={OUTPUT}",
        flush=True,
    )
    if payload["status"] != "basic-validated":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
