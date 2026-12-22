"""Persistent paper-account engine for the capital-aware multifactor strategy."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

LOT = 100
COMMISSION_RATE = 0.0003
MIN_COMMISSION = 5.0
STAMP_TAX_RATE = 0.0005
SLIPPAGE = 0.0005
MAX_VOLUME_PARTICIPATION = 0.10


def money(value: float) -> float:
    return round(float(value) + 1e-10, 2)


def new_account(target: dict[str, Any], deployment_date: str, benchmark_base_close: float, initial_cash: float = 100_000.0) -> dict[str, Any]:
    signal_date = target["asOf"]
    return {
        "version": "shadow-nobj-100k-v1",
        "status": "active",
        "initialCash": initial_cash,
        "cash": initial_cash,
        "deploymentDate": deployment_date,
        "currentSignalDate": signal_date,
        "lastProcessedDate": signal_date,
        "benchmarkBaseClose": benchmark_base_close,
        "holdings": {},
        "pendingRebalance": {"signalDate": signal_date, "weights": target["weights"]},
        "currentTargets": None,
        "marketCache": {},
        "trades": [],
        "orders": [],
        "daily": [{
            "date": signal_date, "equity": initial_cash, "cash": initial_cash, "holdingsValue": 0.0,
            "nav": 1.0, "benchmarkNav": 1.0, "nHoldings": 0, "fees": 0.0, "backfill": True, "base": True,
        }],
    }


def limit_ratio(code: str, name: str) -> float:
    if "ST" in name.upper():
        return 0.05
    return 0.20 if code.startswith(("300", "301", "302", "688", "689")) else 0.10


def at_one_way_limit(candle: dict[str, Any], code: str, name: str, side: str) -> bool:
    previous = candle.get("previousClose")
    if not previous or candle["high"] != candle["low"]:
        return False
    change = candle["open"] / previous - 1.0
    ratio = limit_ratio(code, name)
    return change >= ratio - 0.005 if side == "BUY" else change <= -ratio + 0.005


def tradable(candle: dict[str, Any] | None) -> bool:
    return bool(
        candle and candle.get("open", 0) > 0 and candle.get("close", 0) > 0
        and candle.get("volumeShares", 0) > 0
    )


def affordable(cash: float, price: float) -> int:
    lots = int(cash // (price * LOT))
    while lots > 0:
        amount = price * lots * LOT
        if amount + max(MIN_COMMISSION, amount * COMMISSION_RATE) <= cash + 1e-9:
            return lots * LOT
        lots -= 1
    return 0


def volume_cap(candle: dict[str, Any]) -> int:
    return max(0, int(candle.get("signalVolumeShares", 0) * MAX_VOLUME_PARTICIPATION // LOT) * LOT)


def process_day(state: dict[str, Any], day: str, market: dict[str, dict[str, Any]], benchmark_close: float, names: dict[str, str]) -> dict[str, Any]:
    if day <= state["lastProcessedDate"]:
        raise ValueError(f"重复或倒序处理影子盘日期: {day}")
    state = deepcopy(state)
    cash = float(state["cash"])
    holdings = state["holdings"]
    day_fees = 0.0
    pending = state.get("pendingRebalance")
    if pending and pending["signalDate"] < day:
        signal_date = pending["signalDate"]
        weights = {code: float(weight) for code, weight in pending["weights"].items() if float(weight) > 0}
        marks = {
            code: market[code]["open"] if tradable(market.get(code)) else holding["lastPrice"]
            for code, holding in holdings.items()
        }
        equity_open = cash + sum(holding["shares"] * marks[code] for code, holding in holdings.items())
        target_shares = {}
        for code, weight in weights.items():
            candle = market.get(code)
            if not tradable(candle):
                target_shares[code] = 0
                continue
            price = candle["open"] * (1.0 + SLIPPAGE)
            target_shares[code] = int(weight * equity_open / price // LOT) * LOT
            if target_shares[code] <= 0:
                state["orders"].append({"date": day, "signalDate": signal_date, "code": code, "side": "BUY", "status": "SKIPPED", "reason": "目标金额不足买入100股"})

        for code in sorted(list(holdings)):
            holding = holdings[code]
            target = target_shares.get(code, 0)
            desired = holding["shares"] - target
            if desired <= 0:
                continue
            candle = market.get(code)
            name = names.get(code, code)
            reason = None
            if not tradable(candle):
                reason = "停牌或缺少开盘行情"
            elif at_one_way_limit(candle, code, name, "SELL"):
                reason = "一字跌停无法卖出"
            quantity = 0 if reason else min(desired, volume_cap(candle))
            if quantity <= 0:
                state["orders"].append({"date": day, "signalDate": signal_date, "code": code, "side": "SELL", "status": "SKIPPED", "reason": reason or "成交量约束"})
                continue
            price = money(candle["open"] * (1.0 - SLIPPAGE))
            amount = money(price * quantity)
            commission = money(max(MIN_COMMISSION, amount * COMMISSION_RATE))
            stamp = money(amount * STAMP_TAX_RATE)
            fee = money(commission + stamp)
            proceeds = money(amount - fee)
            cost_per_share = holding["costTotal"] / holding["shares"]
            realized = money(proceeds - cost_per_share * quantity)
            cash = money(cash + proceeds)
            holding["shares"] -= quantity
            holding["costTotal"] = money(holding["costTotal"] - cost_per_share * quantity)
            day_fees = money(day_fees + fee)
            if holding["shares"] <= 0:
                del holdings[code]
            trade = {
                "date": day, "signalDate": signal_date, "code": code, "side": "SELL", "quantity": quantity,
                "price": price, "amount": amount, "fee": fee, "cashAfter": cash, "realizedPnl": realized,
                "backfill": day <= state["deploymentDate"],
            }
            state["trades"].append(trade)
            state["orders"].append({key: trade[key] for key in ("date", "signalDate", "code", "side")} | {"status": "FILLED", "quantity": quantity})

        plans = []
        for code in sorted(weights, key=lambda item: (-weights[item], item)):
            current = holdings.get(code, {}).get("shares", 0)
            desired = target_shares.get(code, 0) - current
            if desired <= 0:
                continue
            candle = market.get(code)
            name = names.get(code, code)
            reason = None
            if not tradable(candle):
                reason = "停牌或缺少开盘行情"
            elif at_one_way_limit(candle, code, name, "BUY"):
                reason = "一字涨停无法买入"
            if reason:
                state["orders"].append({"date": day, "signalDate": signal_date, "code": code, "side": "BUY", "status": "SKIPPED", "reason": reason})
                continue
            plans.append({"code": code, "quantity": desired, "price": candle["open"] * (1.0 + SLIPPAGE)})

        def plan_cost(items: list[dict[str, Any]]) -> float:
            return sum(item["price"] * item["quantity"] + max(MIN_COMMISSION, item["price"] * item["quantity"] * COMMISSION_RATE) for item in items)

        total_cost = plan_cost(plans)
        if total_cost > cash and total_cost > 0:
            factor = cash / total_cost
            for _ in range(14):
                scaled = [{**item, "quantity": int(item["quantity"] * factor // LOT) * LOT} for item in plans]
                scaled_cost = plan_cost(scaled)
                if scaled_cost <= cash + 1e-9:
                    break
                factor *= max(cash / scaled_cost, 0.25) * 0.999999 if scaled_cost > 0 else 0.0
            plans = [item for item in scaled if item["quantity"] > 0]

        for plan in plans:
            code = plan["code"]
            candle = market[code]
            price = money(plan["price"])
            quantity = min(plan["quantity"], affordable(cash, price), volume_cap(candle))
            if quantity <= 0:
                state["orders"].append({"date": day, "signalDate": signal_date, "code": code, "side": "BUY", "status": "SKIPPED", "reason": "现金或成交量不足一手"})
                continue
            amount = money(price * quantity)
            fee = money(max(MIN_COMMISSION, amount * COMMISSION_RATE))
            total = money(amount + fee)
            if total > cash:
                continue
            cash = money(cash - total)
            holding = holdings.setdefault(code, {"shares": 0, "costTotal": 0.0, "lastPrice": candle["open"]})
            holding["shares"] += quantity
            holding["costTotal"] = money(holding["costTotal"] + total)
            holding["lastPrice"] = candle["open"]
            day_fees = money(day_fees + fee)
            trade = {
                "date": day, "signalDate": signal_date, "code": code, "side": "BUY", "quantity": quantity,
                "price": price, "amount": amount, "fee": fee, "cashAfter": cash, "realizedPnl": None,
                "backfill": day <= state["deploymentDate"],
            }
            state["trades"].append(trade)
            state["orders"].append({key: trade[key] for key in ("date", "signalDate", "code", "side")} | {"status": "FILLED", "quantity": quantity})
        state["currentTargets"] = {"signalDate": signal_date, "weights": weights}
        state["executedSignalDate"] = signal_date
        state["pendingRebalance"] = None

    for code, candle in market.items():
        if candle.get("close", 0) > 0:
            state["marketCache"][code] = candle
            if code in holdings:
                holdings[code]["lastPrice"] = candle["close"]
    holdings_value = money(sum(holding["shares"] * holding["lastPrice"] for holding in holdings.values()))
    equity = money(cash + holdings_value)
    state["cash"] = money(cash)
    state["daily"].append({
        "date": day, "equity": equity, "cash": state["cash"], "holdingsValue": holdings_value,
        "nav": round(equity / state["initialCash"], 8),
        "benchmarkNav": round(benchmark_close / state["benchmarkBaseClose"], 8),
        "nHoldings": len(holdings), "fees": day_fees,
        "backfill": day <= state["deploymentDate"], "base": False,
    })
    state["lastProcessedDate"] = day
    return state


def metrics(state: dict[str, Any], target_days: int = 120) -> dict[str, Any]:
    daily = state["daily"]
    latest = daily[-1]
    nav = latest["nav"]
    running_max = 0.0
    max_drawdown = 0.0
    for row in daily:
        running_max = max(running_max, row["nav"])
        max_drawdown = max(max_drawdown, 1.0 - row["nav"] / running_max)
    live_days = sum(not row["backfill"] for row in daily)
    backfill_days = sum(row["backfill"] and not row.get("base", False) for row in daily)
    return {
        "totalReturn": nav - 1.0,
        "benchmarkReturn": latest["benchmarkNav"] - 1.0,
        "excessReturn": nav - latest["benchmarkNav"],
        "maxDrawdown": max_drawdown,
        "equity": latest["equity"],
        "cash": latest["cash"],
        "holdingsValue": latest["holdingsValue"],
        "totalFees": money(sum(trade["fee"] for trade in state["trades"])),
        "tradeCount": len(state["trades"]),
        "liveDays": live_days,
        "backfillDays": backfill_days,
        "targetDays": target_days,
        "progress": min(1.0, live_days / target_days),
    }
