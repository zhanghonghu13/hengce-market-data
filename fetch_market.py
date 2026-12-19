import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "market.json"
STOCK_COUNT = int(os.getenv("MARKET_STOCK_COUNT", "50"))


def select_universe() -> list[tuple[str, str, str]]:
    frame = ak.stock_zh_a_spot_tx()
    required = {"code", "name", "zsz"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("腾讯现货列表未返回代码、名称和总市值")
    stocks = frame.loc[frame["code"].astype(str).str.match(r"^(sh|sz)\d{6}$")].copy()
    stocks = stocks.loc[~stocks["name"].astype(str).str.contains("ST|退", regex=True)]
    stocks["marketCap"] = pd.to_numeric(stocks["zsz"], errors="coerce")
    stocks = stocks.dropna(subset=["marketCap"]).sort_values("marketCap", ascending=False)
    selected = stocks.head(STOCK_COUNT)
    if len(selected) < STOCK_COUNT:
        raise RuntimeError(f"有效股票池仅有 {len(selected)} 只，目标为 {STOCK_COUNT} 只")
    return [(str(row["code"])[2:], str(row["code"]), str(row["name"])) for _, row in selected.iterrows()]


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


def main() -> None:
    if not 3 <= STOCK_COUNT <= 300:
        raise RuntimeError("MARKET_STOCK_COUNT 必须在 3 到 300 之间")
    now = datetime.now(timezone(timedelta(hours=8)))
    universe = select_universe()
    print(f"已选择 {len(universe)} 只腾讯 A 股总市值靠前且非 ST 的股票", flush=True)
    stocks = []
    failures = []
    for index, (code, symbol, name) in enumerate(universe):
        try:
            stock = fetch_stock(code, symbol, name, "20240101", now.strftime("%Y%m%d"))
            stocks.append(stock)
            print(f"{index + 1}/{len(universe)} {code} {name}: {len(stock['candles'])} 根", flush=True)
        except Exception as error:
            failures.append({"code": code, "message": str(error)})
            print(f"{code} 获取失败: {error}", flush=True)
        if index < len(universe) - 1:
            time.sleep(0.35)

    minimum = max(3, int(STOCK_COUNT * 0.8))
    if len(stocks) < minimum:
        raise RuntimeError(f"可用股票仅 {len(stocks)} 只，低于要求的 {minimum} 只，未覆盖行情快照")
    payload = {
        "source": "AKShare",
        "provider": "腾讯行情 / stock_zh_a_hist_tx",
        "universe": f"腾讯 A 股总市值前 {STOCK_COUNT}（非 ST）",
        "generatedAt": now.isoformat(timespec="seconds"),
        "dataAsOf": max(stock["candles"][-1]["date"] for stock in stocks),
        "adjust": "qfq",
        "stocks": stocks,
        "failures": failures,
    }
    if OUTPUT.exists():
        previous = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if previous.get("stocks") == stocks:
            print("NO_CHANGE: 行情与股票池没有变化", flush=True)
            return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"已写入 {OUTPUT}，共 {len(stocks)} 只股票，{len(failures)} 只失败", flush=True)


if __name__ == "__main__":
    main()
