import os, json
from datetime import datetime, timedelta, timezone
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, AssetClass
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

API_KEY = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]

trading = TradingClient(API_KEY, SECRET_KEY, paper=True)
stock_data = StockHistoricalDataClient(API_KEY, SECRET_KEY)
crypto_data = CryptoHistoricalDataClient(API_KEY, SECRET_KEY)
RISK_PCT = 0.01

def analyze(df, mode, is_crypto):
    if len(df) < 55:
        return None
    c, h, l = df["close"], df["high"], df["low"]
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    price, e20, e50, a = float(c.iloc[-1]), float(ema20.iloc[-1]), float(ema50.iloc[-1]), float(atr.iloc[-1])
    score = abs(e20 - e50) / price
    if mode == "nonstop":
        return ("LONG" if is_crypto or price >= e20 else "SHORT"), price, a, score
    if price > e20 > e50:
        return "LONG", price, a, score
    if not is_crypto and price < e20 < e50:
        return "SHORT", price, a, score
    return None

def manage_crypto(positions, tf, start_dt):
    for p in positions:
        if p.asset_class != AssetClass.CRYPTO:
            continue
        pair = p.symbol if "/" in p.symbol else p.symbol[:-3] + "/" + p.symbol[-3:]
        try:
            bars = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=pair, timeframe=tf, start=start_dt)).df
            if bars.empty:
                continue
            df = bars.reset_index()
            tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift()).abs(), (df["low"] - df["close"].shift()).abs()], axis=1).max(axis=1)
            atr = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
            entry, curr = float(p.avg_entry_price), float(p.current_price)
            if curr <= entry - 1.2 * atr or curr >= entry + 2.4 * atr:
                trading.close_position(p.symbol)
                print(f"CLOSED {pair} | Entry: {entry:.4f} | Exit: {curr:.4f}")
        except Exception as e:
            print(f"Skip exit {pair}: {e}")

def execute(symbol, side_str, price, atr, equity, is_crypto):
    stop_dist = 1.2 * atr
    if stop_dist <= 0 or price <= 0:
        return
    dollar_size = min((equity * RISK_PCT) / (stop_dist / price), equity * 0.12)
    qty = round(dollar_size / price, 4) if is_crypto else int(dollar_size / price)
    if qty <= 0:
        return
    is_long = side_str == "LONG"
    sl = round(price - stop_dist if is_long else price + stop_dist, 2)
    tp = round(price + 2 * stop_dist if is_long else price - 2 * stop_dist, 2)
    side = OrderSide.BUY if is_long else OrderSide.SELL
    try:
        if is_crypto:
            trading.submit_order(MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.GTC))
        else:
            trading.submit_order(MarketOrderRequest(
                symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=tp),
                stop_loss=StopLossRequest(stop_price=sl)
            ))
        print(f"TRADED {side_str} {symbol} | Qty: {qty} | Price: {price:.4f} | SL: {sl} | TP: {tp}")
    except Exception as e:
        print(f"Skipped {symbol}: {e}")

def run():
    with open("config.json") as f:
        cfg = json.load(f)
    tf = TimeFrame(15, TimeFrameUnit.Minute)
    start_dt = datetime.now(timezone.utc) - timedelta(days=4)
    positions = trading.get_all_positions()
    manage_crypto(positions, tf, start_dt)

    if not cfg.get("enabled", True):
        print("BOT PAUSED via website control.")
        return

    positions = trading.get_all_positions()
    equity = float(trading.get_account().equity)
    open_syms = {p.symbol.replace("/", "") for p in positions}
    slots = int(cfg.get("max_positions", 8)) - len(positions)
    mode = cfg.get("mode", "smart")
    print(f"Equity: ${equity:,.2f} | Open: {len(positions)}/{cfg.get('max_positions', 8)} | Mode: {mode}")
    if slots <= 0:
        return

    candidates = []
    for pair in cfg.get("crypto", []):
        if pair.replace("/", "") in open_syms:
            continue
        try:
            bars = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=pair, timeframe=tf, start=start_dt)).df
            if not bars.empty:
                sig = analyze(bars.reset_index(), mode, True)
                if sig:
                    candidates.append((sig[3], pair, sig[0], sig[1], sig[2], True))
        except Exception:
            continue

    if trading.get_clock().is_open:
        for sym in cfg.get("stocks", []):
            if sym in open_syms:
                continue
            try:
                bars = stock_data.get_stock_bars(StockBarsRequest(symbol_or_symbols=sym, timeframe=tf, start=start_dt)).df
                if not bars.empty:
                    sig = analyze(bars.reset_index(), mode, False)
                    if sig:
                        candidates.append((sig[3], sym, sig[0], sig[1], sig[2], False))
            except Exception:
                continue

    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, sym, side_str, price, atr, is_crypto in candidates[:slots]:
        execute(sym, side_str, price, atr, equity, is_crypto)

if __name__ == "__main__":
    run()
