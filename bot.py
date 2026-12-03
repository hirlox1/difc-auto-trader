import os
import pandas as pd
import numpy as np
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest, GetAssetsRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, AssetClass
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

API_KEY = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]

trading = TradingClient(API_KEY, SECRET_KEY, paper=True)
stock_data = StockHistoricalDataClient(API_KEY, SECRET_KEY)
crypto_data = CryptoHistoricalDataClient(API_KEY, SECRET_KEY)

CRYPTO_PAIRS = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "AVAX/USD", "LINK/USD", "DOGE/USD", "ADA/USD", "DOT/USD", "LTC/USD"]
MAX_POSITIONS = 8
RISK_PCT = 0.01  # Strictly 1% max risk per trade

def compute_indicators(df):
    close = df["close"]
    high, low, vol = df["high"], df["low"], df["volume"]
    df["ema20"] = close.ewm(span=20, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    df["vol_avg"] = vol.rolling(20).mean()
    return df

def check_4_confirmations(df):
    if len(df) < 205:
        return None
    df = compute_indicators(df)
    curr, prev = df.iloc[-1], df.iloc[-2]
    vol_surge = curr["volume"] > 1.3 * curr["vol_avg"]
    # Long: Above EMA200 + EMA20 crosses above EMA50 + RSI 45-68 + 1.3x Volume
    if curr["close"] > curr["ema200"] and prev["ema20"] <= prev["ema50"] and curr["ema20"] > curr["ema50"] and 45 <= curr["rsi"] <= 68 and vol_surge:
        return "LONG", float(curr["close"]), float(curr["atr"])
    # Short (Stocks): Below EMA200 + EMA20 crosses below EMA50 + RSI 32-55 + 1.3x Volume
    if curr["close"] < curr["ema200"] and prev["ema20"] >= prev["ema50"] and curr["ema20"] < curr["ema50"] and 32 <= curr["rsi"] <= 55 and vol_surge:
        return "SHORT", float(curr["close"]), float(curr["atr"])
    return None

def get_top_stock_movers(limit=25):
    assets = trading.get_all_assets(GetAssetsRequest(asset_class=AssetClass.US_EQUITY, status="active"))
    symbols = [a.symbol for a in assets if a.tradable and a.fractionable and "." not in a.symbol]
    movers = []
    for i in range(0, len(symbols), 1000):
        try:
            snaps = stock_data.get_stock_snapshot(StockSnapshotRequest(symbol_or_symbols=symbols[i:i+1000]))
            for sym, s in snaps.items():
                if s and s.daily_bar and s.daily_bar.close >= 10 and s.daily_bar.volume >= 1_000_000:
                    movers.append((sym, s.daily_bar.volume * s.daily_bar.close))
        except Exception:
            continue
    movers.sort(key=lambda x: x[1], reverse=True)
    return [m[0] for m in movers[:limit]]

def place_trade(symbol, side_str, price, atr, equity, is_crypto=False):
    if is_crypto and side_str == "SHORT":
        return  # Alpaca spot crypto is long-only
    stop_dist = 1.2 * atr
    if stop_dist <= 0:
        return
    risk_dollars = equity * RISK_PCT
    qty = risk_dollars / stop_dist
    qty = round(qty, 4) if is_crypto else int(qty)
    if qty <= 0 or (qty * price) > (equity * 0.25):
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
        print(f"EXECUTED {side_str} {symbol} | Qty: {qty} | Entry: ~{price:.2f} | SL: {sl} | TP: {tp}")
    except Exception as e:
        print(f"Order skipped for {symbol}: {e}")

def run():
    acct = trading.get_account()
    equity = float(acct.equity)
    positions = trading.get_all_positions()
    open_syms = {p.symbol.replace("/", "") for p in positions}
    slots = MAX_POSITIONS - len(positions)
    print(f"Equity: ${equity:,.2f} | Open Positions: {len(positions)}/{MAX_POSITIONS}")
    if slots <= 0:
        return

    tf_15m = TimeFrame(15, TimeFrameUnit.Minute)
    # 1. Scan 10 Crypto Pairs 24/7
    for pair in CRYPTO_PAIRS:
        if slots <= 0 or pair.replace("/", "") in open_syms:
            continue
        try:
            bars = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=pair, timeframe=tf_15m, limit=220)).df
            if not bars.empty:
                sig = check_4_confirmations(bars.reset_index())
                if sig:
                    place_trade(pair, sig[0], sig[1], sig[2], equity, is_crypto=True)
                    slots -= 1
        except Exception:
            continue

    # 2. Scan Top High-Volume US Stocks when market is open
    if trading.get_clock().is_open and slots > 0:
        for sym in get_top_stock_movers(25):
            if slots <= 0 or sym in open_syms:
                continue
            try:
                bars = stock_data.get_stock_bars(StockBarsRequest(symbol_or_symbols=sym, timeframe=tf_15m, limit=220)).df
                if not bars.empty:
                    sig = check_4_confirmations(bars.reset_index())
                    if sig:
                        place_trade(sym, sig[0], sig[1], sig[2], equity, is_crypto=False)
                        slots -= 1
            except Exception:
                continue

if __name__ == "__main__":
    run()
