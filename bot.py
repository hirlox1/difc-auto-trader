import os
import pandas as pd
import numpy as np
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest, GetAssetsRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, AssetClass
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest, StockSnapshotRequest, CryptoLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

API_KEY = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]

trading = TradingClient(API_KEY, SECRET_KEY, paper=True)
stock_data = StockHistoricalDataClient(API_KEY, SECRET_KEY)
crypto_data = CryptoHistoricalDataClient(API_KEY, SECRET_KEY)

CRYPTO_PAIRS = [
    "BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "AVAX/USD", "LINK/USD",
    "DOGE/USD", "ADA/USD", "DOT/USD", "LTC/USD", "BCH/USD", "UNI/USD",
    "AAVE/USD", "SHIB/USD", "PEPE/USD", "SUI/USD", "NEAR/USD", "ATOM/USD"
]
MAX_POSITIONS = 8
RISK_PCT = 0.01  # Strictly 1% max risk per trade

def analyze_momentum(df):
    if len(df) < 60:
        return None
    close, high, low = df["close"], df["high"], df["low"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rsi = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()

    c, e9, e21, r, a = float(close.iloc[-1]), float(ema9.iloc[-1]), float(ema21.iloc[-1]), float(rsi.iloc[-1]), float(atr.iloc[-1])
    score = abs(e9 - e21) / c
    if c > e9 > e21 and 45 <= r <= 75:
        return "LONG", c, a, score
    if c < e9 < e21 and 25 <= r <= 55:
        return "SHORT", c, a, score
    return None

def manage_open_crypto(positions, tf_15m):
    for p in positions:
        if p.asset_class != AssetClass.CRYPTO:
            continue
        pair = p.symbol if "/" in p.symbol else p.symbol[:-3] + "/" + p.symbol[-3:]
        try:
            bars = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=pair, timeframe=tf_15m, limit=30)).df
            if bars.empty:
                continue
            df = bars.reset_index()
            tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift()).abs(), (df["low"] - df["close"].shift()).abs()], axis=1).max(axis=1)
            atr = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
            entry, curr = float(p.avg_entry_price), float(p.current_price)
            stop_dist = 1.2 * atr
            if curr <= entry - stop_dist or curr >= entry + 2 * stop_dist:
                trading.close_position(p.symbol)
                print(f"CLOSED CRYPTO {pair} | Entry: {entry:.4f} | Exit: {curr:.4f}")
        except Exception as e:
            print(f"Crypto exit check skipped {pair}: {e}")

def get_top_stocks(limit=40):
    assets = trading.get_all_assets(GetAssetsRequest(asset_class=AssetClass.US_EQUITY, status="active"))
    symbols = [a.symbol for a in assets if a.tradable and a.fractionable and "." not in a.symbol]
    movers = []
    for i in range(0, len(symbols), 1000):
        try:
            snaps = stock_data.get_stock_snapshot(StockSnapshotRequest(symbol_or_symbols=symbols[i:i+1000]))
            for sym, s in snaps.items():
                if s and s.daily_bar and s.daily_bar.close >= 5 and s.daily_bar.volume >= 500_000:
                    movers.append((sym, s.daily_bar.volume * s.daily_bar.close))
        except Exception:
            continue
    movers.sort(key=lambda x: x[1], reverse=True)
    return [m[0] for m in movers[:limit]]

def execute_order(symbol, side_str, price, atr, equity, is_crypto=False):
    if is_crypto and side_str == "SHORT":
        return
    stop_dist = 1.2 * atr
    if stop_dist <= 0:
        return
    qty = (equity * RISK_PCT) / stop_dist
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
        print(f"TRADED {side_str} {symbol} | Qty: {qty} | Price: {price:.4f} | SL: {sl} | TP: {tp}")
    except Exception as e:
        print(f"Skipped {symbol}: {e}")

def run():
    tf_15m = TimeFrame(15, TimeFrameUnit.Minute)
    positions = trading.get_all_positions()
    manage_open_crypto(positions, tf_15m)

    positions = trading.get_all_positions()
    acct = trading.get_account()
    equity = float(acct.equity)
    open_syms = {p.symbol.replace("/", "") for p in positions}
    slots = MAX_POSITIONS - len(positions)
    print(f"Equity: ${equity:,.2f} | Open: {len(positions)}/{MAX_POSITIONS}")
    if slots <= 0:
        return

    candidates = []
    # Scan 18 Crypto Pairs 24/7
    for pair in CRYPTO_PAIRS:
        if pair.replace("/", "") in open_syms:
            continue
        try:
            bars = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=pair, timeframe=tf_15m, limit=80)).df
            if not bars.empty:
                sig = analyze_momentum(bars.reset_index())
                if sig:
                    candidates.append((sig[3], pair, sig[0], sig[1], sig[2], True))
        except Exception:
            continue

    # Scan Top 40 US Stocks when market is open
    if trading.get_clock().is_open:
        for sym in get_top_stocks(40):
            if sym in open_syms:
                continue
            try:
                bars = stock_data.get_stock_bars(StockBarsRequest(symbol_or_symbols=sym, timeframe=tf_15m, limit=80)).df
                if not bars.empty:
                    sig = analyze_momentum(bars.reset_index())
                    if sig:
                        candidates.append((sig[3], sym, sig[0], sig[1], sig[2], False))
            except Exception:
                continue

    # Rank strongest momentum setups first and fill all open slots immediately
    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, sym, side_str, price, atr, is_crypto in candidates[:slots]:
        execute_order(sym, side_str, price, atr, equity, is_crypto)

if __name__ == "__main__":
    run()
