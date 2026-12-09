import os, json
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

API_KEY = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]

trading = TradingClient(API_KEY, SECRET_KEY, paper=True)
stock_data = StockHistoricalDataClient(API_KEY, SECRET_KEY)
crypto_data = CryptoHistoricalDataClient()

with open("config.json") as f:
    cfg = json.load(f)

if not cfg.get("bot_active", True):
    print("STATUS: Bot paused via config.json")
    exit()

acct = trading.get_account()
equity = float(acct.equity)
cash = float(acct.cash)
risk_dollars = equity * cfg.get("risk_per_trade", 0.01)
open_symbols = [p.symbol.replace("/", "") for p in trading.get_all_positions()]
market_open = trading.get_clock().is_open

print(f"ACCOUNT: ${equity:,.2f} | Cash: ${cash:,.2f} | Max Risk: ${risk_dollars:,.2f} | US Market Open: {market_open}")

def analyze_and_trade(symbol, is_crypto=False):
    clean_sym = symbol.replace("/", "")
    if clean_sym in open_symbols:
        print(f"SKIP {symbol}: Already in position")
        return
    if not is_crypto and not market_open:
        print(f"SKIP {symbol}: US market closed")
        return

    tf_15m = TimeFrame(15, TimeFrameUnit.Minute)
    tf_1h = TimeFrame(1, TimeFrameUnit.Hour)

    if is_crypto:
        bars_15m = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=tf_15m, limit=100)).df
        bars_1h = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=tf_1h, limit=120)).df
    else:
        bars_15m = stock_data.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf_15m, limit=100)).df
        bars_1h = stock_data.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf_1h, limit=120)).df

    if bars_15m.empty or len(bars_1h) < 50:
        print(f"SKIP {symbol}: Insufficient bar data")
        return

    df15 = bars_15m.reset_index()
    df1h = bars_1h.reset_index()

    ema50_1h = df1h["close"].ewm(span=50).mean().iloc[-1]
    price = float(df15["close"].iloc[-1])

    df15["ema9"] = df15["close"].ewm(span=9).mean()
    df15["ema21"] = df15["close"].ewm(span=21).mean()
    delta = df15["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rsi = float((100 - (100 / (1 + gain / loss))).iloc[-1])

    tr = pd.concat([df15["high"] - df15["low"], (df15["high"] - df15["close"].shift()).abs(), (df15["low"] - df15["close"].shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    sl_dist = 1.2 * atr

    # Cap max position notional at 20% of cash so crypto/stocks never exceed buying power
    max_notional = cash * 0.20
    raw_qty = min(risk_dollars / sl_dist, max_notional / price)
    qty = round(raw_qty, 4) if is_crypto else int(raw_qty)

    print(f"SCAN {symbol} | Price: ${price:,.2f} | 1H EMA50: ${ema50_1h:,.2f} | RSI: {rsi:.1f} | Qty: {qty}")

    if qty <= 0:
        return

    # LONG SETUP
    if price > ema50_1h and df15["ema9"].iloc[-1] > df15["ema21"].iloc[-1] and 42 < rsi < 70:
        sl_price = round(price - sl_dist, 2)
        tp_price = round(price + (2 * sl_dist), 2)
        if is_crypto:
            order = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC)
        else:
            order = MarketOrderRequest(
                symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=tp_price),
                stop_loss=StopLossRequest(stop_price=sl_price)
            )
        trading.submit_order(order)
        print(f"EXECUTED LONG {symbol} | Qty: {qty} | SL: ${sl_price} | TP: ${tp_price}")

    # SHORT SETUP (Stocks Only)
    elif not is_crypto and price < ema50_1h and df15["ema9"].iloc[-1] < df15["ema21"].iloc[-1] and 30 < rsi < 58:
        sl_price = round(price + sl_dist, 2)
        tp_price = round(price - (2 * sl_dist), 2)
        order = MarketOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=tp_price),
            stop_loss=StopLossRequest(stop_price=sl_price)
        )
        trading.submit_order(order)
        print(f"EXECUTED SHORT {symbol} | Qty: {qty} | SL: ${sl_price} | TP: ${tp_price}")

for s in cfg.get("stocks", ["NVDA", "AAPL", "SPY", "TSLA", "MSFT", "AMD"]):
    analyze_and_trade(s, is_crypto=False)

for c in cfg.get("crypto", ["BTC/USD", "ETH/USD", "SOL/USD"]):
    analyze_and_trade(c, is_crypto=True)
