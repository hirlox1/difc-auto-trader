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
    print("Bot paused via config.json")
    exit()

equity = float(trading.get_account().equity)
risk_dollars = equity * cfg.get("risk_per_trade", 0.01)
open_symbols = [p.symbol.replace("/", "") for p in trading.get_all_positions()]

def analyze_and_trade(symbol, is_crypto=False):
    clean_sym = symbol.replace("/", "")
    if clean_sym in open_symbols:
        return

    tf_15m = TimeFrame(15, TimeFrameUnit.Minute)
    tf_1h = TimeFrame(1, TimeFrameUnit.Hour)

    if is_crypto:
        bars_15m = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=tf_15m, limit=100)).df
        bars_1h = crypto_data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=tf_1h, limit=220)).df
    else:
        bars_15m = stock_data.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf_15m, limit=100)).df
        bars_1h = stock_data.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf_1h, limit=220)).df

    if bars_15m.empty or len(bars_1h) < 200:
        return

    df15 = bars_15m.reset_index()
    df1h = bars_1h.reset_index()

    # 1H Macro Trend Filter (200 EMA)
    ema200_1h = df1h["close"].ewm(span=200).mean().iloc[-1]
    price = df15["close"].iloc[-1]
    macro_bull = price > ema200_1h

    # 15M Entry Signals (20/50 EMA + RSI + ATR)
    df15["ema20"] = df15["close"].ewm(span=20).mean()
    df15["ema50"] = df15["close"].ewm(span=50).mean()
    delta = df15["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / loss)).iloc[-1]

    tr = pd.concat([df15["high"] - df15["low"], (df15["high"] - df15["close"].shift()).abs(), (df15["low"] - df15["close"].shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]

    # Long Setup
    if macro_bull and df15["ema20"].iloc[-1] > df15["ema50"].iloc[-1] and 45 < rsi < 68:
        sl_dist = 1.2 * atr
        qty = round(risk_dollars / sl_dist, 4 if is_crypto else 0)
        if qty <= 0:
            return
        sl_price = round(price - sl_dist, 2)
        tp_price = round(price + (2 * sl_dist), 2)

        if is_crypto:
            order = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC)
        else:
            order = MarketOrderRequest(
                symbol=symbol, qty=int(qty), side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=tp_price),
                stop_loss=StopLossRequest(stop_price=sl_price)
            )
        trading.submit_order(order)
        print(f"BUY {symbol} | Qty: {qty} | SL: {sl_price} | TP: {tp_price}")

for s in cfg.get("stocks", ["NVDA", "AAPL", "SPY", "TSLA"]):
    analyze_and_trade(s, is_crypto=False)

for c in cfg.get("crypto", ["BTC/USD", "ETH/USD"]):
    analyze_and_trade(c, is_crypto=True)
