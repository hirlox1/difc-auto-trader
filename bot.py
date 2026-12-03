import os, yfinance as yf, pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest, MarketOrderRequest, StopLossRequest, TakeProfitRequest
from alpaca.trading.enums import AssetClass, AssetStatus, OrderSide, TimeInForce, OrderClass
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockSnapshotRequest

API_KEY = os.environ["PKLWFIFR3W3SVFZUHR7AIS4COT"]
SECRET_KEY = os.environ["7PJ741BEz48WqCfkRGpNvSahJc1T9g62gWgvYBNx7TpP"]
TOP_10_CRYPTOS = ["BTC/USD","ETH/USD","SOL/USD","XRP/USD","AVAX/USD","LINK/USD","DOGE/USD","ADA/USD","DOT/USD","LTC/USD"]

client = TradingClient(API_KEY, SECRET_KEY, paper=True)
data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

def get_active_movers(max_candidates=120):
    assets = client.get_all_assets(GetAssetsRequest(asset_class=AssetClass.US_EQUITY, status=AssetStatus.ACTIVE))
    symbols = [a.symbol for a in assets if a.tradable and a.fractionable and "." not in a.symbol]
    movers = []
    for i in range(0, len(symbols), 500):
        try:
            snaps = data_client.get_stock_snapshot(StockSnapshotRequest(symbol_or_symbols=symbols[i:i+500]))
            for sym, s in snaps.items():
                if s and s.daily_bar and s.daily_bar.close >= 5 and s.daily_bar.volume >= 500000:
                    movers.append((s.daily_bar.volume, sym))
        except Exception: continue
    movers.sort(reverse=True)
    return [sym for _, sym in movers[:max_candidates]], len(symbols)

def scan_batch(yf_syms):
    if not yf_syms: return {}
    data = yf.download(yf_syms, period="5d", interval="15m", group_by="ticker", progress=False, threads=True)
    out = {}
    for s in yf_syms:
        try:
            df = (data[s] if len(yf_syms) > 1 else data).dropna()
            if len(df) < 60: continue
            c, h, l = df["Close"], df["High"], df["Low"]
            e20, e50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
            d = c.diff()
            rs = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean() / (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
            rsi = 100 - (100 / (1 + rs))
            atr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1).ewm(alpha=1/14, adjust=False).mean()
            if e20.iloc[-1] > e50.iloc[-1] and e20.iloc[-2] <= e50.iloc[-2] and rsi.iloc[-1] < 65:
                out[s] = ("BUY", float(c.iloc[-1]), float(atr.iloc[-1]))
            elif e20.iloc[-1] < e50.iloc[-1] and e20.iloc[-2] >= e50.iloc[-2] and rsi.iloc[-1] > 35:
                out[s] = ("SELL", float(c.iloc[-1]), float(atr.iloc[-1]))
        except Exception: continue
    return out

def run():
    pos = client.get_all_positions()
    open_s = {p.symbol for p in pos}
    for p in pos:
        if p.asset_class == AssetClass.CRYPTO:
            pl_pct = float(p.unrealized_plpc)
            if pl_pct <= -0.025 or pl_pct >= 0.05:
                client.close_position(p.symbol)
                print(f"CLOSED CRYPTO {p.symbol} at {pl_pct*100:.2f}% P&L")
    if len(pos) >= 8: return
    acct = client.get_account()
    equity, bp = float(acct.equity), float(acct.non_marginable_buying_power)
    for ys, (sd, pr, at) in scan_batch([c.replace("/", "-") for c in TOP_10_CRYPTOS]).items():
        asym = ys.replace("-", "/")
        if sd == "BUY" and asym.replace("/", "") not in open_s and at > 0:
            qty = min(round((equity * 0.01) / (at * 1.2), 4), round((bp * 0.20) / pr, 4))
            if qty > 0 and qty * pr >= 10:
                client.submit_order(MarketOrderRequest(symbol=asym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC))
                print(f"CRYPTO BUY: {qty} {asym} @ ~${pr:.4f}")
    if client.get_clock().is_open:
        movers, total = get_active_movers()
        for s, (sd, pr, at) in scan_batch(movers).items():
            if s not in open_s and at > 0:
                stop = at * 1.2
                qty = min(int((equity * 0.01) // stop), int((float(acct.buying_power) * 0.20) // pr))
                if qty >= 1:
                    sl = round(pr - stop if sd == "BUY" else pr + stop, 2)
                    tp = round(pr + stop*2 if sd == "BUY" else pr - stop*2, 2)
                    client.submit_order(MarketOrderRequest(symbol=s, qty=qty, side=OrderSide.BUY if sd=="BUY" else OrderSide.SELL,
                        time_in_force=TimeInForce.DAY, order_class=OrderClass.BRACKET,
                        stop_loss=StopLossRequest(stop_price=sl), take_profit=TakeProfitRequest(limit_price=tp)))
                    print(f"STOCK {sd}: {qty} {s} @ ~${pr:.2f}")
        print(f"Scanned {len(movers)} top movers out of {total} total Alpaca stocks.")
    else:
        print("24/7 Crypto scan done. US Market closed right now.")

if __name__ == "__main__":
    run()
