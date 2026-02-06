# IBKR.py
import logging
logging.getLogger("ibapi").setLevel(logging.CRITICAL)  # silencia ruidos de IBKR

import threading, time, math
from ibapi.client import EClient
from ibapi.wrapper import EWrapper
from ibapi.contract import Contract

# ---------------- Subyacente: último CIERRE diario (TRADES, 1 day) ----------------
class _IBHist1D(EClient, EWrapper):
    def __init__(self):
        EClient.__init__(self, self)
        self.ready = False
        self.close = math.nan
        self._done = False
    def nextValidId(self, orderId): self.ready = True
    def historicalData(self, reqId, bar): self.close = float(bar.close)
    def historicalDataEnd(self, reqId, start, end): self._done = True

def get_stock_close_ib(symbol, host="127.0.0.1", port=7497, clientId=200, timeout=12.0) -> float:
    app = _IBHist1D()
    app.connect(host, port, clientId)
    threading.Thread(target=app.run, daemon=True).start()

    t0 = time.time()
    while not app.ready and time.time()-t0 < timeout:
        time.sleep(0.05)

    c = Contract()
    c.symbol, c.secType, c.currency, c.exchange = symbol.upper(), "STK", "USD", "SMART"

    app.reqHistoricalData(
        reqId=1, contract=c, endDateTime="",
        durationStr="1 D", barSizeSetting="1 day",
        whatToShow="TRADES", useRTH=1, formatDate=2,
        keepUpToDate=False, chartOptions=[]
    )

    t0 = time.time()
    while not app._done and time.time()-t0 < timeout:
        time.sleep(0.05)

    px = app.close
    app.disconnect()
    return px

# ---------------- Opción: “close” proxy vía histórico intradía MIDPOINT ----------------
class _IBOptHistIntra(EClient, EWrapper):
    def __init__(self):
        EClient.__init__(self, self)
        self.ready = False
        self.details = None
        self.last_close = math.nan
        self._done = False
    def nextValidId(self, orderId): self.ready = True
    def contractDetails(self, reqId, details):
        if self.details is None:
            self.details = details.contract  # contrato calificado (conId, tradingClass)
    def historicalData(self, reqId, bar):
        self.last_close = float(bar.close)   # nos quedamos con el último close recibido
    def historicalDataEnd(self, reqId, start, end):
        self._done = True

def get_option_close_ib(symbol, expiry_yyyy_mm_dd, strike, call_or_put,
                        host="127.0.0.1", port=7497, clientId=311, timeout=15.0) -> float:
    app = _IBOptHistIntra()
    app.connect(host, port, clientId)
    threading.Thread(target=app.run, daemon=True).start()

    t0 = time.time()
    while not app.ready and time.time()-t0 < timeout:
        time.sleep(0.05)

    right = 'C' if str(call_or_put).lower() == 'call' else 'P'
    exp = expiry_yyyy_mm_dd.replace('-', '')

    # 1) calificar contrato
    probe = Contract()
    probe.symbol, probe.secType, probe.currency, probe.exchange = symbol.upper(), "OPT", "USD", "SMART"
    probe.lastTradeDateOrContractMonth, probe.strike, probe.right, probe.multiplier = exp, float(strike), right, "100"
    app.reqContractDetails(9201, probe)

    t0 = time.time()
    while app.details is None and time.time()-t0 < timeout:
        time.sleep(0.05)
    if app.details is None:
        app.disconnect()
        return math.nan

    opt = app.details

    # 2) histórico intradía 1D, barras 1min, MIDPOINT (funciona con delayed)
    app.reqHistoricalData(
        reqId=1, contract=opt, endDateTime="",
        durationStr="1 D", barSizeSetting="1 min",
        whatToShow="MIDPOINT", useRTH=1, formatDate=2,
        keepUpToDate=False, chartOptions=[]
    )

    t0 = time.time()
    while not app._done and time.time()-t0 < timeout:
        time.sleep(0.05)

    px = app.last_close
    app.disconnect()
    return px  