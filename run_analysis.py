import numpy as np
from datetime import datetime, date
from IBKR import get_stock_close_ib, get_option_close_ib
from math import exp, sqrt, isfinite, log, nan
from scipy.stats import norm
import pandas as pd





def days_to_expiry(expiry):
    if isinstance(expiry, int) or expiry == 0:
        return 3
    d = datetime.strptime(expiry, "%Y-%m-%d").date()
    return max((d - date.today()).days, 1)
# --- OPTION CLOSE (histórico 1D; funciona con delayed) ---



class option_valuation:
    def __init__(self, call_or_put, k,type, expiry, underlying,s0,r= 0.04):
        self.call_or_put = str(call_or_put).lower()
        self.k = float(k)
        self.type = str(type).lower()
        self.expiry = expiry
        self.underlying = str(underlying).upper()
        self.r_annual = r
        self.n = days_to_expiry(self.expiry)        
        self.s0 = s0

        self.dt = 1/365.0
                # <-- Corregido: Inicializar option_model_price a None
        self.option_market_price = None
        self.option_model_price = None
        self.sigma = None
        self.u = None
        self.d = None
        self.q = None

        self.run_valuation()

    def run_valuation(self):
        
        self.option_market_price = float(self.get_option_market_price())

        if np.isnan(self.option_market_price) or not isfinite(self.option_market_price):
            return

        # 2. Find implied volatility and set parameters
        self.sigma = self._get_sigma_implied()
        if self.sigma is None or not isfinite(self.sigma):
        # Si la sigma es inválida, se detiene la valoración
            return

        self.u = np.exp(self.sigma * np.sqrt(self.dt))
        self.d = 1 / self.u
        r_step = np.exp(self.r_annual * self.dt)  
        q_raw = (r_step - self.d) / (self.u - self.d)
        self.q = float(np.clip(q_raw, 1e-8, 1.0 - 1e-8))


        self.option_model_price = self._calculate_model_price(self.u, self.d, self.q)
    
    def _get_sigma_implied(self, tol=1e-5, max_iter=100):
        target = float(self.option_market_price)
        r_step = np.exp(self.r_annual * self.dt)
        lo= 1e-6
        hi= 3.0

        def price_with_sigma(sig):
            u = np.exp(sig * np.sqrt(self.dt))
            d = 1.0 / u
            denom = (u - d)
            if denom <= 0:
                return np.inf
            q = (r_step - d) / denom
            if not (0.0 < q < 1.0):
                return np.inf
            q = float(np.clip(q, 1e-8, 1.0 - 1e-8))
            return self._calculate_model_price(u, d, q)

        f_lo = price_with_sigma(lo) - target
        f_hi = price_with_sigma(hi) - target

        # intenta expandir para lograr bracket
        expands = 0
        while (not isfinite(f_lo) or not isfinite(f_hi) or f_lo * f_hi > 0) and expands < 12:
            hi *= 2.0
            f_hi = price_with_sigma(hi) - target
            expands += 1

        # si sigue sin bracket, fallback: grid y elegir el mejor sigma por |error|
        if not isfinite(f_lo) or not isfinite(f_hi) or f_lo * f_hi > 0:
            grid = np.geomspace(1e-4, 3.0, 40)
            best_sig, best_err = None, float("inf")
            for sig in grid:
                px = price_with_sigma(sig)
                if isfinite(px):
                    err = abs(px - target)
                    if err < best_err:
                        best_err, best_sig = err, sig
            # si aún no hay valor válido (muy raro), usar σ mínima razonable
            return best_sig if best_sig is not None else 0.20

        # bisección normal
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            f_mid = price_with_sigma(mid) - target
            if not isfinite(f_mid):
                lo = mid
                f_lo = f_mid
                continue
            if abs(f_mid) < tol:
                return float(mid)
            if f_lo * f_mid <= 0:
                hi, f_hi = mid, f_mid
            else:
                lo, f_lo = mid, f_mid

        return float(0.5 * (lo + hi))



    def _calculate_model_price(self, u, d, q):
        S = np.zeros((self.n + 1, self.n + 1), dtype=np.float64)
        S[0, 0] = self.s0

        logu = np.log(u)
        logd = np.log(d)

        for j in range(1, self.n + 1):
            for i in range(0, j + 1):
                # S_{i,j} = S0 * u^{j-i} * d^{i}
                exponent = (j - i) * logu + i * logd
                S[i, j] = self.s0 * np.exp(exponent)

        V = np.zeros_like(S)
        
        for i in range(self.n + 1):
            if self.call_or_put == 'call':
                V[i, self.n] = max(S[i, self.n] - self.k, 0.0)
            else:
                V[i, self.n] = max(self.k - S[i, self.n], 0.0)
        
        r_step = np.exp(self.r_annual * self.dt)
        for j in range(self.n - 1, -1, -1):
            for i in range(0, j + 1):
                continuation = (q * V[i, j+1] + (1.0 - q) * V[i + 1, j + 1]) / r_step
                if self.type == 'american':
                    intrinsic = max(S[i, j] - self.k, 0.0) if self.call_or_put == 'call' else max(self.k - S[i, j], 0.0)
                    V[i, j] = max(intrinsic, continuation)
                else:
                    V[i, j] = continuation

        return V[0, 0]
            

    def get_option_market_price(self):
        # Precio “simple” de la opción desde IBKR (proxy close vía intradía MIDPOINT)
        return get_option_close_ib(
            symbol=self.underlying,
            expiry_yyyy_mm_dd=str(self.expiry),
            strike=self.k,
            call_or_put=self.call_or_put
        )
        
        
    def _create_result_dict(self, model_price, market_price, sigma, eps):
        if np.isnan(market_price) or model_price is None:
            return {
                "Activo": self.underlying, "Strike": self.k, "Vencimiento": self.expiry,
                "Tipo": self.call_or_put, "Precio Modelo": None, "Precio Mercado": None,
                "Sigma": None, "Diferencia": None, "Estado": "Error",
                "Acción": "Datos no encontrados"
            }
        
        eps = 0
        diff = model_price - market_price
        eps = market_price * 0.025

        if diff < -eps:
            status = "Sobrevalorada"
            action = "Vender"
        elif diff > eps:
            status = "Subvalorada"
            action = "Comprar"
        else:
            status = "Alineada"
            action = "Ninguna"

        print(f"{self.underlying} {self.call_or_put} K={self.k} Vto={self.expiry} | Modelo: {model_price}, Mercado: {market_price}, Sigma: {sigma}, Diff: {diff} => {status} ({action})")

        return {
            "Activo": self.underlying, "Strike": self.k, "Vencimiento": self.expiry,
            "Tipo": self.call_or_put,
            "Precio Modelo": round(model_price, 4) if isfinite(model_price) else None,
            "Precio Mercado": round(market_price, 4) if isfinite(market_price) else None,
            "Sigma": round(sigma, 4) if isfinite(sigma) else None,
            "Diferencia": round(diff, 4) if isfinite(diff) else None,
            "Estado": status, "Acción": action
        }
    
    def get_arbitration(self, eps=0.0):
        # Esta función ahora solo llama al método auxiliar
        return self._create_result_dict(
            self.option_model_price, self.option_market_price, self.sigma, eps
        )
    
    def calculate_greeks(self):
        """Calcula Delta, Vega y Theta usando las fórmulas de Black-Scholes."""
        # Asegúrate de que sigma y otros parámetros necesarios no sean NaN o None
        if self.sigma is None or not isfinite(self.sigma) or not isfinite(self.s0) or not isfinite(self.k):
            return {'delta': nan, 'vega': nan, 'theta': nan}

        S = self.s0
        K = self.k
        r = self.r_annual # Usamos la tasa anual
        T = self.n * self.dt # Tiempo hasta el vencimiento en AÑOS
        sigma = self.sigma

        # Asegurarse de que T > 0 para evitar división por cero o logaritmo de cero
        if T <= 1e-6: # Un valor pequeño para evitar problemas numéricos
             return {'delta': nan, 'vega': nan, 'theta': nan}

        d1 = (log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

        if self.call_or_put == 'call':
            delta = norm.cdf(d1)
            theta = (- (S * norm.pdf(d1) * sigma) / (2 * sqrt(T)) - r * K * exp(-r * T) * norm.cdf(d2)) / 365.0 # Theta por día
        elif self.call_or_put == 'put':
            delta = norm.cdf(d1) - 1
            theta = (- (S * norm.pdf(d1) * sigma) / (2 * sqrt(T)) + r * K * exp(-r * T) * norm.cdf(-d2)) / 365.0 # Theta por día
        else:
            return {'delta': nan, 'vega': nan, 'theta': nan}

        vega = (S * norm.pdf(d1) * sqrt(T)) / 100.0 # Vega por 1% de cambio en vol

        return {'delta': delta, 'vega': vega, 'theta': theta}
    

        
def get_underlying_market_price(underlying):
        # S0 = último cierre diario del subyacente desde IBKR
    return get_stock_close_ib(underlying)




contratos_a_valorar = {
    "USO": {
        "2025-10-17": [60.0, 65.0, 70.0, 75.0, 80.0],
        "2025-10-24": [60.0, 65.0, 70.0, 75.0, 80.0],
        "2025-10-31": [60.0, 65.0, 70.0, 75.0, 80.0],
        "2025-11-21": [60.0, 65.0, 70.0, 75.0, 80.0],
        "2025-12-19": [60.0, 65.0, 70.0, 75.0, 80.0]
    },
    "GLD": {
        "2025-10-17": [330.0, 335.0, 340.0, 345.0, 350.0],
        "2025-10-24": [330.0, 335.0, 340.0, 345.0, 350.0],
        "2025-10-31": [330.0, 335.0, 340.0, 345.0, 350.0],
        "2025-11-21": [330.0, 335.0, 340.0, 345.0, 350.0],
        "2025-12-19": [330.0, 335.0, 340.0, 345.0, 350.0]
    },
    "UNG": {
        "2025-10-17": [8,10,12,14,16],
        "2025-10-24": [8,10,12,14,16],
        "2025-10-31": [8,10,12,14,16],
        "2025-11-21": [8,10,12,14,16],
        "2025-12-19": [8,10,12,14,16]
    },
    "DBC": {
        "2025-10-17": [18,20,22,24,26],
        "2025-11-21": [18,20,22,24,26],
        "2026-01-16": [18,20,22,24,26],
    },
    "SLV": {
        "2025-10-17": [38.5, 39, 39.5, 40.0, 40.5],
        "2025-10-24": [38.5, 39, 39.5, 40.0, 40.5],
        "2025-10-31": [38.5, 39, 39.5, 40.0, 40.5],
        "2025-11-21": [38.5, 39, 39.5, 40.0, 40.5],
        "2025-12-19": [38.5, 39, 39.5, 40.0, 40.5]
    },
    "PALL": {
        "2025-10-17": [100, 103, 105, 108, 110],
        "2025-11-21": [100, 103, 105, 108, 110],
        "2025-12-19": [100, 103, 105, 108, 110]
    },
    "UGA": {
        "2025-10-17": [60,62,64,66,68],
        "2025-11-21": [60,62,64,66,68],
        "2025-12-19": [60,62,64,66,68]
    },
    "CPER": {
        "2025-10-17": [19.0, 20.0, 21.0, 22.0, 23.0],
        "2025-11-21": [19.0, 20.0, 21.0, 22.0, 23.0]
    }
}


# -------------EJECUCIÓN PRINCIPAL-----------------

option_types = ['call', 'put']
results = []

underlying_prices = {
    activo: get_stock_close_ib(activo)
    for activo in contratos_a_valorar.keys()
}

for activo, vencimientos in contratos_a_valorar.items():
    s0_price = underlying_prices.get(activo)
    if not isfinite(s0_price):
        results.append({
            "Activo": activo, "Strike": None, "Vencimiento": None, "Tipo": None,
            "Precio Modelo": None, "Precio Mercado": None, "Sigma": None, "Diferencia": None,
            "Estado": "Error", "Acción": f"No se encontró el precio del subyacente {activo}"
        })
        continue

    for vencimiento, strikes in vencimientos.items():
        for strike in strikes:
            for opt_type in option_types:
                try:
                    opcion = option_valuation(
                        call_or_put=opt_type,
                        k=strike,
                        type='european',
                        expiry=vencimiento,
                        underlying=activo,
                        s0=s0_price
                    )
                    results.append(opcion.get_arbitration(eps=0.1))
                    print(f" terminado: {activo} {opt_type} K={strike} Vto={vencimiento}")
                    print(f"  Precio mercado: {opcion.option_market_price}, Precio modelo: {opcion.option_model_price}, Sigma: {opcion.sigma}")
                except Exception as e:
                    results.append({
                        "Activo": activo, "Strike": strike, "Vencimiento": vencimiento,
                        "Tipo": opt_type, "Precio Modelo": None, "Precio Mercado": None,
                        "Sigma": None, "Diferencia": None, "Estado": "Error",
                        "Acción": f"Falló la valoración: {e}"
                    })


df = pd.DataFrame(results)

df.to_csv('resumen_arbitraje.csv', index=False)

print("\n--- ¡Análisis completado! Los resultados se guardaron en 'resumen_arbitraje.csv' ---")
print("\n--- RESUMEN DE VALORACIÓN DE CONTRATOS ---")
print(df.to_string())


 