 from IBKR import get_stock_close_ib, get_option_close_ib
import numpy as np
from datetime import datetime, date
from math import log, sqrt, exp, isfinite, nan
from scipy.stats import norm




def days_to_expiry(expiry):
    """Calcula los días hasta el vencimiento."""
    if isinstance(expiry, int) or expiry == 0:
        return 3
    d = datetime.strptime(expiry, "%Y-%m-%d").date()
    return max((d - date.today()).days, 1)


# ==============================================================================
# OPTION VALUATION ENGINE
# ==============================================================================

class option_valuation:
    """Motor de valoración de opciones usando Black-Scholes."""
    
    def __init__(self, call_or_put, k, expiry, underlying, s0, r=0.04):
        self.call_or_put = str(call_or_put).lower()
        self.k = float(k)
        self.expiry = expiry
        self.underlying = str(underlying).upper()
        self.s0 = float(s0)
        self.r_annual = r

        self.n_days = days_to_expiry(self.expiry)
        self.T_years = self.n_days / 365.0
        
        self.option_market_price = None
        self.sigma = None  # Volatilidad Implícita

        self.option_market_price = self.get_option_close_ib(
                symbol=self.underlying,
                expiry_yyyy_mm_dd=str(self.expiry),
                strike=self.k,
                call_or_put=self.call_or_put )

        if isfinite(self.option_market_price) and self.option_market_price > 0.001:
            self.sigma = self._get_sigma_implied_bs()
        else:
            self.sigma = nan

    def _calculate_model_price_bs(self, sigma):
        sigma = max(sigma, 1e-6)
        
        if self.T_years <= 1e-6:
            return max(self.s0 - self.k, 0.0) if self.call_or_put == 'call' else max(self.k - self.s0, 0.0)

        try:
            d1 = (log(self.s0 / self.k) + (self.r_annual + 0.5 * sigma**2) * self.T_years) / (sigma * sqrt(self.T_years))
            d2 = d1 - sigma * sqrt(self.T_years)
        except (ValueError, ZeroDivisionError):
            return 0.0

        if self.call_or_put == 'call':
            price = (self.s0 * norm.cdf(d1)) - (self.k * exp(-self.r_annual * self.T_years) * norm.cdf(d2))
        else:
            price = (self.k * exp(-self.r_annual * self.T_years) * norm.cdf(-d2)) - (self.s0 * norm.cdf(-d1))
        return max(price, 0.0)

    def _get_sigma_implied_bs(self, tol=1e-5, max_iter=100):
        target = self.option_market_price
        lo, hi = 1e-6, 5.0

        def price_with_sigma(sig):
            return self._calculate_model_price_bs(sig)

        try:
            f_lo = price_with_sigma(lo) - target
            f_hi = price_with_sigma(hi) - target
        except (ValueError, OverflowError):
            return nan

        expands = 0
        while (not isfinite(f_lo) or not isfinite(f_hi) or f_lo * f_hi > 0) and expands < 12:
            hi *= 1.5
            try:
                f_hi = price_with_sigma(hi) - target
            except (ValueError, OverflowError):
                f_hi = np.inf
            expands += 1

        if not isfinite(f_lo) or not isfinite(f_hi) or f_lo * f_hi > 0:
            return nan

        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            if (hi - lo) < tol:
                return float(mid)
            
            try:
                f_mid = price_with_sigma(mid) - target
            except (ValueError, OverflowError):
                f_mid = np.inf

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


    def calculate_greeks(self):
        if self.sigma is None or not isfinite(self.sigma) or self.T_years <= 1e-6:
            return {'delta': nan, 'vega': nan, 'theta': nan, 'gamma': nan}

        S = self.s0
        K = self.k
        r = self.r_annual
        T = self.T_years
        sigma = self.sigma

        try:
            d1 = (log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
            d2 = d1 - sigma * sqrt(T)
            pdf_d1 = norm.pdf(d1)
        except (ValueError, ZeroDivisionError):
            return {'delta': nan, 'vega': nan, 'theta': nan, 'gamma': nan}

        if self.call_or_put == 'call':
            delta = norm.cdf(d1)
            theta = (- (S * pdf_d1 * sigma) / (2 * sqrt(T)) - r * K * exp(-r * T) * norm.cdf(d2)) / 365.0
        else:
            delta = norm.cdf(d1) - 1
            theta = (- (S * pdf_d1 * sigma) / (2 * sqrt(T)) + r * K * exp(-r * T) * norm.cdf(-d2)) / 365.0

        vega = (S * pdf_d1 * sqrt(T)) / 100.0
        gamma = pdf_d1 / (S * sigma * sqrt(T))

        return {'delta': delta, 'vega': vega, 'theta': theta, 'gamma': gamma}



ACTIVO   = "GLD"                 # o el que quieras
S0       = get_stock_close_ib(ACTIVO)
EXPIRIES = ["2025-11-28","2025-12-19","2025-12-31"]
STRIKES  = [360,365,370,375,380,385,390,395,400,405,410,415,420]




#Chequear API con IBKR
a = get_stock_close_ib(ACTIVO)
b = get_option_close_ib(ACTIVO, "2025-12-19", 400, "call")
print(f"S0 de {ACTIVO}: {a}")
print(f"Precio de opción call {ACTIVO} 2025-12-19 strike 400: {b}")

