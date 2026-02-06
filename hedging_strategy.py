import numpy as np
from datetime import datetime, date
from math import exp, sqrt, isfinite, log, nan
from scipy.stats import norm
import pandas as pd
from IBKR import get_stock_close_ib, get_option_close_ib
from scipy.stats import norm


# ==============================================================================
# FUNCIONES AUXILIARES PARA OBTENER PRECIOS DE MERCADO (MOCKS)
# ==============================================================================
# def get_stock_close_ib(symbol):
#     print(f"MOCK: Obteniendo precio para {symbol}")
#     prices = {'USO': 75.0, 'GLD': 340.0, 'SLV': 39.0, 'AAPL': 150.0}
#     return prices.get(symbol, 100.0)

# def get_option_close_ib(symbol, expiry_yyyy_mm_dd, strike, call_or_put):
#     # Simular un precio de mercado (ej. 3% del strike + extra)
#     print(f"MOCK: Obteniendo precio para {symbol} {call_or_put} K={strike} Vto={expiry_yyyy_mm_dd}")
#     price = strike * 0.03 + (0.5 if call_or_put == 'call' else 0.7)
#     return price



def days_to_expiry(expiry):
    """Calcula los días hasta el vencimiento."""
    if isinstance(expiry, int) or expiry == 0:
        return 3
    d = datetime.strptime(expiry, "%Y-%m-%d").date()
    return max((d - date.today()).days, 1)

def get_underlying_market_price(underlying):
    try:
        return get_stock_close_ib(underlying)
    except Exception as e:
        print(f"Error al obtener precio de subyacente {underlying}: {e}")
        return nan
    


# ==============================================================================
# CLASE: VALORACIÓN DE OPCIÓN (igual que antes)
# ==============================================================================

class option_valuation:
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
        self.sigma = None

        self.option_market_price = self.get_option_market_price()

        if isfinite(self.option_market_price):
            self.sigma = self._get_sigma_implied_bs()
        else:
            print(f"Error: No se encontró precio de mercado para {self.underlying} {self.k} {self.call_or_put}")

    def _calculate_model_price_bs(self, sigma):
        if sigma <= 0 or self.T_years <= 0:
            return 0.0

        d1 = (log(self.s0 / self.k) + (self.r_annual + 0.5 * sigma**2) * self.T_years) / (sigma * sqrt(self.T_years))
        d2 = d1 - sigma * sqrt(self.T_years)

        if self.call_or_put == 'call':
            price = (self.s0 * norm.cdf(d1)) - (self.k * exp(-self.r_annual * self.T_years) * norm.cdf(d2))
        else:
            price = (self.k * exp(-self.r_annual * self.T_years) * norm.cdf(-d2)) - (self.s0 * norm.cdf(-d1))
        return price

    def _get_sigma_implied_bs(self, tol=1e-5, max_iter=100):
        target = self.option_market_price
        lo, hi = 1e-6, 3.0

        def price_with_sigma(sig):
            return self._calculate_model_price_bs(sig)

        f_lo = price_with_sigma(lo) - target
        f_hi = price_with_sigma(hi) - target

        expands = 0
        while (not isfinite(f_lo) or not isfinite(f_hi) or f_lo * f_hi > 0) and expands < 12:
            hi *= 2.0
            f_hi = price_with_sigma(hi) - target
            expands += 1

        if not isfinite(f_lo) or not isfinite(f_hi) or f_lo * f_hi > 0:
            grid = np.geomspace(1e-4, 3.0, 40)
            best_sig, best_err = None, float("inf")
            for sig in grid:
                px = price_with_sigma(sig)
                if isfinite(px):
                    err = abs(px - target)
                    if err < best_err:
                        best_err, best_sig = err, sig
            return best_sig if best_sig is not None else nan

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

    def get_option_market_price(self):
            """
            FIX: Este método faltaba en tu clase.
            Obtiene el precio de mercado de la opción (wrapper de IBKR).
            """
            try:
                return float(get_option_close_ib(
                    symbol=self.underlying,
                    expiry_yyyy_mm_dd=str(self.expiry),
                    strike=self.k,
                    call_or_put=self.call_or_put
                ))
            except Exception as e:
                print(f"Error al obtener precio IBKR: {e}")
                return nan

    def calculate_greeks(self):
        if self.sigma is None or not isfinite(self.sigma) or self.T_years <= 1e-6:
            return {'delta': nan, 'vega': nan, 'theta': nan, 'gamma': nan}

        S = self.s0
        K = self.k
        r = self.r_annual
        T = self.T_years
        sigma = self.sigma

        d1 = (log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

        if self.call_or_put == 'call':
            delta = norm.cdf(d1)
            theta = (- (S * norm.pdf(d1) * sigma) / (2 * sqrt(T)) - r * K * exp(-r * T) * norm.cdf(d2)) / 365.0
        else:
            delta = norm.cdf(d1) - 1
            theta = (- (S * norm.pdf(d1) * sigma) / (2 * sqrt(T)) + r * K * exp(-r * T) * norm.cdf(-d2)) / 365.0

        vega = (S * norm.pdf(d1) * sqrt(T)) / 100.0
        gamma = norm.pdf(d1) / (S * sigma * sqrt(T))

        return {'delta': delta, 'vega': vega, 'theta': theta, 'gamma': gamma}



# ==============================================================================
# NUEVA CLASE: ESTRATEGIA DE COBERTURA DE PORTAFOLIO CON OPCIONES
# ==============================================================================

class portfolio_hedging_strategy:
    """
    Toma un portafolio de activos subyacentes y encuentra una estrategia
    de cobertura con opciones para neutralizar el riesgo Delta.
    """
    
    def __init__(self, portfolio_positions, available_options_config):
        """
            portfolio_positions (dict): {underlying: cantidad_acciones}
                Ej: {'USO': 1000, 'GLD': -500, 'SLV': 2000}

            available_options_config (dict): Configuración de opciones disponibles
                Ej: {
                    'USO': {'expiries': ['2025-10-17', '2025-10-31'], 'strikes': [70, 75, 80]},
                    'GLD': {'expiries': ['2025-10-17'], 'strikes': [330, 340, 350]}
                }
        """
        self.portfolio_positions = portfolio_positions
        self.available_options_config = available_options_config
        
    def calculate_portfolio_metrics(self):
        """Calcula Delta total y valor del portafolio de acciones."""
        print("\n" + "="*70)
        print(" ANÁLISIS DEL PORTAFOLIO ORIGINAL")
        print("="*70)
        
        self.portfolio_delta = 0.0
        self.portfolio_value = 0.0
        
        portfolio_data = []
        
        for underlying, shares in self.portfolio_positions.items():
            price = get_underlying_market_price(underlying)
            
            if not isfinite(price):
                print(f"⚠️  Error: No se pudo obtener precio para {underlying}")
                continue
            
            # Delta de acciones = cantidad de acciones (Delta de 1 acción = 1)
            delta_contribution = shares
            position_value = shares * price
            
            self.portfolio_delta += delta_contribution
            self.portfolio_value += position_value
            
            portfolio_data.append({
                'Activo': underlying,
                'Cantidad': shares,
                'Precio': price,
                'Valor Posición': position_value,
                'Delta': delta_contribution
            })
        
        # Mostrar tabla del portafolio
        self.portfolio_metrics_df = pd.DataFrame(portfolio_data)
        
        df_summary = self.portfolio_metrics_df.copy()
        print("\n📊 Composición del Portafolio:")
        print(df_summary.to_string(index=False))

        return True


        
    def build_option_catalog(self):
        """
        Construye un catálogo de opciones DISPONIBLES,
        organizado como un diccionario por activo.
        """
        print("\n" + "="*70)
        print(" CONSTRUYENDO CATÁLOGO DE OPCIONES DISPONIBLES")
        print("="*70)
        
        self.option_catalog = {} 
        
        for _, row in self.portfolio_metrics_df.iterrows():
            underlying = row['Activo']
            s0 = row['Precio']
            
            if underlying not in self.available_options_config:
                print(f"⚠️  No hay opciones configuradas para {underlying}")
                continue
                
            datos_activo = self.available_options_config[underlying] # Obtenemos los datos de las opciones para este activo: {'expiries': [..], 'strikes': [..]} 
            print(f"\n🔍 Analizando opciones de {underlying}")
            
            self.option_catalog[underlying] = []
            
            for expiry in datos_activo.get('expiries', []): # Es agarrar la lista de expiraciones pero en caso de que no exista que no tire error
                for strike in datos_activo.get('strikes', []):
                    for opt_type in ['call', 'put']:
                        try:
                            option = option_valuation(
                                call_or_put=opt_type, k=strike, expiry=expiry,
                                underlying=underlying, s0=s0
                            )
                            
                            # Si la opción es válida (tiene IV y greeks)
                            if option.sigma is not None and np.isfinite(option.sigma):
                                greeks = option.calculate_greeks()
                                delta = greeks.get('delta', nan)
                                
                                if isfinite(delta) and delta != 0:
                                    # SIMPLIFICACIÓN: Añadir al dict
                                    self.option_catalog[underlying].append({
                                        'option_obj': option,
                                        'type': opt_type,
                                        'strike': strike,
                                        'expiry': expiry,
                                        'price': option.option_market_price,
                                        'delta': delta * 100,
                                        'gamma': greeks.get('gamma', nan),
                                        'vega': greeks.get('vega', nan),
                                        'theta': greeks.get('theta', nan),
                                        'iv': option.sigma,
                                        'moneyness': (s0 / strike) - 1
                                    })
                                    
                        except Exception as e:
                            print(f"   ❌ Error en {underlying} {opt_type} K={strike}: {e}")
                
    def find_optimal_hedge(self):
        """
        Encuentra la estrategia de cobertura óptima activo por activo.
        Selecciona la opción con el menor costo por unidad de delta.
        """

        print("\n" + "="*70)
        print(" DISEÑANDO ESTRATEGIA DE COBERTURA (ACTIVO POR ACTIVO)")
        print("="*70)
        
        self.hedge_strategy = []
        self.hedge_cost = 0.0

        # Iterar por cada activo en nuestro portafolio de acciones
        for _, row in self.portfolio_metrics_df.iterrows():
            underlying = row['Activo']
            stock_delta = row['Delta']
            target_delta = -stock_delta
            
            print(f"\n--- Activo: {underlying} ---")
            print(f"  Delta de Acciones: {stock_delta:,.0f}  (Objetivo: {target_delta:,.0f})")

            candidate_options = self.option_catalog.get(underlying, []) # Lista de listas de datos de opciones disponibles para este activo
            
            # 2. Elegir tipo de opción (Calls para cubrir Short, Puts para cubrir Long)
            if stock_delta > 0: # Long -> Puts
                hedge_type = 'put'
            elif stock_delta < 0: # Short -> Calls
                hedge_type = 'call'
            else:
                print("  Delta 0, no requiere cobertura.")
                continue

            valid_options = []
            for opt in candidate_options:
                if opt['type'] == hedge_type:
                    valid_options.append(opt)
                            
            if not valid_options:
                print(f"  ❌ No se encontraron opciones {hedge_type} válidas para {underlying}")
                continue
            
            best_option = min(valid_options, key=lambda x: x['price'] / abs(x['delta']))
            
            print(f"  Opción seleccionada (mejor costo/delta): {best_option['type'].upper()} K={best_option['strike']} Vto={best_option['expiry']}")

            delta_best_option = best_option['delta']
            required_contracts = round(target_delta / delta_best_option)
            

            delta_contribution = required_contracts * delta_best_option

            cost = required_contracts * best_option['price'] * 100  # Multiplicador del contrato, asumiendo 100 acciones por contrato
            residual_delta_asset = stock_delta + delta_contribution
            
            self.hedge_cost += cost
            
            self.hedge_strategy.append({
                'underlying': underlying,
                'type': best_option['type'].upper(),
                'strike': best_option['strike'],
                'expiry': best_option['expiry'],
                'contracts': required_contracts,
                'delta': delta_best_option,
                'delta_total': delta_contribution,
                'price_per_contract': best_option['price'],
                'cost_total': cost,
                'gamma': best_option['gamma'],      
                'vega': best_option['vega'],        
                'theta': best_option['theta'],    
                'iv': best_option['iv'],            
                })
            
            print(f"  Contratos: {required_contracts}")
            print(f"  Delta Cubierto: {delta_contribution:,.0f}")
            print(f"  Delta Residual ({underlying}): {residual_delta_asset:,.0f}")
    
    def display_hedge_strategy(self):
        """Muestra la estrategia de cobertura recomendada."""
        print("\n" + "="*70)
        print(" ESTRATEGIA DE COBERTURA RECOMENDADA")
        print("="*70)
        
        if not self.hedge_strategy:
            print("\n❌ No se pudo generar una estrategia de cobertura")
            return
        
        # Crear DataFrame para mostrar la estrategia
        df_data = []
        for h in self.hedge_strategy:
            df_data.append({
                'Activo': h['underlying'],
                'Operación': f"Comprar {h['contracts']} {h['type']}",
                'Strike': f"${h['strike']:.2f}",
                'Vencimiento': h['expiry'],
                'Delta Total': f"{h['delta_total']:,.0f}",
                'Costo Total': f"${h['cost_total']:,.0f}"
            })
        
        print("\n📝 Posiciones de Opciones Recomendadas:")
        print(pd.DataFrame(df_data).to_string(index=False))
        
        # Calcular greeks totales
        total_theta = sum(h['theta'] * h['contracts'] * 100 for h in self.hedge_strategy)
        total_vega = sum(h['vega'] * h['contracts'] * 100 for h in self.hedge_strategy)
        total_gamma = sum(h['gamma'] * h['contracts'] * 100 for h in self.hedge_strategy)

        print("\n" + "-"*70)
        print(" RESUMEN DE COBERTURA")
        print("-"*70)
        print(f"💰 Costo Total de Cobertura: ${self.hedge_cost:,.2f}")
        if self.portfolio_value > 0:
            cost_pct = (self.hedge_cost / self.portfolio_value) * 100
            print(f"📊 Costo como % del Portafolio: {cost_pct:.2f}%")
                
        print(f"\n⚠️  Exposiciones Secundarias (Trade-offs):")
        print(f"   Theta (decay diario): ${total_theta:,.2f} (Costo por mantener la cobertura)")
        print(f"   Vega (sensibilidad vol): ${total_vega:,.2f}")
        print(f"   Gamma (riesgo de rebalanceo): {total_gamma:,.2f}")
        
    def execute_full_analysis(self):
        """Ejecuta el análisis completo de cobertura."""
        if not self.calculate_portfolio_metrics():
            print("Abortando: No se pudo calcular las métricas del portafolio.")
            return
        
        self.build_option_catalog()
        self.find_optimal_hedge()
        self.display_hedge_strategy()


# ==============================================================================
# EJEMPLO DE USO
# ==============================================================================


#ACTIVOS A CUBRIR
my_portfolio = {
    'DBC': 2000,
    'GLD': 215,
    'PDBC': 1700,
    'SLV': 1500,
    'USO': 2000
}

#OPCIONES DISPONIBLES PARA LA COBERTURA
opciones_filtradas = {
    'USO': {
        # Fechas válidas: 
        'expiries': ['2025-11-12', '2025-11-28', '2025-12-19'],
        # Strikes: Combinación única y ordenada de los strikes de esas 3 fechas.
        'strikes': [70, 71, 72, 73]
    },
    'GLD': {
        # Fechas válidas: 
        'expiries': [ '2025-11-28', '2025-12-19', '2025-12-31'],
        # Strikes: Combinación única y ordenada de los strikes de esas 3 fechas.
        'strikes': [361,362,363, 364, 365]
    },
    'DBC': {
        # Fechas válidas: 
        'expiries': ['2025-11-21', '2025-12-19'],
        # Strikes: Combinación única y ordenada de los strikes de esas 2 fechas.
        'strikes': [21,22,23, 24, 25]
    },
    'SLV': {
        # Fechas válidas: 
        'expiries': ['2025-11-03', '2025-11-28', '2025-12-19'],
        # Strikes: Combinación única y ordenada de los strikes de esas 3 fechas.
        'strikes': [42, 42.5, 43, 43.5, 44]
    },
    'PDBC': {
        # Fechas válidas: 
        'expiries': ['2025-11-21', '2025-12-19', '2026-03-20'],
        # Strikes: Combinación única y ordenada de los strikes de esas 3 fechas.
        'strikes': [13, 14, 15, 16, 17]
    }
}

hedger = portfolio_hedging_strategy(
    portfolio_positions=my_portfolio,
    available_options_config=opciones_filtradas
)

hedger.execute_full_analysis()



 