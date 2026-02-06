import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.linalg import cholesky
import yfinance as yf

# ==============================================================================
# 1. CONFIGURACIÓN Y DATOS (REALES CON YFINANCE)
# ==============================================================================

def get_real_market_data(tickers, history_years=1):
    print(f"--- Descargando datos reales de Yahoo Finance para: {tickers} ---")
    yf_tickers = [t + '-USD' if t in ['BTC', 'ETH'] else t for t in tickers]
    start_date = (pd.Timestamp.now() - pd.DateOffset(years=history_years)).strftime('%Y-%m-%d')
    data = yf.download(yf_tickers, start=start_date)['Close']
    
    if len(tickers) == 1:
        data = pd.DataFrame(data)
        data.columns = tickers
    
    data.columns = [c.replace('-USD', '') for c in data.columns]
    last_prices = data.ffill().iloc[-1]
    S0 = last_prices.to_dict()
    
    log_returns = np.log(data / data.shift(1)).dropna()
    vols = (log_returns.std() * np.sqrt(252)).to_dict()
    corr_matrix_df = log_returns.corr()
    corr_matrix_df = corr_matrix_df.reindex(index=tickers, columns=tickers)
    
    return S0, vols, corr_matrix_df.values

# ==============================================================================
# 2. MOTOR DE SIMULACIÓN (GBM MULTIVARIADO)
# ==============================================================================

def simulate_market(S0, vols, corr_matrix, horizon_years=1.0, n_sims=5000):
    """ Proyecta precios finales (Un solo salto gigante). """
    tickers = list(S0.keys())
    n_assets = len(tickers)
    dt = horizon_years
    
    try:
        L = np.linalg.cholesky(corr_matrix)
    except np.linalg.LinAlgError:
        L = np.eye(n_assets)

    Z_uncorr = np.random.normal(0, 1, (n_sims, n_assets))
    Z_corr = Z_uncorr @ L.T
    
    mu_drift = 0.08 
    final_prices = {}
    
    for i, ticker in enumerate(tickers):
        sigma = vols[ticker]
        Z = Z_corr[:, i]
        price_start = S0[ticker]
        drift = (mu_drift - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt) * Z
        final_prices[ticker] = price_start * np.exp(drift + diffusion)
        
    return final_prices

def simulate_full_paths(S0, vols, corr_matrix, horizon_years=1.0, n_sims=100):
    """ 
    BONUS: Simula el CAMINO COMPLETO (día a día) para graficar líneas.
    Usa menos simulaciones (n_sims=100) para que el gráfico no sea una mancha.
    """
    tickers = list(S0.keys())
    n_assets = len(tickers)
    n_steps = int(horizon_years * 252)
    dt = horizon_years / n_steps
    
    try:
        L = np.linalg.cholesky(corr_matrix)
    except np.linalg.LinAlgError:
        L = np.eye(n_assets)

    # Estructura de datos: Dict de arrays (n_sims, n_steps+1)
    paths = {t: np.zeros((n_sims, n_steps + 1)) for t in tickers}
    
    # Inicializar en t=0
    for t in tickers:
        paths[t][:, 0] = S0[t]
        
    mu_drift = 0.08

    # Bucle temporal (Euler-Maruyama Vectorizado)
    for t in range(1, n_steps + 1):
        Z_uncorr = np.random.normal(0, 1, (n_sims, n_assets))
        Z_corr = Z_uncorr @ L.T
        
        for i, ticker in enumerate(tickers):
            sigma = vols[ticker]
            price_prev = paths[ticker][:, t-1]
            Z = Z_corr[:, i]
            
            # GBM Paso a paso
            drift = (mu_drift - 0.5 * sigma**2) * dt
            diffusion = sigma * np.sqrt(dt) * Z
            paths[ticker][:, t] = price_prev * np.exp(drift + diffusion)
            
    return paths

# ==============================================================================
# 3. VISUALIZACIÓN PROFESIONAL
# ==============================================================================

def plot_projections(final_prices, S0, horizon):
    # ... (Tu función original de histogramas, sin cambios) ...
    tickers = list(final_prices.keys())
    n = len(tickers)
    cols = 3
    rows = (n // cols) + (1 if n % cols > 0 else 0)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    
    print(f"\n{'TICKER':<8} {'PRECIO HOY':>12} {'ESPERADO (1Y)':>16} {'CASO BAJISTA':>16} {'VOLATILIDAD':>14}")
    print("-" * 70)

    for i, ticker in enumerate(tickers):
        ax = axes[i]
        sim_data = final_prices[ticker]
        current_price = S0[ticker]
        mean_price = np.mean(sim_data)
        bear_price = np.percentile(sim_data, 5)
        vol_change = (np.std(sim_data) / mean_price)
        
        print(f"{ticker:<8} ${current_price:>11,.2f} ${mean_price:>15,.2f} ${bear_price:>15,.2f} {vol_change:>13.1%}")

        sns.histplot(sim_data, ax=ax, kde=True, color='skyblue', stat='density', alpha=0.6)
        ax.axvline(current_price, color='black', linestyle='--', linewidth=2, label='Hoy')
        ax.axvline(mean_price, color='green', linestyle='-', linewidth=2, label='Media')
        ax.axvline(bear_price, color='red', linestyle=':', linewidth=2, label='Bear (5%)')
        ax.set_title(f"{ticker} - Distribución Final (1 Año)", fontweight='bold')
        ax.set_xlabel("Precio (USD)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    for j in range(i + 1, len(axes)): fig.delaxes(axes[j])
    plt.tight_layout()
    plt.show()

def plot_paths_sample(paths_dict, horizon):
    """
    BONUS CHART: Muestra 100 caminos posibles con COLORES según el precio final.
    Violeta/Azul = Precio bajo | Amarillo/Verde = Precio alto
    """
    # Import necesario para los colores
    import matplotlib.cm as cm
    
    tickers = list(paths_dict.keys())
    n = len(tickers)
    cols = 3
    rows = (n // cols) + (1 if n % cols > 0 else 0)
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    
    # Eje de tiempo
    n_steps = paths_dict[tickers[0]].shape[1]
    time_axis = np.linspace(0, horizon, n_steps)

    for i, ticker in enumerate(tickers):
        ax = axes[i]
        # Matriz de datos (n_sims, pasos)
        data_matrix = paths_dict[ticker]
        n_sims_plot = data_matrix.shape[0]
        
        # --- LÓGICA DE COLORES ---
        # 1. Tomamos los precios del último día para definir el color
        final_prices = data_matrix[:, -1]
        
        # 2. Normalizamos entre el min y max de este activo específico
        norm = plt.Normalize(final_prices.min(), final_prices.max())
        
        # 3. Generamos los colores usando el mapa 'viridis' (Violeta->Amarillo)
        colors = cm.viridis(norm(final_prices))

        # 4. Graficar línea por línea (para darle su propio color)
        for j in range(n_sims_plot):
            ax.plot(time_axis, data_matrix[j, :], lw=1, alpha=0.5, color=colors[j])
        
        # Resaltar la media con línea negra punteada para contraste
        mean_path = np.mean(data_matrix, axis=0)
        ax.plot(time_axis, mean_path, lw=2, color='black', linestyle='--', label='Tendencia Media')
        
        # Estética
        ax.set_title(f"{ticker} - Trayectorias (Mapa de Calor)", fontweight='bold')
        ax.set_xlabel("Años")
        ax.set_ylabel("Precio (USD)")
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper left', fontsize=8)

    # Limpiar ejes vacíos
    for j in range(i + 1, len(axes)): 
        fig.delaxes(axes[j])
        
    plt.suptitle(f"Evolución Estocástica Correlacionada (Muestra 100 caminos)", y=1.02, fontsize=16)
    plt.tight_layout()
    plt.show()

    

# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    print("--- INICIANDO SIMULACIÓN DE SUBYACENTES (DATOS REALES) ---")
    
    my_tickers = ['DBC', 'GLD', 'PDBC', 'SLV', 'UNG', 'USO']
    
    # 1. Data
    S0, vols, corr_matrix = get_real_market_data(my_tickers)
    HORIZONTE = 1.0 
    
    # 2. Simulación Masiva (Para Histograma y Estadística robusta)
    print("--- Calculando 5000 escenarios finales... ---")
    resultados_finales = simulate_market(S0, vols, corr_matrix, HORIZONTE, n_sims=5000)
    plot_projections(resultados_finales, S0, HORIZONTE)
    
    # 3. Simulación de Caminos (BONUS: Para ver la evolución visual)
    print("--- Generando gráfico de trayectorias (Bonus)... ---")
    resultados_caminos = simulate_full_paths(S0, vols, corr_matrix, HORIZONTE, n_sims=100)
    plot_paths_sample(resultados_caminos, HORIZONTE)


