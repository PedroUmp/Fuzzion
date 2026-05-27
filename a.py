import tkinter as tk
from tkinter import ttk
import numpy as np
import requests
import threading
from datetime import datetime
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────
#  BINANCE API E DADOS
# ─────────────────────────────────────────────

BINANCE_URL = "https://api.binance.com/api/v3/klines"
PAIRS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "DOTUSDT", "LINKUSDT", "LTCUSDT"]
INTERVALS = ["1h", "4h", "1d"]

def fetch_candles(symbol: str, interval: str = "1h", limit: int = 200):
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(BINANCE_URL, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    dates   = [datetime.fromtimestamp(int(c[0]) / 1000) for c in data]
    opens   = np.array([float(c[1]) for c in data])
    highs   = np.array([float(c[2]) for c in data])
    lows    = np.array([float(c[3]) for c in data])
    closes  = np.array([float(c[4]) for c in data])
    volumes = np.array([float(c[5]) for c in data])
    return dates, opens, highs, lows, closes, volumes

# ─────────────────────────────────────────────
#  INDICADORES TÉCNICOS
# ─────────────────────────────────────────────

def calc_rsi(closes, period=14):
    if len(closes) <= period: return np.full_like(closes, 50.0)
    deltas = np.diff(closes)
    gains  = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    rsi_series = np.zeros_like(closes)
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    
    if avg_loss == 0: rsi_series[period] = 100.0
    else: rsi_series[period] = 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss)))

    for i in range(period + 1, len(closes)):
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period
        if avg_loss == 0: rsi_series[i] = 100.0
        else: rsi_series[i] = 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss)))
        
    rsi_series[:period] = rsi_series[period]
    return rsi_series

def calc_sma(series, period):
    sma = np.zeros_like(series)
    for i in range(len(series)):
        if i < period - 1: sma[i] = series[i]
        else: sma[i] = np.mean(series[i - period + 1:i + 1])
    return sma

def calc_donchian(highs, lows, period=20):
    upper, lower = np.zeros_like(highs), np.zeros_like(lows)
    for i in range(len(highs)):
        if i < period - 1:
            upper[i], lower[i] = highs[i], lows[i]
        else:
            upper[i] = np.max(highs[i - period + 1:i + 1])
            lower[i] = np.min(lows[i - period + 1:i + 1])
    return upper, lower

def ema(series, span):
    k = 2 / (span + 1)
    result = np.zeros_like(series)
    result[0] = series[0]
    for i in range(1, len(series)):
        result[i] = series[i] * k + result[i - 1] * (1 - k)
    return result

def calc_macd_signal_diff(closes, fast=12, slow=26, signal=9):
    ema_fast  = ema(closes, fast)
    ema_slow  = ema(closes, slow)
    macd_line = ema_fast - ema_slow
    sig_line  = ema(macd_line, signal)
    diff      = macd_line[-1] - sig_line[-1]
    scale = np.std(closes) * 0.03
    if scale == 0: return 0.0
    return float(np.clip(diff / scale, -10, 10))

def calc_volume_ratio(volumes, period=20):
    avg = np.mean(volumes[-period - 1:-1])
    if avg == 0: return 1.0
    return float(np.clip(volumes[-1] / avg, 0, 3))

def compute_indicators(symbol, interval):
    dates, opens, highs, lows, closes, volumes = fetch_candles(symbol, interval, limit=200)
    rsi_6, rsi_12, rsi_24 = calc_rsi(closes, 6), calc_rsi(closes, 12), calc_rsi(closes, 24)
    sma_7, sma_14, sma_28 = calc_sma(closes, 7), calc_sma(closes, 14), calc_sma(closes, 28)
    donchian_up, donchian_low = calc_donchian(highs, lows, 20)
    rsi_fuzzy_base = calc_rsi(closes, 14)[-1]
    macd_diff = calc_macd_signal_diff(closes)
    vol_ratio = calc_volume_ratio(volumes)
    return (rsi_fuzzy_base, macd_diff, vol_ratio, dates, opens, highs, lows, closes, 
            rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, donchian_up, donchian_low)

# ─────────────────────────────────────────────
#  MOTOR FUZZY (COM HIERARQUIA AGREGADA)
# ─────────────────────────────────────────────

def trimf(x, a, b, c):
    y = np.zeros_like(x)
    mask = (x >= a) & (x <= b)
    if b != a: y[mask] = (x[mask] - a) / (b - a)
    mask = (x > b) & (x <= c)
    if c != b: y[mask] = (c - x[mask]) / (c - b)
    return y

def trapmf(x, a, b, c, d):
    y = np.zeros_like(x)
    mask = (x >= a) & (x < b)
    if b != a: y[mask] = (x[mask] - a) / (b - a)
    mask = (x >= b) & (x <= c)
    y[mask] = 1.0
    mask = (x > c) & (x <= d)
    if d != c: y[mask] = (d - x[mask]) / (d - c)
    return y

x_rsi   = np.linspace(0, 100, 500)
x_macd  = np.linspace(-10, 10, 500)
x_vol   = np.linspace(0, 3, 500)
x_trend = np.linspace(-100, 100, 1000)

rsi_sets  = {"Sobrevendido": trapmf(x_rsi, 0, 0, 30, 45), "Neutro": trimf (x_rsi, 35, 50, 65), "Sobrecomprado": trapmf(x_rsi, 55, 70, 100, 100)}
macd_sets = {"Negativo": trapmf(x_macd, -10, -10, -2, 0), "Neutro": trimf (x_macd, -1.5, 0, 1.5), "Positivo": trapmf(x_macd, 0, 2, 10, 10)}
vol_sets  = {"Baixo": trapmf(x_vol, 0, 0, 0.6, 0.9), "Normal": trimf (x_vol, 0.7, 1.0, 1.3), "Alto": trapmf(x_vol, 1.1, 1.5, 3, 3)}
trend_sets= {"Venda Forte": trapmf(x_trend, -100, -100, -65, -45), "Venda Fraca": trimf(x_trend, -55, -25, 0), "Neutro": trimf(x_trend, -10, 0, 10), "Compra Fraca": trimf(x_trend, 0, 25, 55), "Compra Forte": trapmf(x_trend, 45, 65, 100, 100)}

def fuzzify(value, universe, sets): return {name: float(mf[(np.abs(universe - value)).argmin()]) for name, mf in sets.items()}

def apply_rules(rsi_comp, trend_comp, vol_val):
    # O motor agora processa as entradas hierárquicas (RSI Múltiplo e Tendência MACD+SMA)
    r, m, v = fuzzify(rsi_comp, x_rsi, rsi_sets), fuzzify(trend_comp, x_macd, macd_sets), fuzzify(vol_val, x_vol, vol_sets)
    return [
        ("Compra Forte",  max(min(r["Sobrevendido"], m["Positivo"], v["Alto"]), min(r["Sobrevendido"], m["Positivo"], v["Normal"]))),
        ("Compra Fraca",  max(min(r["Sobrevendido"], m["Neutro"], v["Normal"]), min(r["Neutro"], m["Positivo"], v["Alto"]), min(r["Sobrevendido"], m["Positivo"], v["Baixo"]), min(r["Sobrecomprado"], m["Positivo"]))),
        ("Venda Forte",   max(min(r["Sobrecomprado"], m["Negativo"], v["Alto"]), min(r["Sobrecomprado"], m["Negativo"], v["Normal"]))),
        ("Venda Fraca",   max(min(r["Sobrecomprado"], m["Neutro"], v["Normal"]), min(r["Neutro"], m["Negativo"], v["Alto"]), min(r["Sobrecomprado"], m["Negativo"], v["Baixo"]), min(r["Sobrevendido"], m["Negativo"]))),
        ("Neutro",        max(min(r["Neutro"], m["Neutro"], v["Normal"]), min(r["Neutro"], m["Neutro"], v["Baixo"]))),
    ]

def defuzzify(rules):
    aggregated = np.zeros_like(x_trend)
    for (conjunto, grau) in rules:
        if grau > 0: aggregated = np.maximum(aggregated, np.minimum(trend_sets[conjunto], grau))
    if aggregated.sum() == 0: return 0.0, aggregated
    return float(np.sum(x_trend * aggregated) / np.sum(aggregated)), aggregated

def classify(score):
    if score > 60: return "Compra Forte", "#00b894" 
    if score > 20: return "Compra Fraca", "#55efc4"
    if score > -20:return "Neutro",       "#fdcb6e" 
    if score > -60:return "Venda Fraca",  "#ff7675"
    return                "Venda Forte",  "#d63031"

# ─────────────────────────────────────────────
#  INTERFACE PRO PLATFORM
# ─────────────────────────────────────────────

DARK_BG   = "#0b0e14"
CARD_BG   = "#151924"
BORDER    = "#2a2e39"
TEXT_PRI  = "#d1d4dc"
TEXT_SEC  = "#787b86"
ACCENT    = "#2962ff"
FONT_UI   = ("Segoe UI", 9)
FONT_BOLD = ("Segoe UI", 9, "bold")
FONT_HUGE = ("Segoe UI", 32, "bold")
FONT_MONO = ("Consolas", 9) # Adicione esta linha junto às outras definições de fonte

class FuzzyApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Crypto :3 — ")
        self.configure(bg=DARK_BG)
        self.geometry("1300x850") 
        self.minsize(1200, 800)

        self._is_dragging = False
        self._pan_start_x = None
        self._pan_start_y = None
        self._pan_start_xlim = None
        self._pan_start_ylim = None
        
        self._mpl_dates = np.array([])
        self._cache_data = None
        self._fibo_clicks = []
        
        self.show_sma7  = tk.BooleanVar(value=True)
        self.show_sma14 = tk.BooleanVar(value=True)
        self.show_sma28 = tk.BooleanVar(value=True)
        self.show_donch = tk.BooleanVar(value=False)
        self.show_fibo  = tk.BooleanVar(value=False)

        self._setup_styles()
        self._build_ui()
        self.after(100, self._fetch_and_analyze)

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=CARD_BG, background=CARD_BG, foreground=TEXT_PRI, bordercolor=BORDER, lightcolor=CARD_BG, darkcolor=CARD_BG, arrowcolor=TEXT_SEC, padding=4)
        style.map("TCombobox", fieldbackground=[('readonly', CARD_BG)], selectbackground=[('readonly', CARD_BG)], selectforeground=[('readonly', TEXT_PRI)])
        self.option_add("*TCombobox*Listbox.background", CARD_BG)
        self.option_add("*TCombobox*Listbox.foreground", TEXT_PRI)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.option_add("*TCombobox*Listbox.font", FONT_UI)

    def _format_pt_br(self, val):
        return f"{val:,.2f}".replace(",", "#").replace(".", ",").replace("#", ".")

    def _build_ui(self):
        hdr = tk.Frame(self, bg=DARK_BG)
        hdr.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(hdr, text="◈ Analisador de Crypto", font=("Segoe UI", 14, "bold"), bg=DARK_BG, fg=TEXT_PRI).pack(side="left")
        self.status_header = tk.Label(hdr, text="Conectado à Binance API", font=("Segoe UI", 9), bg=DARK_BG, fg="#00b894")
        self.status_header.pack(side="left", padx=16)
        
        tk.Label(hdr, text="SCROLL: Zoom X  |  ARRASTAR: Pan Livre  |  DUPLO-CLIQUE: Reset View", font=("Segoe UI", 9), bg=DARK_BG, fg=TEXT_SEC).pack(side="right", padx=16)

        body = tk.Frame(self, bg=DARK_BG)
        body.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._build_controls(body)
        self._build_charts(body)

    def _build_controls(self, parent):
        panel = tk.Frame(parent, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1)
        panel.pack(side="left", fill="y", padx=(0, 12))
        panel.pack_propagate(False)
        panel.config(width=250)

        # ── Controles ──
        tk.Label(panel, text="ATIVO", font=FONT_BOLD, bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12, pady=(16, 4))
        self.pair_var = tk.StringVar(value="BTCUSDT")
        self.cb_pair = ttk.Combobox(panel, textvariable=self.pair_var, values=PAIRS, state="readonly", font=FONT_UI)
        self.cb_pair.pack(fill="x", padx=12)
        self.cb_pair.bind("<<ComboboxSelected>>", self._fetch_and_analyze)

        tk.Label(panel, text="TEMPO GRÁFICO", font=FONT_BOLD, bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12, pady=(12, 4))
        self.interval_var = tk.StringVar(value="1h")
        self.cb_int = ttk.Combobox(panel, textvariable=self.interval_var, values=INTERVALS, state="readonly", font=FONT_UI)
        self.cb_int.pack(fill="x", padx=12)
        self.cb_int.bind("<<ComboboxSelected>>", self._fetch_and_analyze)

        tk.Frame(panel, bg=BORDER, height=1).pack(fill="x", padx=12, pady=16)

        # ── Swicthes Visuais ──
        tk.Label(panel, text="SOBREPOSIÇÕES VISUAIS", font=FONT_BOLD, bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12, pady=(0, 6))
        for text, var in [
            ("SMA 7 Rápida", self.show_sma7), 
            ("SMA 14 Média", self.show_sma14), 
            ("SMA 28 Lenta", self.show_sma28), 
            ("Canais Donchian", self.show_donch)
        ]:
            tk.Checkbutton(panel, text=text, variable=var, bg=CARD_BG, fg=TEXT_PRI, activebackground=CARD_BG, activeforeground=TEXT_PRI, selectcolor=DARK_BG, font=FONT_UI, command=self._replot_from_cache).pack(anchor="w", padx=12)

        tk.Checkbutton(panel, text="Ferramenta Fibonacci", variable=self.show_fibo, bg=CARD_BG, fg="#f1c40f", activebackground=CARD_BG, activeforeground="#f1c40f", selectcolor=DARK_BG, font=FONT_BOLD, command=self._toggle_fibo).pack(anchor="w", padx=12, pady=(8,0))

        tk.Frame(panel, bg=BORDER, height=1).pack(fill="x", padx=12, pady=16)

        # ── Entradas do Motor Hierárquico ──
        tk.Label(panel, text="ENTRADAS DO MOTOR", font=FONT_BOLD, bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12, pady=(0, 4))
        
        self.ind_labels = {}
        for name, unit in [("RSI Multi", "(Méd)"), ("Tendência", "(SMA+MACD)"), ("Vol Ratio", "(20p)")]:
            row = tk.Frame(panel, bg=CARD_BG)
            row.pack(fill="x", padx=12, pady=1)
            tk.Label(row, text=f"{name} {unit}", font=("Segoe UI", 8), bg=CARD_BG, fg=TEXT_SEC, width=17, anchor="w").pack(side="left")
            lbl = tk.Label(row, text="—", font=FONT_MONO, bg=CARD_BG, fg=ACCENT)
            lbl.pack(side="right")
            self.ind_labels[name] = lbl

        tk.Frame(panel, bg=BORDER, height=1).pack(fill="x", padx=12, pady=(12, 16))

        # ── Dados Brutos e Score ──
        tk.Label(panel, text="PREÇO ATUAL", font=FONT_BOLD, bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12)
        self.price_label = tk.Label(panel, text="—", font=("Segoe UI", 18, "bold"), bg=CARD_BG, fg=TEXT_PRI)
        self.price_label.pack(anchor="w", padx=12, pady=(0, 16))

        tk.Label(panel, text="SCORE FINAL", font=FONT_BOLD, bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12)
        self.score_label = tk.Label(panel, text="—", font=FONT_HUGE, bg=CARD_BG, fg=TEXT_PRI)
        self.score_label.pack(anchor="w", padx=12, pady=(2, 0))
        
        self.signal_label = tk.Label(panel, text="—", font=("Segoe UI", 14, "bold"), bg=CARD_BG, fg=TEXT_SEC)
        self.signal_label.pack(anchor="w", padx=12)

    def _toggle_fibo(self):
        self._fibo_clicks = []
        self._replot_from_cache()

    def _build_charts(self, parent):
        self.chart_frame = tk.Frame(parent, bg=DARK_BG)
        self.chart_frame.pack(side="left", fill="both", expand=True)
        
        self.ohlc_info_frame = tk.Frame(self.chart_frame, bg=DARK_BG)
        self.ohlc_info_frame.pack(side="top", fill="x", pady=(0, 5))
        
        self.ohlc_title_label = tk.Label(self.ohlc_info_frame, text="Gráfico Candles Dinâmico", font=FONT_BOLD, bg=DARK_BG, fg=TEXT_SEC)
        self.ohlc_title_label.pack(side="left", padx=5)
        
        self.ohlc_val_frame = tk.Frame(self.ohlc_info_frame, bg=DARK_BG)
        self.ohlc_val_frame.pack(side="right", padx=5)
        
        self.ohlc_labels = {}
        for lab in ["Abr", "Máx.", "Mín.", "Fch"]:
            tk.Label(self.ohlc_val_frame, text=lab + ":", font=FONT_UI, bg=DARK_BG, fg=TEXT_SEC).pack(side="left")
            vl = tk.Label(self.ohlc_val_frame, text="—", font=FONT_BOLD, bg=DARK_BG, fg="#00b894")
            vl.pack(side="left", padx=(2, 12))
            self.ohlc_labels[lab] = vl

        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(10, 8), facecolor=DARK_BG)
        
        gs = gridspec.GridSpec(4, 2, figure=self.fig, height_ratios=[2.0, 0.7, 0.9, 0.9], hspace=0.45, wspace=0.15)
        self.fig.subplots_adjust(left=0.04, right=0.97, top=0.96, bottom=0.05)
        
        self.ax_candles = self.fig.add_subplot(gs[0, :]) 
        self.ax_rsi     = self.fig.add_subplot(gs[1, :])  
        self.ax_macd    = self.fig.add_subplot(gs[2, 0])
        self.ax_vol     = self.fig.add_subplot(gs[2, 1])
        self.ax_out     = self.fig.add_subplot(gs[3, :]) 

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.canvas.mpl_connect("scroll_event", self._on_zoom)
        self.canvas.mpl_connect("button_press_event", self._on_pan_start)
        self.canvas.mpl_connect("button_release_event", self._on_pan_end)
        self.canvas.mpl_connect("motion_notify_event", self._on_pan_motion)
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.canvas.mpl_connect("axes_leave_event", self._on_hover_leave)

    def _adjust_y_limits_to_visible(self):
        if self._mpl_dates.size == 0: return
        xmin, xmax = self.ax_candles.get_xlim()
        visible_mask = (self._mpl_dates >= xmin) & (self._mpl_dates <= xmax)
        if np.any(visible_mask):
            l, h = self._lows[visible_mask], self._highs[visible_mask]
            min_price, max_price = np.min(l), np.max(h)
            rng = (max_price - min_price) or (min_price * 0.01)
            self.ax_candles.set_ylim(min_price - rng * 0.05, max_price + rng * 0.05)

    def _on_zoom(self, event):
        if event.inaxes != self.ax_candles: return
        base_scale = 1.15
        cur_xmin, cur_xmax = self.ax_candles.get_xlim()
        xdata = event.xdata if event.xdata else (cur_xmin + cur_xmax)/2
        scale = 1/base_scale if event.button == 'up' else base_scale if event.button == 'down' else 1
        
        new_xmin = xdata - (xdata - cur_xmin) * scale
        new_xmax = xdata + (cur_xmax - xdata) * scale
        
        self.ax_candles.set_xlim(new_xmin, new_xmax)
        self.ax_rsi.set_xlim(new_xmin, new_xmax)
        self._adjust_y_limits_to_visible()
        self._replot_from_cache()
        self.canvas.draw_idle()

    def _on_pan_start(self, event):
        if event.inaxes != self.ax_candles: return
        
        if event.dblclick:
            self._adjust_y_limits_to_visible()
            self._replot_from_cache()
            self.canvas.draw_idle()
            return
            
        if event.button == 1:
            if self.show_fibo.get() and len(self._fibo_clicks) < 2:
                idx = np.argmin(np.abs(self._mpl_dates - event.xdata))
                self._fibo_clicks.append(idx)
                self._replot_from_cache()
                return

            self._is_dragging = True
            self._pan_start_x = event.x
            self._pan_start_y = event.y
            self._pan_start_xlim = self.ax_candles.get_xlim()
            self._pan_start_ylim = self.ax_candles.get_ylim()

    def _on_pan_end(self, event):
        if self._is_dragging:
            self._is_dragging = False
            self._replot_from_cache()

    def _on_pan_motion(self, event):
        if not self._is_dragging or event.inaxes != self.ax_candles: return
        
        bbox = self.ax_candles.get_window_extent()
        dx_data = ((event.x - self._pan_start_x) / bbox.width) * (self._pan_start_xlim[1] - self._pan_start_xlim[0])
        dy_data = ((event.y - self._pan_start_y) / bbox.height) * (self._pan_start_ylim[1] - self._pan_start_ylim[0])
        
        self.ax_candles.set_xlim(self._pan_start_xlim[0] - dx_data, self._pan_start_xlim[1] - dx_data)
        self.ax_candles.set_ylim(self._pan_start_ylim[0] - dy_data, self._pan_start_ylim[1] - dy_data)
        self.ax_rsi.set_xlim(self._pan_start_xlim[0] - dx_data, self._pan_start_xlim[1] - dx_data)
        
        self.canvas.draw_idle()

    def _on_hover(self, event):
        if not event.inaxes or event.inaxes != self.ax_candles or self._mpl_dates.size == 0 or self._cache_data is None: 
            return
        
        x_in = event.xdata
        idx_closest = np.argmin(np.abs(self._mpl_dates - x_in))
        
        open_p = self._cache_data[3][idx_closest]
        close_p = self._cache_data[4][idx_closest]
        
        dyn_color = "#00b894" if close_p >= open_p else "#ff7675"
        
        self.ohlc_labels["Abr"].config(text=self._format_pt_br(open_p), fg=dyn_color)
        self.ohlc_labels["Máx."].config(text=self._format_pt_br(self._highs[idx_closest]), fg=dyn_color)
        self.ohlc_labels["Mín."].config(text=self._format_pt_br(self._lows[idx_closest]), fg=dyn_color)
        self.ohlc_labels["Fch"].config(text=self._format_pt_br(close_p), fg=dyn_color)

    def _on_hover_leave(self, event):
        if not self._cache_data: return
        for lab in ["Abr", "Máx.", "Mín.", "Fch"]:
            self.ohlc_labels[lab].config(text="—", fg="#00b894")

    def _fetch_and_analyze(self, *_):
        self.status_header.config(text="● Carregando dados...", fg="#fdcb6e")
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            self.ohlc_title_label.config(text=f"Velas Dinâmicas — {self.pair_var.get()} [{self.interval_var.get()}]")
            res = compute_indicators(self.pair_var.get(), self.interval_var.get())
            self.after(0, lambda: self._on_data(*res))
        except Exception as e:
            self.after(0, lambda err=e: self.status_header.config(text=f"✗ Erro: {str(err)[:40]}", fg="#ff7675"))

    def _calculate_composite_variables(self, rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, macd, vol):
        """SUB-MOTORES FUZZY: Calcula agregadores matemáticos antes do Motor Principal"""
        
        # 1. RSI Multi (Média unificada de força)
        rsi_avg = (rsi_6[-1] + rsi_12[-1] + rsi_24[-1]) / 3.0
        
        # 2. SMA Alignment (Alinhamento Perfeito injeta momentum na Tendência)
        sma_bonus = 0.0
        if sma_7[-1] > sma_14[-1] > sma_28[-1]:
            sma_bonus = 3.0   # Uptrend perfeito
        elif sma_7[-1] < sma_14[-1] < sma_28[-1]:
            sma_bonus = -3.0  # Downtrend perfeito
            
        composite_trend = float(np.clip(macd + sma_bonus, -10.0, 10.0))
        
        return rsi_avg, composite_trend

    def _on_data(self, rsi, macd, vol, dates, opens, highs, lows, closes, rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, don_up, don_low):
        self._mpl_dates = mdates.date2num(dates)
        self._highs, self._lows = highs, lows
        self._cache_data = (rsi, macd, vol, opens, closes, rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, don_up, don_low)
        self._fibo_clicks = []

        self.price_label.config(text=self._format_pt_br(closes[-1]))
        self.status_header.config(text=f"✓ Atualizado: {datetime.now().strftime('%H:%M:%S')}", fg="#00b894")

        # Integração do Motor Hierárquico
        rsi_comp, trend_comp = self._calculate_composite_variables(rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, macd, vol)
        
        self.ind_labels["RSI Multi"].config(text=f"{rsi_comp:.1f}")
        self.ind_labels["Tendência"].config(text=f"{trend_comp:+.2f}")
        self.ind_labels["Vol Ratio"].config(text=f"{vol:.2f}×")

        rules = apply_rules(rsi_comp, trend_comp, vol)
        score, aggregated = defuzzify(rules)
        label, color = classify(score)

        self.score_label.config(text=f"{score:+.1f}", fg=color)
        self.signal_label.config(text=label, fg=color)
        self._draw_charts(*self._cache_data, rsi_comp, trend_comp, aggregated, score, color)

    def _replot_from_cache(self):
        if not self._cache_data: return
        
        rsi, macd, vol, opens, closes, rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, don_up, don_low = self._cache_data
        rsi_comp, trend_comp = self._calculate_composite_variables(rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, macd, vol)
        
        score = float(self.score_label.cget("text"))
        color = self.signal_label.cget("fg")
        rules = apply_rules(rsi_comp, trend_comp, vol)
        _, aggregated = defuzzify(rules)
        
        current_xlim = self.ax_candles.get_xlim()
        current_ylim = self.ax_candles.get_ylim()
        
        self._draw_charts(*self._cache_data, rsi_comp, trend_comp, aggregated, score, color, keep_view=(current_xlim, current_ylim))

    def _format_ax(self, ax, bg_color=CARD_BG):
        ax.clear()
        ax.set_facecolor(bg_color)
        ax.tick_params(colors=TEXT_SEC, labelsize=8)
        for spine in ax.spines.values(): spine.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, alpha=0.3, linestyle="-")

    def _draw_charts(self, rsi, macd, vol, opens, closes, rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, don_up, don_low, rsi_comp, trend_comp, aggregated, score, score_color, keep_view=None):
        
        # 1. VELAS
        ax_c = self.ax_candles
        self._format_ax(ax_c, DARK_BG) 
        colors_c = np.where(closes >= opens, "#00b894", "#ff7675")
        
        width = np.min(np.diff(self._mpl_dates)) * 0.6 if len(self._mpl_dates) > 1 else 0.02
        ax_c.vlines(self._mpl_dates, self._lows, self._highs, colors=colors_c, linewidth=1.2)
        ax_c.bar(self._mpl_dates, closes - opens, bottom=opens, color=colors_c, width=width, edgecolor=colors_c, linewidth=0)

        if self.show_sma7.get():  ax_c.plot(self._mpl_dates, sma_7,  color="#fdcb6e", lw=1.2, label=f"SMA 7 ({self._format_pt_br(sma_7[-1])})")
        if self.show_sma14.get(): ax_c.plot(self._mpl_dates, sma_14, color="#e056fd", lw=1.2, label=f"SMA 14 ({self._format_pt_br(sma_14[-1])})")
        if self.show_sma28.get(): ax_c.plot(self._mpl_dates, sma_28, color="#0984e3", lw=1.2, label=f"SMA 28 ({self._format_pt_br(sma_28[-1])})")
        
        if self.show_donch.get():
            ax_c.plot(self._mpl_dates, don_up,  color="#00b894", lw=1, ls="--", alpha=0.5)
            ax_c.plot(self._mpl_dates, don_low, color="#ff7675", lw=1, ls="--", alpha=0.5)
            ax_c.fill_between(self._mpl_dates, don_low, don_up, color=ACCENT, alpha=0.05)

        # ── MOTOR AUTO-FIBONACCI ──
        if self.show_fibo.get() and len(self._highs) > 0:
            if len(self._fibo_clicks) == 0:
                ax_c.text(0.01, 0.95, "FIBONACCI: Clique em uma vela para marcar o PONTO 1", transform=ax_c.transAxes, color="#f1c40f", fontsize=10, fontweight="bold", zorder=5)
            elif len(self._fibo_clicks) == 1:
                ax_c.text(0.01, 0.95, "FIBONACCI: Clique em outra vela para marcar o PONTO 2", transform=ax_c.transAxes, color="#f1c40f", fontsize=10, fontweight="bold", zorder=5)
                idx1 = self._fibo_clicks[0]
                ax_c.axvline(self._mpl_dates[idx1], color="#f1c40f", ls=":", lw=1.5, alpha=0.8)
            elif len(self._fibo_clicks) == 2:
                idx_a, idx_b = sorted(self._fibo_clicks)
                if idx_a == idx_b: idx_b += 1 

                local_highs = self._highs[idx_a:idx_b+1]
                local_lows  = self._lows[idx_a:idx_b+1]
                
                idx_max = idx_a + np.argmax(local_highs)
                idx_min = idx_a + np.argmin(local_lows)
                
                idx_start = min(idx_max, idx_min)
                idx_end   = max(idx_max, idx_min)
                
                p_start = self._highs[idx_start] if idx_start == idx_max else self._lows[idx_start]
                p_end   = self._lows[idx_end] if idx_end == idx_min else self._highs[idx_end]
                x_start = self._mpl_dates[idx_start]
                x_end   = self._mpl_dates[idx_end]
                
                ax_c.plot([x_start, x_end], [p_start, p_end], color="#d1d4dc", ls="--", lw=1.5, alpha=0.6, zorder=2)
                
                fibo_ratios = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
                fibo_colors = ["#787b86", "#ff7675", "#fdcb6e", "#00b894", "#0984e3", "#e056fd", "#787b86"]
                
                diff = p_start - p_end
                xmax_view = ax_c.get_xlim()[1] if keep_view else (self._mpl_dates[-1] + width * 20)
                
                for i in range(len(fibo_ratios) - 1):
                    v1 = p_end + diff * fibo_ratios[i]
                    v2 = p_end + diff * fibo_ratios[i+1]
                    c = fibo_colors[i]
                    
                    ax_c.axhspan(v1, v2, color=c, alpha=0.10, zorder=1)
                    ax_c.axhline(v1, color=c, lw=1.2, alpha=0.8, zorder=2)
                    ax_c.text(xmax_view, v1, f" {fibo_ratios[i]} ({self._format_pt_br(v1)})", color=c, va="center", ha="left", fontsize=9, fontweight="bold", zorder=3)
                    
                v_last = p_end + diff * 1.0
                ax_c.axhline(v_last, color=fibo_colors[-1], lw=1.2, alpha=0.8, zorder=2)
                ax_c.text(xmax_view, v_last, f" 1.0 ({self._format_pt_br(v_last)})", color=fibo_colors[-1], va="center", ha="left", fontsize=9, fontweight="bold", zorder=3)
                ax_c.text(0.01, 0.95, "FIBO ATIVO (Desmarque para apagar)", transform=ax_c.transAxes, color="#00b894", fontsize=9, fontweight="bold", zorder=5)

        if self.show_sma7.get() or self.show_sma14.get() or self.show_sma28.get():
            ax_c.legend(fontsize=8, loc="upper right", frameon=False, labelcolor=TEXT_PRI)
            
        locator = mdates.AutoDateLocator()
        formatter = mdates.DateFormatter('%d/%m %H:%M' if self.interval_var.get() != "1d" else '%d/%m/%Y')
        ax_c.xaxis.set_major_locator(locator)
        ax_c.xaxis.set_major_formatter(formatter)
        ax_c.tick_params(axis='x', rotation=0, labelbottom=True)

        if keep_view:
            ax_c.set_xlim(keep_view[0])
            ax_c.set_ylim(keep_view[1])
        else:
            vis = min(60, len(self._mpl_dates))
            ax_c.set_xlim(self._mpl_dates[-vis], self._mpl_dates[-1] + width * 20) 
            self._adjust_y_limits_to_visible()

        # 2. RSI UNIFICADO
        ax_r = self.ax_rsi
        self._format_ax(ax_r)
        ax_r.set_title("RSI Oscillator", color=TEXT_SEC, fontsize=9, loc='left', pad=6, fontweight='bold')
        ax_r.axhline(70, color="#ff7675", lw=1, ls="--", alpha=0.5)
        ax_r.axhline(30, color="#00b894", lw=1, ls="--", alpha=0.5)
        
        ax_r.plot(self._mpl_dates, rsi_6,  color="#fdcb6e", lw=1.2, label=f"RSI 6: {rsi_6[-1]:.1f}")
        ax_r.plot(self._mpl_dates, rsi_12, color="#e056fd", lw=1.2, label=f"RSI 12: {rsi_12[-1]:.1f}")
        ax_r.plot(self._mpl_dates, rsi_24, color="#0984e3", lw=1.2, label=f"RSI 24: {rsi_24[-1]:.1f}")
        ax_r.legend(fontsize=8, loc="upper left", frameon=False, labelcolor=TEXT_PRI, ncol=3)
        ax_r.set_ylim(5, 95)
        ax_r.set_xticklabels([])
        ax_r.set_xlim(ax_c.get_xlim())

        # 3. MACD e VOL (Mostrando os Valores Compostos do Motor)
        ax_m = self.ax_macd
        self._format_ax(ax_m)
        ax_m.set_title("Trend Momentum (MACD + SMA)", color=TEXT_SEC, fontsize=9, loc='left', pad=6, fontweight='bold')
        ax_m.set_title(f"{trend_comp:+.2f}", color=TEXT_PRI, fontsize=10, loc='right', pad=6, fontweight='bold')
        ax_m.plot(x_macd, macd_sets["Negativo"], color="#ff7675", lw=1.5)
        ax_m.plot(x_macd, macd_sets["Neutro"],   color="#787b86", lw=1.5)
        ax_m.plot(x_macd, macd_sets["Positivo"], color="#00b894", lw=1.5)
        ax_m.axvline(trend_comp, color="white", lw=1.5, ls="--", alpha=0.8) # Plota o valor ajustado
        ax_m.set_ylim(-0.05, 1.2)

        ax_v = self.ax_vol
        self._format_ax(ax_v)
        ax_v.set_title("Volume Ratio", color=TEXT_SEC, fontsize=9, loc='left', pad=6, fontweight='bold')
        ax_v.set_title(f"{self._format_pt_br(vol)}×", color=TEXT_PRI, fontsize=10, loc='right', pad=6, fontweight='bold')
        ax_v.plot(x_vol, vol_sets["Baixo"],  color="#ff7675", lw=1.5)
        ax_v.plot(x_vol, vol_sets["Normal"], color="#787b86", lw=1.5)
        ax_v.plot(x_vol, vol_sets["Alto"],   color="#00b894", lw=1.5)
        ax_v.axvline(vol, color="white", lw=1.5, ls="--", alpha=0.8)
        ax_v.set_ylim(-0.05, 1.2)

        # 4. SAÍDA FUZZY
        ax_o = self.ax_out
        self._format_ax(ax_o)
        ax_o.set_title("Membership Functions (Output)", color=TEXT_SEC, fontsize=9, loc='left', pad=6, fontweight='bold')
        colors_out = ["#d63031", "#ff7675", "#fdcb6e", "#55efc4", "#00b894"]
        for (name, mf), col in zip(trend_sets.items(), colors_out):
            ax_o.plot(x_trend, mf, color=col, lw=1, alpha=0.5, label=name)

        ax_o.fill_between(x_trend, aggregated, color=score_color, alpha=0.3)
        ax_o.plot(x_trend, aggregated, color=score_color, lw=2)
        ax_o.axvline(score, color="white", lw=2, ls="--", alpha=0.9)
        ax_o.legend(fontsize=8, loc="upper left", frameon=False, labelcolor=TEXT_SEC, ncol=5)
        ax_o.set_ylim(-0.05, 1.2)
        ax_o.set_xlim(-105, 105)

        self.canvas.draw()

if __name__ == "__main__":
    app = FuzzyApp()
    app.mainloop()