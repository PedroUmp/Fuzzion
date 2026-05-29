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

BINANCE_URL = "https://api.binance.com/api/v3/klines"
PAIRS     = ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT",
             "ADAUSDT","DOGEUSDT","DOTUSDT","LINKUSDT","LTCUSDT"]
INTERVALS = ["1h","4h","1d"]

def fetch_candles(symbol, interval="1h", limit=200):
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(BINANCE_URL, params=params, timeout=10)
    resp.raise_for_status()
    data    = resp.json()
    dates   = [datetime.fromtimestamp(int(c[0])/1000) for c in data]
    opens   = np.array([float(c[1]) for c in data])
    highs   = np.array([float(c[2]) for c in data])
    lows    = np.array([float(c[3]) for c in data])
    closes  = np.array([float(c[4]) for c in data])
    volumes = np.array([float(c[5]) for c in data])
    return dates, opens, highs, lows, closes, volumes

def calc_rsi(closes, period=14):
    if len(closes) <= period:
        return np.full_like(closes, 50.0)
    deltas = np.diff(closes)
    gains  = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    rsi    = np.zeros_like(closes)
    ag     = np.mean(gains[:period])
    al     = np.mean(losses[:period])
    rsi[period] = 100.0 if al == 0 else 100.0 - 100.0/(1.0 + ag/al)
    for i in range(period+1, len(closes)):
        ag = (ag*(period-1) + gains[i-1])  / period
        al = (al*(period-1) + losses[i-1]) / period
        rsi[i] = 100.0 if al == 0 else 100.0 - 100.0/(1.0 + ag/al)
    rsi[:period] = rsi[period]
    return rsi

def calc_sma(series, period):
    sma = np.zeros_like(series)
    for i in range(len(series)):
        sma[i] = series[i] if i < period-1 else np.mean(series[i-period+1:i+1])
    return sma

def calc_donchian(highs, lows, period=20):
    upper, lower = np.zeros_like(highs), np.zeros_like(lows)
    for i in range(len(highs)):
        if i < period-1:
            upper[i], lower[i] = highs[i], lows[i]
        else:
            upper[i] = np.max(highs[i-period+1:i+1])
            lower[i] = np.min(lows[i-period+1:i+1])
    return upper, lower

def ema(series, span):
    k      = 2/(span+1)
    result = np.zeros_like(series)
    result[0] = series[0]
    for i in range(1, len(series)):
        result[i] = series[i]*k + result[i-1]*(1-k)
    return result

def calc_macd_normalized(closes, fast=12, slow=26, signal=9):
    el   = ema(closes, fast) - ema(closes, slow)
    diff = el[-1] - ema(el, signal)[-1]
    scale = np.std(closes)*0.03
    return float(np.clip(diff/scale, -10, 10)/10.0) if scale else 0.0

def calc_atr(highs, lows, closes, period=14):
    tr = np.maximum(highs[1:]-lows[1:],
         np.maximum(np.abs(highs[1:]-closes[:-1]),
                    np.abs(lows[1:]-closes[:-1])))
    tr = np.concatenate([[tr[0]], tr])
    atr_val = calc_sma(tr, period)[-1]
    return float(atr_val / (np.mean(closes[-period:]) + 1e-9))

def calc_volume_ratio(volumes, period=20):
    avg = np.mean(volumes[-period-1:-1])
    return float(np.clip(volumes[-1]/avg, 0, 3)) if avg else 1.0

def calc_rsi_divergence(closes, rsi_series, lookback=5):
    if len(closes) < lookback+1:
        return 0.0
    price_change = closes[-1] - closes[-lookback]
    rsi_change   = rsi_series[-1] - rsi_series[-lookback]
    p_norm = price_change / (np.std(closes[-lookback:]) + 1e-9)
    r_norm = rsi_change   / (np.std(rsi_series[-lookback:]) + 1e-9)
    if p_norm * r_norm < 0:
        divergence = float(np.clip(-p_norm * 0.5, -1.0, 1.0))
    else:
        divergence = 0.0
    return divergence

def calc_donchian_bandwidth(don_up, don_low, period=20):
    mid = (don_up + don_low) / 2.0
    bw  = np.where(mid > 1e-9, (don_up - don_low) / mid, 0.0)
    return bw

def get_market_regime(don_up, don_low, lookback=50):
    bw = calc_donchian_bandwidth(don_up, don_low)
    if len(bw) < lookback:
        return 'trending', bw[-1], 0.0
    history_bw = bw[-lookback:]
    threshold  = np.percentile(history_bw, 60)
    current_bw = bw[-1]
    regime = 'ranging' if current_bw < threshold else 'trending'
    return regime, current_bw, threshold

def apply_regime_filter(label, score, regime):
    if regime == 'trending':
        return label, score
    if label == "Compra Forte":
        new_score = min(score, 55.0)
        return classify(new_score)[0], new_score
    if label == "Venda Forte":
        new_score = max(score, -55.0)
        return classify(new_score)[0], new_score
    return label, score

def compute_indicators(symbol, interval):
    dates, opens, highs, lows, closes, volumes = fetch_candles(symbol, interval, limit=200)
    rsi_6  = calc_rsi(closes, 6)
    rsi_12 = calc_rsi(closes, 12)
    rsi_24 = calc_rsi(closes, 24)
    sma_7  = calc_sma(closes, 7)
    sma_14 = calc_sma(closes, 14)
    sma_28 = calc_sma(closes, 28)
    don_up, don_low = calc_donchian(highs, lows, 20)
    macd_norm   = calc_macd_normalized(closes)
    vol_ratio   = calc_volume_ratio(volumes)
    atr_norm    = calc_atr(highs, lows, closes, 14)
    rsi_div     = calc_rsi_divergence(closes, calc_rsi(closes, 14))
    return (macd_norm, vol_ratio, atr_norm, rsi_div,
            dates, opens, highs, lows, closes, volumes,
            rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, don_up, don_low)

TIMEFRAME_WEIGHTS = {
    "1h": (0.65, 0.25, 0.10),
    "4h": (0.50, 0.40, 0.10),
    "1d": (0.30, 0.60, 0.10),
}

RSI_WEIGHTS = {
    "1h": (0.50, 0.30, 0.20),
    "4h": (0.35, 0.40, 0.25),
    "1d": (0.15, 0.35, 0.50),
}

def _sma_alignment_score(sma_7, sma_14, sma_28):
    gap_fast = (sma_7[-1] - sma_14[-1]) / (abs(sma_14[-1]) + 1e-9)
    gap_slow = (sma_14[-1] - sma_28[-1]) / (abs(sma_28[-1]) + 1e-9)
    score = np.clip(gap_fast*50, -0.5, 0.5) + np.clip(gap_slow*50, -0.5, 0.5)
    return float(np.clip(score, -1.0, 1.0))

def _donchian_position(closes, don_up, don_low):
    rng = don_up[-1] - don_low[-1]
    if rng < 1e-9: return 0.0
    return float(np.clip((closes[-1] - don_low[-1])/rng - 0.5, -0.5, 0.5))

def calculate_composite_variables(rsi_6, rsi_12, rsi_24,
                                   sma_7, sma_14, sma_28,
                                   closes, don_up, don_low,
                                   macd_norm, vol_ratio, atr_norm,
                                   rsi_div, interval):
    w6, w12, w24 = RSI_WEIGHTS.get(interval, (0.50, 0.30, 0.20))
    rsi_base = rsi_6[-1]*w6 + rsi_12[-1]*w12 + rsi_24[-1]*w24
    rsi_comp = float(np.clip(rsi_base + rsi_div*5.0, 0, 100))
    w_macd, w_sma, w_don = TIMEFRAME_WEIGHTS.get(interval, (0.50, 0.40, 0.10))
    macd_c = macd_norm              * w_macd
    sma_c  = _sma_alignment_score(sma_7, sma_14, sma_28) * w_sma
    don_c  = _donchian_position(closes, don_up, don_low)  * w_don * 2
    trend_comp = float(np.clip((macd_c + sma_c + don_c)*10.0, -10.0, 10.0))
    atr_scaled = float(np.clip(atr_norm * 60.0, 0.0, 3.0))
    vol_comp   = float(np.clip(atr_scaled*0.50 + vol_ratio*0.50, 0.0, 3.0))
    return rsi_comp, trend_comp, vol_comp

def collect_debug_data(rsi_6, rsi_12, rsi_24,
                       sma_7, sma_14, sma_28,
                       closes, don_up, don_low,
                       macd_norm, vol_ratio, atr_norm,
                       rsi_div, interval):
    w_macd, w_sma, w_don = TIMEFRAME_WEIGHTS.get(interval, (0.50, 0.40, 0.10))
    w6, w12, w24 = RSI_WEIGHTS.get(interval, (0.50, 0.30, 0.20))
    rsi_base    = rsi_6[-1]*w6 + rsi_12[-1]*w12 + rsi_24[-1]*w24
    div_contrib = rsi_div * 5.0
    rsi_comp    = float(np.clip(rsi_base + div_contrib, 0, 100))
    sma_score   = _sma_alignment_score(sma_7, sma_14, sma_28)
    don_pos     = _donchian_position(closes, don_up, don_low)
    macd_c      = macd_norm  * w_macd
    sma_c       = sma_score  * w_sma
    don_c       = don_pos    * w_don * 2
    trend_raw   = macd_c + sma_c + don_c
    trend_comp  = float(np.clip(trend_raw * 10.0, -10.0, 10.0))
    atr_scaled  = float(np.clip(atr_norm * 60.0, 0.0, 3.0))
    vol_comp    = float(np.clip(atr_scaled*0.50 + vol_ratio*0.50, 0.0, 3.0))
    regime, bw_current, bw_threshold = get_market_regime(don_up, don_low)
    r = fuzzify_safe(rsi_comp,   x_rsi,  rsi_sets)
    m = fuzzify_safe(trend_comp, x_macd, macd_sets)
    v = fuzzify_safe(vol_comp,   x_vol,  vol_sets)
    return {
        "rsi_6": rsi_6[-1], "rsi_12": rsi_12[-1], "rsi_24": rsi_24[-1],
        "rsi_div": rsi_div, "macd_norm": macd_norm,
        "sma_score": sma_score, "don_pos": don_pos,
        "atr_norm": atr_norm, "atr_scaled": atr_scaled, "vol_ratio": vol_ratio,
        "rsi_base": rsi_base, "div_contrib": div_contrib,
        "macd_c": macd_c, "sma_c": sma_c, "don_c": don_c,
        "trend_raw": trend_raw, "rsi_comp": rsi_comp,
        "trend_comp": trend_comp, "vol_comp": vol_comp,
        "w_macd": w_macd, "w_sma": w_sma, "w_don": w_don,
        "w6": w6, "w12": w12, "w24": w24,
        "r": r, "m": m, "v": v,
        "sma_7_val": sma_7[-1], "sma_14_val": sma_14[-1], "sma_28_val": sma_28[-1],
        "regime": regime, "bw_current": bw_current, "bw_threshold": bw_threshold,
    }

def fuzzify_safe(value, universe, sets):
    return {n: float(mf[(np.abs(universe-value)).argmin()]) for n,mf in sets.items()}

def trimf(x, a, b, c):
    y = np.zeros_like(x)
    m = (x >= a) & (x <= b)
    if b!=a: y[m] = (x[m]-a)/(b-a)
    m = (x > b) & (x <= c)
    if c!=b: y[m] = (c-x[m])/(c-b)
    return y

def trapmf(x, a, b, c, d):
    y = np.zeros_like(x)
    m = (x>=a)&(x<b)
    if b!=a: y[m] = (x[m]-a)/(b-a)
    y[(x>=b)&(x<=c)] = 1.0
    m = (x>c)&(x<=d)
    if d!=c: y[m] = (d-x[m])/(d-c)
    return y

x_rsi   = np.linspace(0,   100,  500)
x_macd  = np.linspace(-10,  10,  500)
x_vol   = np.linspace(0,    3,   500)
x_trend = np.linspace(-100, 100, 1000)

rsi_sets = {
    "Sobrevendido":  trapmf(x_rsi, 0, 0, 30, 50),
    "Neutro":        trimf (x_rsi, 30, 50, 70),
    "Sobrecomprado": trapmf(x_rsi, 50, 70, 100, 100),
}
macd_sets = {
    "Negativo": trapmf(x_macd,-10,-10,-2, 0),
    "Neutro":   trimf (x_macd,  -2,  0,  2),
    "Positivo": trapmf(x_macd,   0,  2, 10, 10),
}
vol_sets = {
    "Baixo":  trapmf(x_vol, 0,   0,   0.6, 1.0),
    "Normal": trimf (x_vol, 0.6, 1.0, 1.5),
    "Alto":   trapmf(x_vol, 1.0, 1.5, 3,   3),
}
trend_sets = {
    "Venda Forte":  trapmf(x_trend,-100,-100,-65,-25),
    "Venda Fraca":  trimf (x_trend,  -65, -25,  0),
    "Neutro":       trimf (x_trend,  -25,   0, 25),
    "Compra Fraca": trimf (x_trend,    0,  25, 65),
    "Compra Forte": trapmf(x_trend,   25,  65,100,100),
}

def fuzzify(value, universe, sets):
    return {n: float(mf[(np.abs(universe-value)).argmin()]) for n,mf in sets.items()}

def apply_rules(rsi_c, trend_c, vol_c):
    r = fuzzify(rsi_c,   x_rsi,  rsi_sets)
    m = fuzzify(trend_c, x_macd, macd_sets)
    v = fuzzify(vol_c,   x_vol,  vol_sets)
    return [
        ("Compra Forte",  max(min(r["Sobrevendido"],  m["Positivo"], v["Alto"]),
                             min(r["Sobrevendido"],  m["Positivo"], v["Normal"]))),
        ("Compra Fraca",  max(min(r["Sobrevendido"],  m["Neutro"],   v["Normal"]),
                             min(r["Neutro"],        m["Positivo"], v["Alto"]),
                             min(r["Sobrevendido"],  m["Positivo"], v["Baixo"]),
                             min(r["Sobrecomprado"], m["Positivo"]))),
        ("Venda Forte",   max(min(r["Sobrecomprado"], m["Negativo"], v["Alto"]),
                             min(r["Sobrecomprado"], m["Negativo"], v["Normal"]))),
        ("Venda Fraca",   max(min(r["Sobrecomprado"], m["Neutro"],   v["Normal"]),
                             min(r["Neutro"],        m["Negativo"], v["Alto"]),
                             min(r["Sobrecomprado"], m["Negativo"], v["Baixo"]),
                             min(r["Sobrevendido"],  m["Negativo"], v["Baixo"]))),
        ("Neutro",        max(min(r["Neutro"], m["Neutro"], v["Normal"]),
                             min(r["Neutro"], m["Neutro"], v["Baixo"]))),
    ]

def defuzzify(rules):
    agg = np.zeros_like(x_trend)
    for (s, g) in rules:
        if g > 0: agg = np.maximum(agg, np.minimum(trend_sets[s], g))
    if agg.sum() == 0: return 0.0, agg
    return float(np.sum(x_trend*agg)/np.sum(agg)), agg

def classify(score):
    if score >  60: return "Compra Forte", "#00b894"
    if score >  20: return "Compra Fraca", "#55efc4"
    if score > -20: return "Neutro",       "#fdcb6e"
    if score > -60: return "Venda Fraca",  "#ff7675"
    return                  "Venda Forte", "#d63031"

COOLDOWN_BY_TF = {"1h": 2, "4h": 2, "1d": 1}

def get_cooldown(interval):
    return COOLDOWN_BY_TF.get(interval, 2)

class SignalCooldown:
    def __init__(self, n=2):
        self.n = n; self.confirmed = None; self.candidate = None; self.count = 0

    def update(self, new_label, new_score, new_color):
        if new_label == self.confirmed:
            self.candidate = None; self.count = 0
            return new_label, new_score, new_color
        if new_label == self.candidate:
            self.count += 1
        else:
            self.candidate = new_label; self.count = 1
        if self.count >= self.n:
            self.confirmed = new_label; self.candidate = None; self.count = 0
            return new_label, new_score, new_color
        if self.confirmed is None:
            self.confirmed = new_label
            return new_label, new_score, new_color
        old_label = self.confirmed
        old_color = classify_color(old_label)
        old_score = label_to_center(old_label)
        return old_label, old_score, old_color

def classify_color(label):
    return {"Compra Forte":"#00b894","Compra Fraca":"#55efc4",
            "Neutro":"#fdcb6e","Venda Fraca":"#ff7675","Venda Forte":"#d63031"}.get(label,"#fdcb6e")

def label_to_center(label):
    return {"Compra Forte":75,"Compra Fraca":35,"Neutro":0,
            "Venda Fraca":-35,"Venda Forte":-75}.get(label,0)

# ─────────────────────────────────────────────
#  JANELA RAIO-X DO SINAL
# ─────────────────────────────────────────────

class RayXWindow(tk.Toplevel):
    SECTION_COLOR = "#1e2740"
    RULE_COLORS   = {
        "Compra Forte":  "#00b894",
        "Compra Fraca":  "#55efc4",
        "Neutro":        "#fdcb6e",
        "Venda Fraca":   "#ff7675",
        "Venda Forte":   "#d63031",
    }

    def __init__(self, master):
        super().__init__(master)
        self.title("Raio-X do Sinal")
        self.configure(bg="#0b0e14")
        self.geometry("520x860")
        self.minsize(480, 600)
        self.resizable(True, True)
        self.transient(master)
        outer = tk.Frame(self, bg="#0b0e14")
        outer.pack(fill="both", expand=True)
        self.canvas_scroll = tk.Canvas(outer, bg="#0b0e14", highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=self.canvas_scroll.yview)
        self.canvas_scroll.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.canvas_scroll.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas_scroll, bg="#0b0e14")
        self._window_id = self.canvas_scroll.create_window((0,0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas_scroll.bind("<Configure>", self._on_canvas_configure)
        self.canvas_scroll.bind_all("<MouseWheel>", self._on_mousewheel)
        self._placeholder()

    def _on_inner_configure(self, event):
        self.canvas_scroll.configure(scrollregion=self.canvas_scroll.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas_scroll.itemconfig(self._window_id, width=event.width)

    def _on_mousewheel(self, event):
        self.canvas_scroll.yview_scroll(int(-1*(event.delta/120)), "units")

    def _clear(self):
        for w in self.inner.winfo_children(): w.destroy()

    def _placeholder(self):
        tk.Label(self.inner, text="Aguardando dados...",
                 font=("Segoe UI", 10), bg="#0b0e14", fg="#787b86").pack(pady=40)

    def _title(self, text, color="#d1d4dc"):
        tk.Label(self.inner, text=text, font=("Segoe UI", 11, "bold"),
                 bg="#0b0e14", fg=color, anchor="w").pack(fill="x", padx=14, pady=(14, 2))

    def _divider(self):
        tk.Frame(self.inner, bg="#2a2e39", height=1).pack(fill="x", padx=14, pady=(2, 6))

    def _section(self, title):
        f = tk.Frame(self.inner, bg=self.SECTION_COLOR)
        f.pack(fill="x", padx=10, pady=(4, 0))
        if title:
            tk.Label(f, text=title, font=("Segoe UI", 8, "bold"),
                     bg=self.SECTION_COLOR, fg="#787b86").pack(anchor="w", padx=10, pady=(6, 2))
        return f

    def _row(self, parent, label, value, value_color="#d1d4dc", note=""):
        f = tk.Frame(parent, bg=self.SECTION_COLOR)
        f.pack(fill="x", padx=10, pady=1)
        tk.Label(f, text=label, font=("Segoe UI", 9), bg=self.SECTION_COLOR,
                 fg="#787b86", width=28, anchor="w").pack(side="left")
        tk.Label(f, text=value, font=("Consolas", 9, "bold"),
                 bg=self.SECTION_COLOR, fg=value_color).pack(side="left")
        if note:
            tk.Label(f, text=f"  {note}", font=("Segoe UI", 8),
                     bg=self.SECTION_COLOR, fg="#636e72").pack(side="left")

    def _spacer(self, h=6):
        tk.Frame(self.inner, bg="#0b0e14", height=h).pack(fill="x")

    def _bar(self, parent, value, min_v, max_v, color="#2962ff"):
        frame = tk.Frame(parent, bg=self.SECTION_COLOR)
        frame.pack(fill="x", padx=10, pady=(0, 6))
        bar_bg = tk.Frame(frame, bg="#2a2e39", height=6)
        bar_bg.pack(fill="x", padx=10, pady=2)
        bar_bg.update_idletasks()
        total = max_v - min_v
        if total == 0: pct = 0.5
        else: pct = max(0.0, min(1.0, (value - min_v) / total))
        bar_fill = tk.Frame(bar_bg, bg=color, height=6)
        bar_fill.place(relx=0, rely=0, relwidth=pct, relheight=1.0)

    def _rule_row(self, label, strength, is_winner=False):
        color  = self.RULE_COLORS.get(label, "#787b86")
        bg     = "#1a2535" if is_winner else self.SECTION_COLOR
        border = color    if is_winner else self.SECTION_COLOR
        f = tk.Frame(self.inner, bg=bg, highlightbackground=border,
                     highlightthickness=1 if is_winner else 0)
        f.pack(fill="x", padx=10, pady=1)
        tk.Label(f, text=label, font=("Segoe UI", 9, "bold" if is_winner else "normal"),
                 bg=bg, fg=color, width=16, anchor="w").pack(side="left", padx=8, pady=4)
        bar_bg = tk.Frame(f, bg="#2a2e39", height=8, width=160)
        bar_bg.pack(side="left", padx=4)
        bar_bg.update_idletasks()
        fill = tk.Frame(bar_bg, bg=color, height=8)
        fill.place(relx=0, rely=0, relwidth=min(strength, 1.0), relheight=1.0)
        tk.Label(f, text=f"{strength:.3f}", font=("Consolas", 9),
                 bg=bg, fg=color).pack(side="left", padx=8)
        if is_winner:
            tk.Label(f, text="★ ativa", font=("Segoe UI", 8),
                     bg=bg, fg=color).pack(side="right", padx=8)

    def update_data(self, debug, rules, score, final_label, final_color, pair, interval):
        self._clear()
        tk.Label(self.inner, text="◈  Raio-X do Sinal",
                 font=("Segoe UI", 13, "bold"), bg="#0b0e14", fg="#d1d4dc").pack(
                 anchor="w", padx=14, pady=(14, 0))
        tk.Label(self.inner,
                 text=f"{pair}  [{interval}]  —  {datetime.now().strftime('%H:%M:%S')}",
                 font=("Segoe UI", 8), bg="#0b0e14", fg="#787b86").pack(anchor="w", padx=14)

        score_frame = tk.Frame(self.inner, bg="#151924",
                               highlightbackground=final_color, highlightthickness=2)
        score_frame.pack(fill="x", padx=10, pady=10)
        tk.Label(score_frame, text=f"{score:+.1f}", font=("Segoe UI", 36, "bold"),
                 bg="#151924", fg=final_color).pack(side="left", padx=20, pady=10)
        vf = tk.Frame(score_frame, bg="#151924")
        vf.pack(side="left", pady=10)
        tk.Label(vf, text=final_label, font=("Segoe UI", 16, "bold"),
                 bg="#151924", fg=final_color).pack(anchor="w")
        regime = debug.get("regime", "trending")
        reg_color = "#fdcb6e" if regime == "ranging" else "#00b894"
        tk.Label(vf, text="⚠ MERCADO LATERAL" if regime=="ranging" else "✓ TRENDING",
                 font=("Segoe UI", 9, "bold"), bg="#151924", fg=reg_color).pack(anchor="w")
        self._divider()

        self._title("⓪ Regime de Mercado (Donchian BW)")
        sr = self._section("")
        self._row(sr, "Regime atual", regime.upper(),
                  "#00b894" if regime=="trending" else "#fdcb6e")
        self._row(sr, "BW atual",    f"{debug.get('bw_current', 0):.4f}", "#74b9ff")
        self._row(sr, "BW threshold (P60)", f"{debug.get('bw_threshold', 0):.4f}", "#787b86",
                  "abaixo → ranging")
        if regime == "ranging":
            tk.Label(sr, text="  ⚠ Sinais Fortes rebaixados para Fracos neste regime",
                     font=("Segoe UI", 8, "italic"), bg=self.SECTION_COLOR,
                     fg="#fdcb6e").pack(anchor="w", padx=10, pady=(0,4))
        self._spacer(4)

        self._title("① Indicadores Brutos")
        s = self._section("")
        self._row(s, "RSI  6 períodos",  f"{debug['rsi_6']:6.2f}", "#fdcb6e")
        self._row(s, "RSI 12 períodos",  f"{debug['rsi_12']:6.2f}", "#e056fd")
        self._row(s, "RSI 24 períodos",  f"{debug['rsi_24']:6.2f}", "#0984e3")
        self._row(s, "Divergência RSI",  f"{debug['rsi_div']:+.3f}", "#74b9ff",
                  "bullish>0  bearish<0")
        self._spacer(4)
        self._row(s, "MACD normalizado", f"{debug['macd_norm']:+.3f}", "#00b894", "[-1, +1]")
        self._row(s, "SMA 7",            f"{debug['sma_7_val']:,.2f}",  "#fdcb6e")
        self._row(s, "SMA 14",           f"{debug['sma_14_val']:,.2f}", "#e056fd")
        self._row(s, "SMA 28",           f"{debug['sma_28_val']:,.2f}", "#0984e3")
        self._row(s, "SMA alinhamento",  f"{debug['sma_score']:+.3f}", "#a29bfe", "[-1, +1]")
        self._row(s, "Donchian posição", f"{debug['don_pos']:+.3f}", "#74b9ff", "[-0.5, +0.5]")
        self._spacer(4)
        self._row(s, "ATR normalizado",  f"{debug['atr_norm']:.4f}", "#ff7675")
        self._row(s, "ATR reescalado",   f"{debug['atr_scaled']:.3f}", "#ff7675", "×60 → [0, 3]")
        self._row(s, "Volume ratio",     f"{debug['vol_ratio']:.3f}×",  "#55efc4", "vs média 20p")
        self._spacer(4)

        self._title("② Camada 1 — Agregação Hierárquica")
        w6  = debug.get('w6',  0.50)
        w12 = debug.get('w12', 0.30)
        w24 = debug.get('w24', 0.20)
        s1 = self._section(f"ENTRADA 1 — RSI Composto  [0, 100]  (pesos: {w6:.0%}/{w12:.0%}/{w24:.0%})")
        self._row(s1, f"RSI 6  × {w6:.0%}",  f"{debug['rsi_6']*w6:.2f}",   "#fdcb6e")
        self._row(s1, f"RSI 12 × {w12:.0%}", f"{debug['rsi_12']*w12:.2f}",  "#e056fd")
        self._row(s1, f"RSI 24 × {w24:.0%}", f"{debug['rsi_24']*w24:.2f}",  "#0984e3")
        self._row(s1, "Soma base",            f"{debug['rsi_base']:.2f}",    "#d1d4dc")
        self._row(s1, "Divergência ×5 pts",   f"{debug['div_contrib']:+.2f}",
                  "#00b894" if debug['div_contrib'] >= 0 else "#ff7675")
        self._row(s1, "─────────────────────", "")
        self._row(s1, "RSI COMPOSTO →",
                  f"{debug['rsi_comp']:.2f}",
                  "#00b894" if debug['rsi_comp'] < 40 else
                  "#ff7675" if debug['rsi_comp'] > 60 else "#fdcb6e",
                  "sobrevendido<40  sobrecomprado>60")
        self._bar(s1, debug['rsi_comp'], 0, 100,
                  "#00b894" if debug['rsi_comp'] < 40 else
                  "#ff7675" if debug['rsi_comp'] > 60 else "#fdcb6e")
        self._spacer(4)

        w_m, w_s, w_d = debug['w_macd'], debug['w_sma'], debug['w_don']
        s2 = self._section(f"ENTRADA 2 — Tendência  (MACD×{w_m:.0%} SMA×{w_s:.0%} Don×{w_d:.0%})")
        self._row(s2, f"MACD  × {w_m:.0%}", f"{debug['macd_c']:+.3f}", "#00b894")
        self._row(s2, f"SMA   × {w_s:.0%}", f"{debug['sma_c']:+.3f}", "#a29bfe")
        self._row(s2, f"Don   × {w_d:.0%}", f"{debug['don_c']:+.3f}", "#74b9ff")
        self._row(s2, "Soma ponderada",      f"{debug['trend_raw']:+.3f}", "#d1d4dc")
        self._row(s2, "× 10 → escala motor", f"{debug['trend_raw']*10:+.2f}", "#d1d4dc")
        self._row(s2, "─────────────────────", "")
        t_color = "#00b894" if debug['trend_comp'] > 2 else \
                  "#ff7675" if debug['trend_comp'] < -2 else "#fdcb6e"
        self._row(s2, "TENDÊNCIA →", f"{debug['trend_comp']:+.2f}", t_color, "[-10, +10]")
        self._bar(s2, debug['trend_comp'], -10, 10, t_color)
        self._spacer(4)

        s3 = self._section("ENTRADA 3 — Volatilidade  (ATR×50% + Vol×50%)")
        self._row(s3, "ATR escalado × 50%", f"{debug['atr_scaled']*0.50:.3f}", "#ff7675")
        self._row(s3, "Volume ratio × 50%", f"{debug['vol_ratio']*0.50:.3f}", "#55efc4")
        self._row(s3, "─────────────────────", "")
        v_color = "#00b894" if debug['vol_comp'] > 1.1 else \
                  "#ff7675" if debug['vol_comp'] < 0.6 else "#fdcb6e"
        self._row(s3, "VOLATILIDADE →", f"{debug['vol_comp']:.3f}", v_color, "[0, 3]")
        self._bar(s3, debug['vol_comp'], 0, 3, v_color)
        self._spacer(4)

        self._title("③ Fuzzificação das Entradas")
        RSI_COLORS  = {"Sobrevendido": "#00b894", "Neutro": "#fdcb6e", "Sobrecomprado":"#ff7675"}
        MACD_COLORS = {"Negativo": "#ff7675", "Neutro": "#fdcb6e", "Positivo": "#00b894"}
        VOL_COLORS  = {"Baixo": "#636e72", "Normal": "#fdcb6e", "Alto": "#74b9ff"}

        def fuzzy_block(title, sets_dict, color_map, value_label):
            s = self._section(title)
            tk.Label(s, text=f"  Valor de entrada: {value_label}",
                     font=("Segoe UI", 8, "italic"), bg=self.SECTION_COLOR,
                     fg="#787b86").pack(anchor="w", padx=10, pady=(0, 4))
            for name, val in sets_dict.items():
                col = color_map.get(name, "#787b86")
                f = tk.Frame(s, bg=self.SECTION_COLOR)
                f.pack(fill="x", padx=10, pady=2)
                tk.Label(f, text=name, font=("Segoe UI", 9),
                         bg=self.SECTION_COLOR, fg=col,
                         width=14, anchor="w").pack(side="left", padx=(4, 0))
                bar_bg = tk.Frame(f, bg="#2a2e39", height=10, width=140)
                bar_bg.pack(side="left", padx=6)
                bar_bg.update_idletasks()
                if val > 0:
                    fill = tk.Frame(bar_bg, bg=col, height=10)
                    fill.place(relx=0, rely=0, relwidth=min(val, 1.0), relheight=1.0)
                weight = "bold" if val > 0.01 else "normal"
                tk.Label(f, text=f"{val:.3f}", font=("Consolas", 9, weight),
                         bg=self.SECTION_COLOR,
                         fg=col if val > 0.01 else "#444c5e").pack(side="left", padx=4)
                if val >= 0.8:
                    tk.Label(f, text="dominante", font=("Segoe UI", 7),
                             bg=self.SECTION_COLOR, fg=col).pack(side="left")
                elif val >= 0.4:
                    tk.Label(f, text="parcial", font=("Segoe UI", 7),
                             bg=self.SECTION_COLOR, fg="#636e72").pack(side="left")

        fuzzy_block("RSI Composto", debug['r'], RSI_COLORS, f"{debug['rsi_comp']:.1f}")
        self._spacer(4)
        fuzzy_block("Tendência Composta", debug['m'], MACD_COLORS, f"{debug['trend_comp']:+.2f}")
        self._spacer(4)
        fuzzy_block("Volatilidade Composta", debug['v'], VOL_COLORS, f"{debug['vol_comp']:.2f}")
        self._spacer(4)

        self._title("④ Ativação das Regras (10 regras)")
        self._divider()
        max_strength = max(g for _, g in rules) if rules else 0
        for label, strength in sorted(rules, key=lambda x: -x[1]):
            is_winner = (strength == max_strength and strength > 0)
            self._rule_row(label, strength, is_winner)
        self._spacer(6)

        self._title("⑤ Filtro de Regime aplicado")
        sf = self._section("")
        self._row(sf, "Regime detectado", regime.upper(),
                  "#00b894" if regime=="trending" else "#fdcb6e")
        raw_lab, _ = classify(score)
        if regime == "ranging" and raw_lab in ("Compra Forte","Venda Forte"):
            self._row(sf, f"  {raw_lab} →", final_label, "#fdcb6e", "rebaixado")
        else:
            self._row(sf, "Sinal mantido", final_label, final_color)
        self._spacer(4)

        self._title("⑥ Defuzzificação → Score Final")
        sd = self._section("Centro de Gravidade sobre área agregada")
        self._row(sd, "Score bruto (centroide)", f"{score:+.2f}", final_color)
        self._row(sd, "Sinal classificado",      final_label,     final_color)
        self._row(sd, "Faixa do sinal",
                  "> +60" if score > 60 else
                  "+20 a +60" if score > 20 else
                  "-20 a +20" if score > -20 else
                  "-60 a -20" if score > -60 else "< -60",
                  final_color)
        self._bar(sd, score, -100, 100, final_color)
        self._spacer(10)


DARK_BG   = "#0b0e14"
CARD_BG   = "#151924"
BORDER    = "#2a2e39"
TEXT_PRI  = "#d1d4dc"
TEXT_SEC  = "#787b86"
ACCENT    = "#2962ff"
FONT_UI   = ("Segoe UI", 9)
FONT_BOLD = ("Segoe UI", 9, "bold")
FONT_HUGE = ("Segoe UI", 28, "bold")
FONT_MONO = ("Consolas", 9)

class FuzzyApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Fuzzion")
        
        # --- INÍCIO DA CONFIGURAÇÃO DA LOGO ---
        try:
            # Pega o caminho absoluto da pasta (funciona no código fonte e no .exe)
            base_path = getattr(sys, '_MEIPASS', os.path.abspath("."))
            logo_path = os.path.join(base_path, 'assets', 'fuzzion.png')
            
            # Carrega a imagem e define como ícone (usando self em vez de root)
            self.logo_img = tk.PhotoImage(file=logo_path) 
            self.iconphoto(False, self.logo_img)
        except Exception as e:
            print(f"Aviso: Não foi possível carregar a logo. Detalhes: {e}")
        # --- FIM DA CONFIGURAÇÃO DA LOGO ---

        self.configure(bg=DARK_BG)
        self.geometry("1400x880")
        self.minsize(1200, 800)

        self._is_dragging    = False
        self._pan_start_x    = None
        self._pan_start_y    = None
        self._pan_start_xlim = None
        self._pan_start_ylim = None
        self._mpl_dates      = np.array([])
        self._cache_data     = None
        self._fibo_clicks    = []
        self._cooldown       = SignalCooldown(2)
        self._rayx_win       = None
        self._last_debug     = None

        self.show_sma7  = tk.BooleanVar(value=True)
        self.show_sma14 = tk.BooleanVar(value=True)
        self.show_sma28 = tk.BooleanVar(value=True)
        self.show_donch = tk.BooleanVar(value=False)
        self.show_fibo  = tk.BooleanVar(value=False)
        self.show_bw    = tk.BooleanVar(value=True)

        self._setup_styles()
        self._build_ui()
        self.after(100, self._fetch_and_analyze)

        
    def _setup_styles(self):
        s = ttk.Style(); s.theme_use("clam")
        s.configure("TCombobox", fieldbackground=CARD_BG, background=CARD_BG,
                    foreground=TEXT_PRI, bordercolor=BORDER, lightcolor=CARD_BG,
                    darkcolor=CARD_BG, arrowcolor=TEXT_SEC, padding=4)
        s.map("TCombobox", fieldbackground=[('readonly',CARD_BG)],
              selectbackground=[('readonly',CARD_BG)],
              selectforeground=[('readonly',TEXT_PRI)])
        self.option_add("*TCombobox*Listbox.background", CARD_BG)
        self.option_add("*TCombobox*Listbox.foreground", TEXT_PRI)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.option_add("*TCombobox*Listbox.font", FONT_UI)

    def _fmt(self, val):
        return f"{val:,.2f}".replace(",","#").replace(".",",").replace("#",".")

    def _build_ui(self):
        hdr = tk.Frame(self, bg=DARK_BG)
        hdr.pack(fill="x", padx=16, pady=(12,6))
        tk.Label(hdr, text="Fuzzion", font=("Segoe UI",14,"bold"),
                 bg=DARK_BG, fg=TEXT_PRI).pack(side="left")
        self.status_lbl = tk.Label(hdr, text="Conectado à Binance API",
                                   font=("Segoe UI",9), bg=DARK_BG, fg="#00b894")
        self.status_lbl.pack(side="left", padx=16)
        tk.Label(hdr, text="SCROLL: Zoom  |  ARRASTAR: Pan  |  DBL-CLICK: Reset",
                 font=("Segoe UI",9), bg=DARK_BG, fg=TEXT_SEC).pack(side="right", padx=16)
        body = tk.Frame(self, bg=DARK_BG)
        body.pack(fill="both", expand=True, padx=12, pady=(0,12))
        self._build_controls(body)
        self._build_charts(body)

    def _build_controls(self, parent):
        panel = tk.Frame(parent, bg=CARD_BG,
                         highlightbackground=BORDER, highlightthickness=1)
        panel.pack(side="left", fill="y", padx=(0,12))
        panel.pack_propagate(False)
        panel.config(width=270)

        def lbl(text, pady=(8,2)):
            tk.Label(panel, text=text, font=FONT_BOLD,
                     bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12, pady=pady)
        def sep():
            tk.Frame(panel, bg=BORDER, height=1).pack(fill="x", padx=12, pady=8)

        lbl("ATIVO", (16,4))
        self.pair_var = tk.StringVar(value="BTCUSDT")
        cb = ttk.Combobox(panel, textvariable=self.pair_var,
                          values=PAIRS, state="readonly", font=FONT_UI)
        cb.pack(fill="x", padx=12)
        cb.bind("<<ComboboxSelected>>", self._fetch_and_analyze)

        lbl("TEMPO GRÁFICO", (12,4))
        self.interval_var = tk.StringVar(value="1h")
        cb2 = ttk.Combobox(panel, textvariable=self.interval_var,
                           values=INTERVALS, state="readonly", font=FONT_UI)
        cb2.pack(fill="x", padx=12)
        cb2.bind("<<ComboboxSelected>>", self._fetch_and_analyze)

        sep()
        lbl("SOBREPOSIÇÕES", (0,4))
        for txt, var in [("SMA 7 Rápida",    self.show_sma7),
                         ("SMA 14 Média",    self.show_sma14),
                         ("SMA 28 Lenta",    self.show_sma28),
                         ("Canais Donchian", self.show_donch),
                         ("BW Regime (área)",self.show_bw)]:
            tk.Checkbutton(panel, text=txt, variable=var, bg=CARD_BG, fg=TEXT_PRI,
                           activebackground=CARD_BG, selectcolor=DARK_BG, font=FONT_UI,
                           command=self._replot_from_cache).pack(anchor="w", padx=12)
        tk.Checkbutton(panel, text="Ferramenta Fibonacci",
                       variable=self.show_fibo, bg=CARD_BG, fg="#f1c40f",
                       activebackground=CARD_BG, selectcolor=DARK_BG,
                       font=FONT_BOLD, command=self._toggle_fibo).pack(
                       anchor="w", padx=12, pady=(6,0))

        sep()
        lbl("ENTRADAS DO MOTOR", (0,2))
        rows = [
            ("RSI Composto", "pesos por TF",          "lbl_rsi"),
            ("Tendência",    "MACD+SMA+Don",           "lbl_trend"),
            ("Volatilidade", "ATR×50%+Vol×50%",        "lbl_vol"),
        ]
        for title, subtitle, attr in rows:
            tk.Label(panel, text=f"{title}  ({subtitle})", font=("Segoe UI",7),
                     bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=14)
            row = tk.Frame(panel, bg=CARD_BG)
            row.pack(fill="x", padx=12, pady=(0,3))
            tk.Label(row, text=title, font=FONT_UI, bg=CARD_BG, fg=TEXT_SEC,
                     width=12, anchor="w").pack(side="left")
            lv = tk.Label(row, text="—", font=FONT_MONO, bg=CARD_BG, fg=ACCENT)
            lv.pack(side="right")
            setattr(self, attr, lv)

        self.regime_lbl = tk.Label(panel, text="Regime: —",
                                   font=("Segoe UI",9,"bold"), bg=CARD_BG, fg=TEXT_SEC)
        self.regime_lbl.pack(anchor="w", padx=12, pady=(4,0))

        sep()
        tk.Label(panel, text="PREÇO ATUAL", font=FONT_BOLD,
                 bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12)
        self.price_lbl = tk.Label(panel, text="—",
                                  font=("Segoe UI",18,"bold"), bg=CARD_BG, fg=TEXT_PRI)
        self.price_lbl.pack(anchor="w", padx=12, pady=(0,10))
        tk.Label(panel, text="SCORE FINAL", font=FONT_BOLD,
                 bg=CARD_BG, fg=TEXT_SEC).pack(anchor="w", padx=12)
        self.score_lbl = tk.Label(panel, text="—",
                                  font=FONT_HUGE, bg=CARD_BG, fg=TEXT_PRI)
        self.score_lbl.pack(anchor="w", padx=12, pady=(2,0))
        self.signal_lbl = tk.Label(panel, text="—",
                                   font=("Segoe UI",13,"bold"), bg=CARD_BG, fg=TEXT_SEC)
        self.signal_lbl.pack(anchor="w", padx=12)
        self.cooldown_lbl = tk.Label(panel, text="",
                                     font=("Segoe UI",8), bg=CARD_BG, fg=TEXT_SEC)
        self.cooldown_lbl.pack(anchor="w", padx=12)

        tk.Frame(panel, bg=BORDER, height=1).pack(fill="x", padx=12, pady=(12,8))
        tk.Button(panel, text="◉  Ver Raio-X do Sinal",
                  font=("Segoe UI", 9, "bold"),
                  bg="#1a2535", fg="#a29bfe",
                  activebackground="#2a3550", activeforeground="#a29bfe",
                  relief="flat", bd=0, cursor="hand2",
                  command=self._open_rayx).pack(fill="x", padx=12, pady=(0,12))

    def _open_rayx(self):
        if self._rayx_win is None or not self._rayx_win.winfo_exists():
            self._rayx_win = RayXWindow(self)
        else:
            self._rayx_win.lift()
        if self._last_debug:
            self._rayx_win.update_data(*self._last_debug)

    def _toggle_fibo(self):
        self._fibo_clicks = []
        self._replot_from_cache()

    def _build_charts(self, parent):
        self.chart_frame = tk.Frame(parent, bg=DARK_BG)
        self.chart_frame.pack(side="left", fill="both", expand=True)

        info = tk.Frame(self.chart_frame, bg=DARK_BG)
        info.pack(side="top", fill="x", pady=(0,4))
        self.chart_title = tk.Label(info, text="Velas Dinâmicas",
                                    font=FONT_BOLD, bg=DARK_BG, fg=TEXT_SEC)
        self.chart_title.pack(side="left", padx=5)
        ohlc_f = tk.Frame(info, bg=DARK_BG)
        ohlc_f.pack(side="right", padx=5)
        self.ohlc_labels = {}
        for lab in ["Abr","Máx.","Mín.","Fch"]:
            tk.Label(ohlc_f, text=lab+":", font=FONT_UI, bg=DARK_BG, fg=TEXT_SEC).pack(side="left")
            vl = tk.Label(ohlc_f, text="—", font=FONT_BOLD, bg=DARK_BG, fg="#00b894")
            vl.pack(side="left", padx=(2,10))
            self.ohlc_labels[lab] = vl

        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(10,8), facecolor=DARK_BG)
        gs = gridspec.GridSpec(4, 2, figure=self.fig,
                               height_ratios=[2.0,0.7,0.9,0.9], hspace=0.45, wspace=0.15)
        self.fig.subplots_adjust(left=0.04, right=0.97, top=0.96, bottom=0.05)
        self.ax_c = self.fig.add_subplot(gs[0,:])
        self.ax_r = self.fig.add_subplot(gs[1,:])
        self.ax_m = self.fig.add_subplot(gs[2,0])
        self.ax_v = self.fig.add_subplot(gs[2,1])
        self.ax_o = self.fig.add_subplot(gs[3,:])

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("scroll_event",         self._on_zoom)
        self.canvas.mpl_connect("button_press_event",   self._on_pan_start)
        self.canvas.mpl_connect("button_release_event", self._on_pan_end)
        self.canvas.mpl_connect("motion_notify_event",  self._on_pan_motion)
        self.canvas.mpl_connect("motion_notify_event",  self._on_hover)
        self.canvas.mpl_connect("axes_leave_event",     self._on_hover_leave)

    def _adj_ylim(self):
        if self._mpl_dates.size == 0: return
        xmin, xmax = self.ax_c.get_xlim()
        mask = (self._mpl_dates >= xmin) & (self._mpl_dates <= xmax)
        if np.any(mask):
            mn, mx = self._lows[mask].min(), self._highs[mask].max()
            rng = (mx-mn) or mn*0.01
            self.ax_c.set_ylim(mn-rng*0.05, mx+rng*0.05)

    def _on_zoom(self, event):
        if event.inaxes != self.ax_c: return
        sc = 1.15; cur = self.ax_c.get_xlim()
        xd = event.xdata or (cur[0]+cur[1])/2
        f  = 1/sc if event.button=='up' else sc
        self.ax_c.set_xlim(xd-(xd-cur[0])*f, xd+(cur[1]-xd)*f)
        self.ax_r.set_xlim(*self.ax_c.get_xlim())
        self._adj_ylim(); self._replot_from_cache(); self.canvas.draw_idle()

    def _on_pan_start(self, event):
        if event.inaxes != self.ax_c: return
        if event.dblclick:
            self._adj_ylim(); self._replot_from_cache(); self.canvas.draw_idle(); return
        if event.button == 1:
            if self.show_fibo.get() and len(self._fibo_clicks) < 2:
                self._fibo_clicks.append(np.argmin(np.abs(self._mpl_dates-event.xdata)))
                self._replot_from_cache(); return
            self._is_dragging = True
            self._pan_start_x, self._pan_start_y = event.x, event.y
            self._pan_start_xlim = self.ax_c.get_xlim()
            self._pan_start_ylim = self.ax_c.get_ylim()

    def _on_pan_end(self, event):
        if self._is_dragging:
            self._is_dragging = False; self._replot_from_cache()

    def _on_pan_motion(self, event):
        if not self._is_dragging or event.inaxes != self.ax_c: return
        bb = self.ax_c.get_window_extent()
        dx = ((event.x-self._pan_start_x)/bb.width)*(self._pan_start_xlim[1]-self._pan_start_xlim[0])
        dy = ((event.y-self._pan_start_y)/bb.height)*(self._pan_start_ylim[1]-self._pan_start_ylim[0])
        self.ax_c.set_xlim(self._pan_start_xlim[0]-dx, self._pan_start_xlim[1]-dx)
        self.ax_c.set_ylim(self._pan_start_ylim[0]-dy, self._pan_start_ylim[1]-dy)
        self.ax_r.set_xlim(*self.ax_c.get_xlim()); self.canvas.draw_idle()

    def _on_hover(self, event):
        if not event.inaxes or event.inaxes != self.ax_c or \
           self._mpl_dates.size==0 or not self._cache_data: return
        idx = np.argmin(np.abs(self._mpl_dates-event.xdata))
        op, cl = self._cache_data[2][idx], self._cache_data[3][idx]
        c = "#00b894" if cl>=op else "#ff7675"
        self.ohlc_labels["Abr"].config( text=self._fmt(op),              fg=c)
        self.ohlc_labels["Máx."].config(text=self._fmt(self._highs[idx]),fg=c)
        self.ohlc_labels["Mín."].config(text=self._fmt(self._lows[idx]), fg=c)
        self.ohlc_labels["Fch"].config( text=self._fmt(cl),              fg=c)

    def _on_hover_leave(self, event):
        for l in self.ohlc_labels.values(): l.config(text="—", fg="#00b894")

    def _fetch_and_analyze(self, *_):
        self.status_lbl.config(text="● Carregando...", fg="#fdcb6e")
        self._cooldown = SignalCooldown(get_cooldown(self.interval_var.get()))
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            self.chart_title.config(
                text=f"Velas Dinâmicas — {self.pair_var.get()} [{self.interval_var.get()}]")
            res = compute_indicators(self.pair_var.get(), self.interval_var.get())
            self.after(0, lambda: self._on_data(*res))
        except Exception as e:
            self.after(0, lambda err=e:
                self.status_lbl.config(text=f"✗ Erro: {str(err)[:50]}", fg="#ff7675"))

    def _on_data(self, macd_norm, vol_ratio, atr_norm, rsi_div,
                 dates, opens, highs, lows, closes, volumes,
                 rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28, don_up, don_low):
        self._mpl_dates = mdates.date2num(dates)
        self._highs, self._lows = highs, lows
        interval = self.interval_var.get()

        self._cache_data = (macd_norm, vol_ratio, atr_norm, rsi_div,
                            opens, closes, rsi_6, rsi_12, rsi_24,
                            sma_7, sma_14, sma_28, don_up, don_low,
                            closes, volumes, highs, lows)
        self._fibo_clicks = []
        self.price_lbl.config(text=self._fmt(closes[-1]))
        self.status_lbl.config(text=f"✓ {datetime.now().strftime('%H:%M:%S')}", fg="#00b894")

        rsi_c, trend_c, vol_c = calculate_composite_variables(
            rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28,
            closes, don_up, don_low, macd_norm, vol_ratio, atr_norm, rsi_div, interval)

        self.lbl_rsi.config(text=f"{rsi_c:.1f}")
        self.lbl_trend.config(text=f"{trend_c:+.2f}")
        self.lbl_vol.config(text=f"{vol_c:.2f}")

        regime, bw_c, bw_t = get_market_regime(don_up, don_low)
        reg_color = "#fdcb6e" if regime == "ranging" else "#00b894"
        self.regime_lbl.config(
            text=f"Regime: {'⚠ LATERAL' if regime=='ranging' else '✓ TRENDING'}  BW:{bw_c:.3f}",
            fg=reg_color)

        rules = apply_rules(rsi_c, trend_c, vol_c)
        score, aggregated = defuzzify(rules)
        raw_label, raw_color = classify(score)
        filtered_label, filtered_score = apply_regime_filter(raw_label, score, regime)
        filtered_color = classify_color(filtered_label)
        final_label, final_score, final_color = self._cooldown.update(
            filtered_label, filtered_score, filtered_color)

        cd_n = get_cooldown(interval)
        cooldown_txt = ""
        if final_label != filtered_label:
            cooldown_txt = f"⏳ Cooldown: aguardando {cd_n}c p/ '{filtered_label}'"

        self.score_lbl.config(text=f"{final_score:+.1f}", fg=final_color)
        self.signal_lbl.config(text=final_label, fg=final_color)
        self.cooldown_lbl.config(text=cooldown_txt)

        debug = collect_debug_data(
            rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28,
            closes, don_up, don_low, macd_norm, vol_ratio, atr_norm, rsi_div, interval)
        self._last_debug = (debug, rules, score, final_label, final_color,
                            self.pair_var.get(), interval)
        if self._rayx_win and self._rayx_win.winfo_exists():
            self._rayx_win.update_data(*self._last_debug)

        self._draw_charts(rsi_c, trend_c, vol_c, aggregated,
                          score, final_score, final_color, don_up, don_low)

    def _replot_from_cache(self):
        if not self._cache_data: return
        (macd_norm, vol_ratio, atr_norm, rsi_div,
         opens, closes, rsi_6, rsi_12, rsi_24,
         sma_7, sma_14, sma_28, don_up, don_low,
         closes_full, volumes, highs, lows) = self._cache_data
        interval = self.interval_var.get()
        rsi_c, trend_c, vol_c = calculate_composite_variables(
            rsi_6, rsi_12, rsi_24, sma_7, sma_14, sma_28,
            closes_full, don_up, don_low, macd_norm, vol_ratio, atr_norm, rsi_div, interval)
        try:    score = float(self.score_lbl.cget("text"))
        except: score = 0.0
        color = self.signal_lbl.cget("fg")
        rules = apply_rules(rsi_c, trend_c, vol_c)
        _, agg = defuzzify(rules)
        kv = (self.ax_c.get_xlim(), self.ax_c.get_ylim())
        self._draw_charts(rsi_c, trend_c, vol_c, agg, score, score, color,
                          don_up, don_low, keep_view=kv)

    def _fax(self, ax, bg=CARD_BG):
        ax.clear(); ax.set_facecolor(bg)
        ax.tick_params(colors=TEXT_SEC, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, alpha=0.3)

    def _draw_charts(self, rsi_c, trend_c, vol_c, aggregated,
                     raw_score, disp_score, score_color,
                     don_up, don_low, keep_view=None):
        cd = self._cache_data
        if not cd: return
        (macd_norm, vol_ratio, atr_norm, rsi_div,
         opens, closes, rsi_6, rsi_12, rsi_24,
         sma_7, sma_14, sma_28, _du, _dl,
         closes_full, volumes, highs, lows) = cd

        ax_c = self.ax_c; self._fax(ax_c, DARK_BG)
        colors_c = np.where(closes >= opens, "#00b894", "#ff7675")
        width = np.min(np.diff(self._mpl_dates))*0.6 if len(self._mpl_dates)>1 else 0.02
        ax_c.vlines(self._mpl_dates, self._lows, self._highs, colors=colors_c, lw=1.2)
        ax_c.bar(self._mpl_dates, closes-opens, bottom=opens, color=colors_c,
                 width=width, edgecolor=colors_c, lw=0)

        if self.show_sma7.get():
            ax_c.plot(self._mpl_dates, sma_7,  "#fdcb6e", lw=1.2,
                      label=f"SMA 7 ({self._fmt(sma_7[-1])})")
        if self.show_sma14.get():
            ax_c.plot(self._mpl_dates, sma_14, "#e056fd", lw=1.2,
                      label=f"SMA 14 ({self._fmt(sma_14[-1])})")
        if self.show_sma28.get():
            ax_c.plot(self._mpl_dates, sma_28, "#0984e3", lw=1.2,
                      label=f"SMA 28 ({self._fmt(sma_28[-1])})")
        if self.show_donch.get():
            ax_c.plot(self._mpl_dates, don_up,  "#00b894", lw=1, ls="--", alpha=0.5)
            ax_c.plot(self._mpl_dates, don_low, "#ff7675", lw=1, ls="--", alpha=0.5)
            ax_c.fill_between(self._mpl_dates, don_low, don_up, color=ACCENT, alpha=0.05)

        if self.show_bw.get():
            bw = calc_donchian_bandwidth(don_up, don_low)
            if len(bw) >= 50:
                bw_thresh = np.percentile(bw[-50:], 60)
                ranging_mask = bw < bw_thresh
                in_range = False; start_i = 0
                for i in range(len(ranging_mask)):
                    if ranging_mask[i] and not in_range:
                        in_range = True; start_i = i
                    elif not ranging_mask[i] and in_range:
                        in_range = False
                        ax_c.axvspan(self._mpl_dates[start_i], self._mpl_dates[i],
                                     color="#fdcb6e", alpha=0.07, zorder=0)
                if in_range:
                    ax_c.axvspan(self._mpl_dates[start_i], self._mpl_dates[-1],
                                 color="#fdcb6e", alpha=0.07, zorder=0)

        if self.show_fibo.get() and len(self._highs)>0:
            if len(self._fibo_clicks)==0:
                ax_c.text(0.01,0.95,"FIBONACCI: Clique no PONTO 1",
                          transform=ax_c.transAxes, color="#f1c40f",
                          fontsize=10, fontweight="bold", zorder=5)
            elif len(self._fibo_clicks)==1:
                ax_c.text(0.01,0.95,"FIBONACCI: Clique no PONTO 2",
                          transform=ax_c.transAxes, color="#f1c40f",
                          fontsize=10, fontweight="bold", zorder=5)
                ax_c.axvline(self._mpl_dates[self._fibo_clicks[0]],
                             color="#f1c40f", ls=":", lw=1.5, alpha=0.8)
            elif len(self._fibo_clicks)==2:
                ia,ib = sorted(self._fibo_clicks)
                if ia==ib: ib+=1
                im = ia+np.argmax(self._highs[ia:ib+1])
                il = ia+np.argmin(self._lows[ia:ib+1])
                is_=min(im,il); ie=max(im,il)
                ps = self._highs[is_] if is_==im else self._lows[is_]
                pe = self._lows[ie]   if ie==il  else self._highs[ie]
                ax_c.plot([self._mpl_dates[is_],self._mpl_dates[ie]],[ps,pe],
                          "#d1d4dc", ls="--", lw=1.5, alpha=0.6, zorder=2)
                ratios  = [0.0,0.236,0.382,0.5,0.618,0.786,1.0]
                rcolors = ["#787b86","#ff7675","#fdcb6e","#00b894","#0984e3","#e056fd","#787b86"]
                diff    = ps-pe
                xmx = ax_c.get_xlim()[1] if keep_view else self._mpl_dates[-1]+width*20
                for i in range(len(ratios)-1):
                    v1=pe+diff*ratios[i]; v2=pe+diff*ratios[i+1]; c=rcolors[i]
                    ax_c.axhspan(v1,v2,color=c,alpha=0.10,zorder=1)
                    ax_c.axhline(v1,color=c,lw=1.2,alpha=0.8,zorder=2)
                    ax_c.text(xmx,v1,f" {ratios[i]} ({self._fmt(v1)})",color=c,
                              va="center",ha="left",fontsize=9,fontweight="bold",zorder=3)
                vl=pe+diff*1.0
                ax_c.axhline(vl,color=rcolors[-1],lw=1.2,alpha=0.8,zorder=2)
                ax_c.text(xmx,vl,f" 1.0 ({self._fmt(vl)})",color=rcolors[-1],
                          va="center",ha="left",fontsize=9,fontweight="bold",zorder=3)
                ax_c.text(0.01,0.95,"FIBO ATIVO",transform=ax_c.transAxes,
                          color="#00b894",fontsize=9,fontweight="bold",zorder=5)

        if any([self.show_sma7.get(), self.show_sma14.get(), self.show_sma28.get()]):
            ax_c.legend(fontsize=8, loc="upper right", frameon=False, labelcolor=TEXT_PRI)

        iv = self.interval_var.get()
        locator = mdates.AutoDateLocator()
        fmt_str = '%d/%m %H:%M' if iv != "1d" else '%d/%m/%Y'
        ax_c.xaxis.set_major_locator(locator)
        ax_c.xaxis.set_major_formatter(mdates.DateFormatter(fmt_str))
        ax_c.tick_params(axis='x', rotation=0, labelbottom=True)

        if keep_view:
            ax_c.set_xlim(keep_view[0]); ax_c.set_ylim(keep_view[1])
        else:
            vis = min(60, len(self._mpl_dates))
            ax_c.set_xlim(self._mpl_dates[-vis], self._mpl_dates[-1]+width*20)
            self._adj_ylim()

        # RSI
        ax_r=self.ax_r; self._fax(ax_r)
        ax_r.set_title(f"RSI Oscillator  |  Divergência: {rsi_div:+.2f}",
                       color=TEXT_SEC, fontsize=9, loc='left', pad=6, fontweight='bold')
        ax_r.axhline(70, color="#ff7675", lw=1, ls="--", alpha=0.5)
        ax_r.axhline(30, color="#00b894", lw=1, ls="--", alpha=0.5)
        ax_r.axhline(rsi_c, color="white", lw=1, ls=":", alpha=0.4,
                     label=f"RSI Comp: {rsi_c:.1f}")
        ax_r.plot(self._mpl_dates, rsi_6,  "#fdcb6e", lw=1.2, label=f"RSI 6: {rsi_6[-1]:.1f}")
        ax_r.plot(self._mpl_dates, rsi_12, "#e056fd", lw=1.2, label=f"RSI 12: {rsi_12[-1]:.1f}")
        ax_r.plot(self._mpl_dates, rsi_24, "#0984e3", lw=1.2, label=f"RSI 24: {rsi_24[-1]:.1f}")
        w6, w12, w24 = RSI_WEIGHTS.get(iv, (0.50, 0.30, 0.20))
        ax_r.legend(fontsize=8, loc="upper left", frameon=False, labelcolor=TEXT_PRI, ncol=4,
                    title=f"pesos {iv}: RSI6×{w6:.0%} RSI12×{w12:.0%} RSI24×{w24:.0%}",
                    title_fontsize=7)
        ax_r.set_ylim(5,95); ax_r.set_xticklabels([]); ax_r.set_xlim(ax_c.get_xlim())

        # Tendência
        w_macd,w_sma,w_don = TIMEFRAME_WEIGHTS.get(iv,(0.50,0.40,0.10))
        ax_m=self.ax_m; self._fax(ax_m)
        ax_m.set_title(f"Tendência  MACD×{w_macd:.0%}  SMA×{w_sma:.0%}  Don×{w_don:.0%}",
                       color=TEXT_SEC, fontsize=9, loc='left', pad=6, fontweight='bold')
        ax_m.set_title(f"{trend_c:+.2f}", color=TEXT_PRI,
                       fontsize=10, loc='right', pad=6, fontweight='bold')
        ax_m.plot(x_macd, macd_sets["Negativo"], "#ff7675", lw=1.5)
        ax_m.plot(x_macd, macd_sets["Neutro"],   "#787b86", lw=1.5)
        ax_m.plot(x_macd, macd_sets["Positivo"], "#00b894", lw=1.5)
        ax_m.axvline(trend_c, color="white", lw=1.5, ls="--", alpha=0.8)
        ax_m.set_ylim(-0.05,1.2)

        # Volatilidade
        ax_v=self.ax_v; self._fax(ax_v)
        ax_v.set_title("Volatilidade  ATR×50%  Vol×50%",
                       color=TEXT_SEC, fontsize=9, loc='left', pad=6, fontweight='bold')
        ax_v.set_title(f"{vol_c:.2f}", color=TEXT_PRI,
                       fontsize=10, loc='right', pad=6, fontweight='bold')
        ax_v.plot(x_vol, vol_sets["Baixo"],  "#ff7675", lw=1.5, label="Baixo")
        ax_v.plot(x_vol, vol_sets["Normal"], "#787b86", lw=1.5, label="Normal")
        ax_v.plot(x_vol, vol_sets["Alto"],   "#00b894", lw=1.5, label="Alto")
        ax_v.axvline(vol_c, color="white", lw=1.5, ls="--", alpha=0.8)
        ax_v.axvline(float(np.clip(atr_norm*60,0,3))*0.5,
                     color="#74b9ff", lw=1, ls=":", alpha=0.6, label="ATR")
        ax_v.axvline(vol_ratio*0.5,
                     color="#a29bfe", lw=1, ls=":", alpha=0.6, label="Vol")
        ax_v.legend(fontsize=7, frameon=False, labelcolor=TEXT_SEC, loc="upper right")
        ax_v.set_ylim(-0.05,1.2)

        # Output fuzzy
        ax_o=self.ax_o; self._fax(ax_o)
        ax_o.set_title("Membership Functions (Output)",
                       color=TEXT_SEC, fontsize=9, loc='left', pad=6, fontweight='bold')
        cols_out = ["#d63031","#ff7675","#fdcb6e","#55efc4","#00b894"]
        for (name,mf),col in zip(trend_sets.items(),cols_out):
            ax_o.plot(x_trend, mf, color=col, lw=1, alpha=0.5, label=name)
        ax_o.fill_between(x_trend, aggregated, color=score_color, alpha=0.3)
        ax_o.plot(x_trend, aggregated, color=score_color, lw=2)
        ax_o.axvline(raw_score, color="#636e72", lw=1.5, ls="--", alpha=0.6,
                     label=f"Raw {raw_score:+.1f}")
        ax_o.axvline(disp_score, color="white", lw=2, ls="--", alpha=0.9,
                     label=f"Final {disp_score:+.1f}")
        ax_o.legend(fontsize=8, loc="upper left", frameon=False,
                    labelcolor=TEXT_SEC, ncol=7)
        ax_o.set_ylim(-0.05,1.2); ax_o.set_xlim(-105,105)
        self.canvas.draw()


if __name__ == "__main__":
    try:
        app = FuzzyApp()
        app.mainloop()
    except KeyboardInterrupt:
        pass