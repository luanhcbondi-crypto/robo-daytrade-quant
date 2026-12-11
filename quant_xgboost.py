"""Pipeline Real de Machine Learning Quantitativo com XGBoost (Zero Data Leakage).

Princípios estritos de engenharia financeira implementados neste módulo:
1. Separação estrita de velas fechadas (`separar_velas_fechadas`): velas ainda em formação
   jamais entram na matriz de treino nem no vetor de inferência do modelo.
2. Paridade 100% Treino-Inferência: uma única função causal (`extrair_matriz_features_causais` /
   `extrair_vetor_features_fechadas`) gera as mesmas 21 features estacionárias na mesma ordem,
   preservando `np.nan` nativo para o algoritmo sparsity-aware do XGBoost (zero imputação global).
3. Rotulagem Triple-Barrier realista (`rotular_triple_barrier_causal`): entrada em `open[t+1]`,
   contabilização integral de perdas por gap de abertura (`< -1.0R`), desempate intrabar pessimista
   (se a mesma barra viola Stop e Alvo, prevalece Stop) e desconto explícito de custos (`custo_r`).
4. Validação Temporal Purgada e Embargada (`gerar_splits_purged_walk_forward`): divisão por
   quantis temporais globais (evita vazamento temporal entre ativos distintos), com `purge` igual
   ao horizonte do rótulo e `embargo` temporal (proibido `shuffle=True` ou `KFold` aleatório).
5. Calibração de probabilidades Platt Scaling ajustada exclusivamente em predições Out-of-Sample
   dos folds Walk-Forward, serialização nativa `.ubj` + manifesto `.meta.json` e explicabilidade
   real via TreeSHAP nativo (`pred_contribs=True`).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from macro_engine import (
    CACHE_MACRO_PATH,
    MACRO_FEATURE_NAMES,
    PainelMacro10Anos,
    _desserializar_painel,
    extrair_vetor_features_macro_asof,
)

try:
    import xgboost as xgb

    TEM_XGBOOST_REAL = True
except Exception:  # pragma: no cover
    xgb = None  # type: ignore[assignment]
    TEM_XGBOOST_REAL = False

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    TEM_SKLEARN = True
except Exception:  # pragma: no cover
    LogisticRegression = None  # type: ignore[assignment]
    brier_score_loss = None  # type: ignore[assignment]
    log_loss = None  # type: ignore[assignment]
    roc_auc_score = None  # type: ignore[assignment]
    TEM_SKLEARN = False

logger = logging.getLogger("RoboMagnataXGB")

FEATURE_SCHEMA_VERSION = "xgb-quant-v2.0"
MIN_WARMUP_BARS = 205
MIN_OOS_ROC_AUC = 0.510
TIMEFRAMES_COMPATIVEIS_MODELO_DIARIO: Tuple[str, ...] = ("4h", "1d", "1w")

TECHNICAL_FEATURE_NAMES: Tuple[str, ...] = (
    "ret_1_atr",
    "ret_3_atr",
    "ret_5_atr",
    "ret_10_atr",
    "ret_20_atr",
    "dist_ema9_atr",
    "dist_ema21_atr",
    "dist_sma50_atr",
    "dist_sma200_atr",
    "spread_ema9_21_atr",
    "spread_ema21_sma200_atr",
    "rsi_14",
    "delta_rsi_3",
    "macd_hist_atr",
    "adx_14",
    "di_spread",
    "candle_body_ratio",
    "wick_asymmetry",
    "atr_pct_close",
    "vol_rel_20",
    "pos_canal_45",
)

FEATURE_NAMES: Tuple[str, ...] = TECHNICAL_FEATURE_NAMES + MACRO_FEATURE_NAMES

LABELS_FEATURES_PT: Dict[str, str] = {
    "ret_1_atr": "Impulso 1 barra/ATR",
    "ret_3_atr": "Retorno 3 barras/ATR",
    "ret_5_atr": "Retorno 5 barras/ATR",
    "ret_10_atr": "Retorno 10 barras/ATR",
    "ret_20_atr": "Tendência 20 barras/ATR",
    "dist_ema9_atr": "Distância EMA9/ATR",
    "dist_ema21_atr": "Distância EMA21/ATR",
    "dist_sma50_atr": "Distância SMA50/ATR",
    "dist_sma200_atr": "Regime SMA200/ATR",
    "spread_ema9_21_atr": "Alinhamento EMA9-EMA21",
    "spread_ema21_sma200_atr": "Estrutura EMA21-SMA200",
    "rsi_14": "RSI(14) Wilder",
    "delta_rsi_3": "Aceleração RSI",
    "macd_hist_atr": "Histograma MACD/ATR",
    "adx_14": "Força Direcional ADX(14)",
    "di_spread": "Dominância DI+/DI-",
    "candle_body_ratio": "Corpo Real da Vela",
    "wick_asymmetry": "Assimetria de Pavios",
    "atr_pct_close": "Regime de Volatilidade ATR%",
    "vol_rel_20": "Volume Relativo 20p",
    "pos_canal_45": "Posição no Canal 45p",
    "macro_impulso_selic_63d": "Impulso Ciclo Selic 63d",
    "macro_aceleracao_ipca_6m": "Tendência IPCA 6m",
    "macro_choque_us10y_20d_z": "Choque Treasury 10Y 20d",
    "macro_inclinacao_curva_20d": "Inclinação Curva US 10Y-2Y",
    "macro_impulso_fed_63d": "Impulso Ciclo Fed 63d",
    "macro_vix_zscore_60d": "Estresse Global VIX (Z)",
    "macro_dxy_ret_20d_z": "Pressão Dólar DXY 20d",
    "cross_alpha_bench_20d": "Alpha vs Benchmark 20d",
}

DURACAO_INTERVALO_SEGUNDOS: Dict[str, int] = {
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
    "1w": 604800,
}

MODELS_DIR_DEFAULT = Path(__file__).resolve().parent / "models"
_CACHE_MODELOS_CARREGADOS: Dict[str, Tuple[Any, Dict[str, Any]]] = {}


@dataclass(frozen=True)
class PredicaoXGBoostReal:
    disponivel: bool
    prob_vitoria_calibrada: float
    prob_alta_pct: float
    sinal_label: str
    fator_chave_shap: str
    modelo_id: str
    oos_roc_auc: float = 0.5
    oos_brier: float = 0.25
    avg_win_liquido_r: float = 1.4
    avg_loss_liquido_r: float = 1.05


# ==============================================================================
# 1. SEPARAÇÃO ESTRITA DE VELAS FECHADAS E VALIDAÇÃO DE FRESCOR (ANTI-LEAKAGE)
# ==============================================================================
def duracao_intervalo_segundos(intervalo: str) -> int:
    tf = (intervalo or "1d").strip().lower()
    return DURACAO_INTERVALO_SEGUNDOS.get(tf, 86400)


def separar_velas_fechadas(
    velas: Sequence[Tuple[float, float, float, float, float, float]],
    intervalo: str = "1d",
    agora_utc_ts: Optional[float] = None,
) -> Tuple[List[Tuple[float, float, float, float, float, float]], Optional[Tuple[float, float, float, float, float, float]]]:
    """Separa velas históricas definitivamente fechadas de eventual candle atual em formação.

    Se `velas[-1]` abriu em `ts_open` e `agora_utc_ts < ts_open + duracao_intervalo`,
    a última vela ainda está aberta (sujeita a repainting intrabar) e é isolada fora da lista fechada.
    """
    if not velas:
        return [], None
    now_ts = float(agora_utc_ts) if agora_utc_ts is not None else dt.datetime.now(dt.timezone.utc).timestamp()
    dur_s = float(duracao_intervalo_segundos(intervalo))
    ult = velas[-1]
    ts_ult = float(ult[0])
    if ts_ult > 0.0 and now_ts < (ts_ult + dur_s - 2.0):
        return list(velas[:-1]), ult
    return list(velas), None


def verificar_frescor_velas(
    velas: Sequence[Tuple[float, float, float, float, float, float]],
    intervalo: str = "1d",
    screener: str = "brazil",
    agora_utc_ts: Optional[float] = None,
) -> Tuple[bool, str]:
    """Verifica se a série OHLCV não está congelada/defasada antes de autorizar alertas."""
    if not velas:
        return False, "Sem velas disponíveis."
    ts_ult = float(velas[-1][0])
    if ts_ult <= 0:
        return False, "Timestamp da última vela inválido."
    now_ts = float(agora_utc_ts) if agora_utc_ts is not None else dt.datetime.now(dt.timezone.utc).timestamp()
    atraso_s = max(0.0, now_ts - ts_ult)
    dur_s = float(duracao_intervalo_segundos(intervalo))

    if (screener or "").lower() == "crypto":
        limite_s = max(dur_s * 3.2, 7200.0)
    else:
        # Mercados com fim de semana e feriados (B3, Forex, Metais): tolera até ~5,5 dias corridos
        limite_s = max(dur_s * 4.5, 5.5 * 86400.0)

    if atraso_s > limite_s:
        horas = atraso_s / 3600.0
        return False, f"Dados defasados ({horas:.1f}h desde a última vela)."
    return True, "OK"


# ==============================================================================
# 2. SÉRIES CAUSAIS EXATAS DE INDICADORES (PARIDADE HISTÓRICO / TEMPO REAL)
# ==============================================================================
def calc_ema_serie_causal(valores: Sequence[float], periodo: int) -> List[float]:
    n = len(valores)
    if n == 0:
        return []
    if periodo <= 1:
        return [float(v) for v in valores]
    k = 2.0 / (float(periodo) + 1.0)
    out: List[float] = [0.0] * n
    soma = 0.0
    for i in range(n):
        v = float(valores[i])
        if i < periodo:
            soma += v
            out[i] = soma / float(i + 1)
        else:
            out[i] = v * k + out[i - 1] * (1.0 - k)
    return out


def calc_sma_serie_estrita(valores: Sequence[float], periodo: int) -> List[float]:
    """Calcula SMA(periodo) retornando `math.nan` enquanto `i < periodo - 1` (evita viés de aquecimento)."""
    n = len(valores)
    if n == 0:
        return []
    pref = [0.0] * (n + 1)
    for i in range(n):
        pref[i + 1] = pref[i] + float(valores[i])
    out = [math.nan] * n
    for i in range(periodo - 1, n):
        out[i] = (pref[i + 1] - pref[i + 1 - periodo]) / float(periodo)
    return out


def calc_rsi_wilder_serie_causal(closes: Sequence[float], periodo: int = 14) -> List[float]:
    n = len(closes)
    if n < 2:
        return [50.0] * n
    rsis = [50.0] * n
    ganhos = [0.0] * n
    perdas = [0.0] * n
    for i in range(1, n):
        diff = float(closes[i]) - float(closes[i - 1])
        ganhos[i] = diff if diff > 0.0 else 0.0
        perdas[i] = -diff if diff < 0.0 else 0.0

    p = min(periodo, n - 1)
    avg_gain = sum(ganhos[1 : p + 1]) / float(max(p, 1))
    avg_loss = sum(perdas[1 : p + 1]) / float(max(p, 1))
    rsis[p] = 100.0 if avg_loss <= 1e-12 else (100.0 - (100.0 / (1.0 + avg_gain / avg_loss)))

    for i in range(p + 1, n):
        avg_gain = (avg_gain * (periodo - 1) + ganhos[i]) / float(periodo)
        avg_loss = (avg_loss * (periodo - 1) + perdas[i]) / float(periodo)
        rsis[i] = 100.0 if avg_loss <= 1e-12 else (100.0 - (100.0 / (1.0 + avg_gain / avg_loss)))
    return rsis


def calc_atr_wilder_serie_causal(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    periodo: int = 14,
) -> List[float]:
    n = len(closes)
    if n == 0:
        return []
    trs = [max(float(highs[0]) - float(lows[0]), float(closes[0]) * 0.004)]
    for i in range(1, n):
        h_i, l_i, c_prev = float(highs[i]), float(lows[i]), float(closes[i - 1])
        trs.append(max(h_i - l_i, abs(h_i - c_prev), abs(l_i - c_prev)))

    p = min(periodo, n)
    media_ini = sum(trs[:p]) / float(max(p, 1))
    atrs = [max(media_ini, float(closes[i]) * 0.002) for i in range(p)]
    atr_cur = media_ini
    for i in range(p, n):
        atr_cur = (atr_cur * (periodo - 1) + trs[i]) / float(periodo)
        atrs.append(max(atr_cur, float(closes[i]) * 0.002))
    return atrs


def calc_adx_wilder_serie_causal(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    periodo: int = 14,
) -> Tuple[List[float], List[float], List[float]]:
    """Retorna séries causais completas `(adx_serie, di_plus_serie, di_minus_serie)` em O(N)."""
    n = len(closes)
    adx_s = [20.0] * n
    dip_s = [20.0] * n
    din_s = [20.0] * n
    if n < periodo + 2:
        return adx_s, dip_s, din_s

    trs = [0.0] * n
    pdm = [0.0] * n
    ndm = [0.0] * n
    for i in range(1, n):
        up = float(highs[i]) - float(highs[i - 1])
        dn = float(lows[i - 1]) - float(lows[i])
        pdm[i] = up if (up > dn and up > 0.0) else 0.0
        ndm[i] = dn if (dn > up and dn > 0.0) else 0.0
        trs[i] = max(
            float(highs[i]) - float(lows[i]),
            abs(float(highs[i]) - float(closes[i - 1])),
            abs(float(lows[i]) - float(closes[i - 1])),
        )

    sm_tr = sum(trs[1 : periodo + 1])
    sm_p = sum(pdm[1 : periodo + 1])
    sm_n = sum(ndm[1 : periodo + 1])

    dxs: List[Tuple[int, float]] = []
    for i in range(periodo, n):
        if i > periodo:
            sm_tr = sm_tr - (sm_tr / float(periodo)) + trs[i]
            sm_p = sm_p - (sm_p / float(periodo)) + pdm[i]
            sm_n = sm_n - (sm_n / float(periodo)) + ndm[i]
        di_p = 100.0 * (sm_p / max(sm_tr, 1e-12))
        di_n = 100.0 * (sm_n / max(sm_tr, 1e-12))
        dx = 100.0 * abs(di_p - di_n) / max(di_p + di_n, 1e-12)
        dip_s[i] = di_p
        din_s[i] = di_n
        dxs.append((i, dx))

    if len(dxs) >= periodo:
        adx_cur = sum(val for _, val in dxs[:periodo]) / float(periodo)
        idx_first = dxs[periodo - 1][0]
        adx_s[idx_first] = adx_cur
        for idx_bar, dx_val in dxs[periodo:]:
            adx_cur = (adx_cur * (periodo - 1) + dx_val) / float(periodo)
            adx_s[idx_bar] = adx_cur
    return adx_s, dip_s, din_s


# ==============================================================================
# 3. FUNÇÃO ÚNICA DE ENGENHARIA DE FEATURES ESTACIONÁRIAS (ZERO LEAKAGE)
# ==============================================================================
def extrair_matriz_features_causais(
    velas_fechadas: Sequence[Tuple[float, float, float, float, float, float]],
    painel_macro: Optional[PainelMacro10Anos] = None,
    screener: str = "brazil",
    simbolo: str = "",
    duracao_vela_s: float = 86400.0,
) -> np.ndarray:
    """Extrai matriz `(N, 29)` estritamente causal: a linha `t` depende SOMENTE de dados conhecidos até o fechamento de `t`."""
    n = len(velas_fechadas)
    n_feat = len(FEATURE_NAMES)
    X = np.full((n, n_feat), np.nan, dtype=np.float32)
    if n < 25:
        return X

    tss_open = [float(v[0]) for v in velas_fechadas]
    opens = [float(v[1]) for v in velas_fechadas]
    highs = [float(v[2]) for v in velas_fechadas]
    lows = [float(v[3]) for v in velas_fechadas]
    closes = [float(v[4]) for v in velas_fechadas]
    vols = [max(0.0, float(v[5])) for v in velas_fechadas]

    ema9 = calc_ema_serie_causal(closes, 9)
    ema12 = calc_ema_serie_causal(closes, 12)
    ema21 = calc_ema_serie_causal(closes, 21)
    ema26 = calc_ema_serie_causal(closes, 26)
    macd_line = [a - b for a, b in zip(ema12, ema26)]
    macd_sig = calc_ema_serie_causal(macd_line, 9)
    sma50 = calc_sma_serie_estrita(closes, 50)
    sma200 = calc_sma_serie_estrita(closes, 200)
    sma_vol20 = calc_sma_serie_estrita(vols, 20)

    rsi14 = calc_rsi_wilder_serie_causal(closes, 14)
    atr14 = calc_atr_wilder_serie_causal(highs, lows, closes, 14)
    adx14, dip14, din14 = calc_adx_wilder_serie_causal(highs, lows, closes, 14)

    sqrt3 = math.sqrt(3.0)
    sqrt5 = math.sqrt(5.0)
    sqrt10 = math.sqrt(10.0)
    sqrt20 = math.sqrt(20.0)

    for t in range(20, n):
        c_t = closes[t]
        o_t = opens[t]
        h_t = highs[t]
        l_t = lows[t]
        atr_t = max(atr14[t], c_t * 1e-4, 1e-9)
        amp_vela = max(h_t - l_t, 1e-9)

        j0 = max(0, t - 44)
        max_45 = max(highs[j0 : t + 1])
        min_45 = min(lows[j0 : t + 1])

        s50_t = sma50[t]
        s200_t = sma200[t]
        svol_t = sma_vol20[t]

        dist_s50 = ((c_t - s50_t) / atr_t) if not math.isnan(s50_t) else math.nan
        dist_s200 = ((c_t - s200_t) / atr_t) if not math.isnan(s200_t) else math.nan
        sp_21_200 = ((ema21[t] - s200_t) / atr_t) if not math.isnan(s200_t) else math.nan
        vol_rel = (vols[t] / svol_t) if (not math.isnan(svol_t) and svol_t > 0.0 and vols[t] > 0.0) else math.nan

        pavio_inf = min(o_t, c_t) - l_t
        pavio_sup = h_t - max(o_t, c_t)

        ts_close_t = (tss_open[t] + duracao_vela_s) if tss_open[t] > 86400.0 else 0.0
        feats_macro = extrair_vetor_features_macro_asof(
            painel=painel_macro,
            ts_vela_fechada=ts_close_t,
            close_t=c_t,
            close_t_20=closes[t - 20],
            atr_t=atr_t,
            screener=screener,
            simbolo=simbolo,
        )

        linha = (
            (c_t - closes[t - 1]) / atr_t,
            (c_t - closes[t - 3]) / (atr_t * sqrt3),
            (c_t - closes[t - 5]) / (atr_t * sqrt5),
            (c_t - closes[t - 10]) / (atr_t * sqrt10),
            (c_t - closes[t - 20]) / (atr_t * sqrt20),
            (c_t - ema9[t]) / atr_t,
            (c_t - ema21[t]) / atr_t,
            dist_s50,
            dist_s200,
            (ema9[t] - ema21[t]) / atr_t,
            sp_21_200,
            rsi14[t],
            rsi14[t] - rsi14[t - 3],
            (macd_line[t] - macd_sig[t]) / atr_t,
            adx14[t],
            dip14[t] - din14[t],
            (c_t - o_t) / amp_vela,
            (pavio_inf - pavio_sup) / amp_vela,
            atr_t / max(c_t, 1e-9),
            vol_rel,
            (c_t - min_45) / max(max_45 - min_45, atr_t, 1e-9),
        ) + feats_macro
        X[t, :] = [np.nan if (math.isnan(val) or math.isinf(val)) else val for val in linha]

    return X


def extrair_vetor_features_fechadas(
    velas_fechadas: Sequence[Tuple[float, float, float, float, float, float]],
    idx_t: Optional[int] = None,
    painel_macro: Optional[PainelMacro10Anos] = None,
    screener: str = "brazil",
    simbolo: str = "",
    duracao_vela_s: float = 86400.0,
) -> np.ndarray:
    """Extrai o vetor `(1, 29)` na barra fechada `idx_t` truncando fisicamente o futuro `> idx_t`."""
    if not velas_fechadas:
        return np.full((1, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    t_alvo = (len(velas_fechadas) - 1) if idx_t is None else int(idx_t)
    if t_alvo < 20 or t_alvo >= len(velas_fechadas):
        return np.full((1, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    recorte_causal = velas_fechadas[: t_alvo + 1]
    mat = extrair_matriz_features_causais(
        recorte_causal,
        painel_macro=painel_macro,
        screener=screener,
        simbolo=simbolo,
        duracao_vela_s=duracao_vela_s,
    )
    return mat[-1:, :].copy()


# ==============================================================================
# 4. ROTULAGEM TRIPLE-BARRIER COM GAPS REAIS, ENTRADA EM OPEN[t+1] E CUSTOS
# ==============================================================================
def simular_trade_triple_barrier(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    atr14: Sequence[float],
    idx_sinal: int,
    direcao: str,
    horizonte_bars: int = 12,
    mult_atr_stop: float = 1.8,
    rr_alvo: float = 1.5,
    custo_r: float = 0.06,
    preco_entrada_limite: Optional[float] = None,
) -> Optional[Tuple[float, float, bool]]:
    """Simula um único trade causal após o fechamento de `idx_sinal`.

    - Se `preco_entrada_limite` for None: entra a mercado em `opens[idx_sinal + 1]` (sem look-ahead!).
    - Se `preco_entrada_limite` for fornecido: aguarda até `min(4, horizonte_bars // 2)` barras para
      verificar se o preço toca o nível de pullback sem antes atingir o alvo sem nós; se não tocar,
      retorna `None` (ordem limite não executada).
    - Contabiliza integralmente perdas de gap na abertura (`< -1.0R`) e aplica regra pessimista intrabar
      (se a mesma vela tocar Stop e Alvo, prevalece Stop).
    Retorna `(retorno_liquido_r, mae_r, teve_violinada)` ou `None` se não executado.
    """
    n = len(closes)
    if idx_sinal + 1 >= n:
        return None

    eh_compra = direcao.strip().upper() == "COMPRA"
    atr_decisao = max(float(atr14[idx_sinal]), float(closes[idx_sinal]) * 0.002, 1e-9)

    bar_inicio = idx_sinal + 1
    if preco_entrada_limite is None:
        ent = float(opens[bar_inicio])
        if ent <= 0:
            return None
        r_unit = max(atr_decisao * mult_atr_stop, ent * 0.008)
        j_start = bar_inicio
    else:
        ent = float(preco_entrada_limite)
        if ent <= 0:
            return None
        r_unit = max(atr_decisao * mult_atr_stop, ent * 0.008)
        janela_fill = min(n - 1, idx_sinal + max(2, min(5, horizonte_bars // 2)))
        bar_fill: Optional[int] = None
        for jf in range(bar_inicio, janela_fill + 1):
            if eh_compra and float(lows[jf]) <= ent:
                # Se já abriu em gap abaixo do stop do pullback, preenche na abertura piorada ou no limite
                ent = min(ent, float(opens[jf])) if float(opens[jf]) < ent else ent
                bar_fill = jf
                break
            if (not eh_compra) and float(highs[jf]) >= ent:
                ent = max(ent, float(opens[jf])) if float(opens[jf]) > ent else ent
                bar_fill = jf
                break
        if bar_fill is None:
            return None
        j_start = bar_fill

    stop_price = (ent - r_unit) if eh_compra else (ent + r_unit)
    alvo_price = (ent + rr_alvo * r_unit) if eh_compra else (ent - rr_alvo * r_unit)

    mae_r = 0.0
    ret_bruto_r: Optional[float] = None
    j_end = min(n - 1, j_start + horizonte_bars - 1)

    for j in range(j_start, j_end + 1):
        o_j = float(opens[j])
        h_j = float(highs[j])
        l_j = float(lows[j])

        # 1. Verificação de Gap de Abertura (apenas em barras após o preenchimento ou gap imediato)
        if preco_entrada_limite is None or j > j_start:
            if eh_compra:
                if o_j <= stop_price:
                    ret_bruto_r = (o_j - ent) / r_unit  # Pode ser -2.5R em gap real!
                    mae_r = max(mae_r, abs(ret_bruto_r))
                    break
                if o_j >= alvo_price:
                    ret_bruto_r = (o_j - ent) / r_unit
                    break
            else:
                if o_j >= stop_price:
                    ret_bruto_r = (ent - o_j) / r_unit  # Pode ser -2.5R em gap de alta!
                    mae_r = max(mae_r, abs(ret_bruto_r))
                    break
                if o_j <= alvo_price:
                    ret_bruto_r = (ent - o_j) / r_unit
                    break

        # 2. Verificação Intrabar com Desempate Conservador Pessimista (Stop prevalece sobre Alvo)
        if eh_compra:
            adv_r = max(0.0, (ent - l_j) / r_unit)
            bateu_stop = l_j <= stop_price
            bateu_alvo = h_j >= alvo_price
        else:
            adv_r = max(0.0, (h_j - ent) / r_unit)
            bateu_stop = h_j >= stop_price
            bateu_alvo = l_j <= alvo_price

        if bateu_stop:
            ret_bruto_r = -1.0
            mae_r = max(mae_r, 1.0)
            break
        mae_r = max(mae_r, adv_r)
        if bateu_alvo:
            ret_bruto_r = rr_alvo
            break

    if ret_bruto_r is None:
        c_fim = float(closes[j_end])
        ret_bruto_r = ((c_fim - ent) if eh_compra else (ent - c_fim)) / r_unit

    ret_liquido_r = ret_bruto_r - custo_r
    violinada = (ret_liquido_r > 0.0) and (mae_r >= 0.40)
    return ret_liquido_r, mae_r, violinada


def rotular_triple_barrier_causal(
    velas_fechadas: Sequence[Tuple[float, float, float, float, float, float]],
    direcao: str,
    horizonte_bars: int = 12,
    mult_atr_stop: float = 1.8,
    rr_alvo: float = 1.5,
    custo_r: float = 0.06,
    warmup_bars: int = MIN_WARMUP_BARS,
    painel_macro: Optional[PainelMacro10Anos] = None,
    screener: str = "brazil",
    simbolo: str = "",
    intervalo: str = "1d",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Constrói `(X_valid, y_bin, ret_liquido_r, timestamps)` sem vazamento para uma série OHLCV fechada."""
    n = len(velas_fechadas)
    fim_t = n - horizonte_bars - 1
    if fim_t <= warmup_bars:
        return (
            np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float64),
        )

    X_full = extrair_matriz_features_causais(
        velas_fechadas,
        painel_macro=painel_macro,
        screener=screener,
        simbolo=simbolo,
        duracao_vela_s=float(duracao_intervalo_segundos(intervalo)),
    )
    opens = [float(v[1]) for v in velas_fechadas]
    highs = [float(v[2]) for v in velas_fechadas]
    lows = [float(v[3]) for v in velas_fechadas]
    closes = [float(v[4]) for v in velas_fechadas]
    atr14 = calc_atr_wilder_serie_causal(highs, lows, closes, 14)

    xs: List[np.ndarray] = []
    ys: List[int] = []
    rets: List[float] = []
    tss: List[float] = []

    for t in range(warmup_bars, fim_t):
        sim = simular_trade_triple_barrier(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            atr14=atr14,
            idx_sinal=t,
            direcao=direcao,
            horizonte_bars=horizonte_bars,
            mult_atr_stop=mult_atr_stop,
            rr_alvo=rr_alvo,
            custo_r=custo_r,
        )
        if sim is None:
            continue
        ret_liq, _, _ = sim
        xs.append(X_full[t])
        ys.append(1 if ret_liq > 0.0 else 0)
        rets.append(ret_liq)
        tss.append(float(velas_fechadas[t][0]))

    if not xs:
        return (
            np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float64),
        )

    return (
        np.vstack(xs).astype(np.float32),
        np.asarray(ys, dtype=np.int32),
        np.asarray(rets, dtype=np.float32),
        np.asarray(tss, dtype=np.float64),
    )


# ==============================================================================
# 5. VALIDAÇÃO WALK-FORWARD COM PURGING E EMBARGO TEMPORAL (PROIBIDO SHUFFLE)
# ==============================================================================
def gerar_splits_purged_walk_forward(
    timestamps: np.ndarray,
    n_splits: int = 5,
    purge_seconds: float = 13 * 86400.0,
    embargo_seconds: float = 5 * 86400.0,
    min_train_frac: float = 0.35,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Gera splits Walk-Forward (janela expansiva) baseados estritamente em tempo cronológico global.

    - Garante que para todo `i` em `train_idx` e todo `j` em `val_idx`:
      `timestamps[i] <= T_corte - purge_seconds` e `timestamps[j] >= T_corte + embargo_seconds`.
    - Nunca embaralha amostras (`shuffle` inexistente por construção) e impede vazamento cruzado
      entre múltiplos ativos avaliados na mesma data macroeconômica.
    """
    if len(timestamps) < 120:
        return []

    ts_unicos = np.unique(np.sort(timestamps))
    if len(ts_unicos) < (n_splits + 2) * 15:
        return []

    fracs = np.linspace(min_train_frac, 0.98, n_splits + 1)
    limiares_ts = np.quantile(ts_unicos, fracs)

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        t_corte = float(limiares_ts[k])
        t_val_fim = float(limiares_ts[k + 1])

        mask_train = timestamps <= (t_corte - purge_seconds)
        mask_val = (timestamps >= (t_corte + embargo_seconds)) & (timestamps <= t_val_fim)

        idx_train = np.flatnonzero(mask_train)
        idx_val = np.flatnonzero(mask_val)
        if len(idx_train) >= 80 and len(idx_val) >= 25:
            splits.append((idx_train, idx_val))

    return splits


# ==============================================================================
# 6. TREINAMENTO WALK-FORWARD, CALIBRAÇÃO PLATT OOS E SERIALIZAÇÃO (.UBJ + .JSON)
# ==============================================================================
def _sigmoid_estavel(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -18.0, 18.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def ajustar_calibrador_platt_oos(margens_oos: np.ndarray, y_oos: np.ndarray) -> Tuple[float, float]:
    """Ajusta `P(y=1 | m) = sigmoid(a * m + b)` apenas em predições Out-of-Sample."""
    if not TEM_SKLEARN or len(margens_oos) < 50 or len(np.unique(y_oos)) < 2:
        return 1.0, 0.0
    try:
        clf = LogisticRegression(solver="lbfgs", max_iter=300)
        clf.fit(margens_oos.reshape(-1, 1), y_oos)
        a = float(clf.coef_[0][0])
        b = float(clf.intercept_[0])
        # Impõe monotonicidade positiva: margem maior não pode reduzir a probabilidade calibrada
        if a < 0.05:
            return 1.0, 0.0
        return round(a, 6), round(b, 6)
    except Exception:
        return 1.0, 0.0


def treinar_e_serializar_modelo_xgb(
    X: np.ndarray,
    y: np.ndarray,
    ret_liquido_r: np.ndarray,
    timestamps: np.ndarray,
    modelo_id: str,
    direcao: str,
    intervalo: str = "1d",
    horizonte_bars: int = 12,
    rr_alvo: float = 1.5,
    mult_atr_stop: float = 1.8,
    custo_r: float = 0.06,
    models_dir: Path = MODELS_DIR_DEFAULT,
) -> Dict[str, Any]:
    """Executa validação Purged Walk-Forward, calibra probabilidades OOS e serializa `.ubj` + `.meta.json`."""
    if not TEM_XGBOOST_REAL or xgb is None:
        raise RuntimeError("Biblioteca 'xgboost' não está instalada no ambiente.")
    if X.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Dimensão de X ({X.shape[1]}) diverge de FEATURE_NAMES ({len(FEATURE_NAMES)}).")

    # Ordena o painel estritamente por timestamp cronológico
    ordem = np.argsort(timestamps, kind="mergesort")
    X_ord = X[ordem]
    y_ord = y[ordem]
    r_ord = ret_liquido_r[ordem]
    ts_ord = timestamps[ordem]

    dur_s = float(duracao_intervalo_segundos(intervalo))
    purge_s = float(horizonte_bars + 1) * dur_s
    embargo_s = max(5.0 * dur_s, 0.01 * float(ts_ord[-1] - ts_ord[0]))

    splits = gerar_splits_purged_walk_forward(
        ts_ord,
        n_splits=5,
        purge_seconds=purge_s,
        embargo_seconds=embargo_s,
    )
    if not splits:
        raise ValueError(f"Amostras insuficientes ({len(ts_ord)}) para Purged Walk-Forward em {modelo_id}.")

    # Restrição de interação estrutural (`interaction_constraints`):
    # Cada feature técnica e `cross_alpha_bench_20d` interage livremente entre si e com NO MÁXIMO
    # 1 variável de regime macro compartilhada por caminho da árvore. Isso proíbe matematicamente
    # subárvores puras `Macro_A x Macro_B x Macro_C` que funcionariam como filtro de data no painel.
    idxs_ativos = [
        i for i, fn in enumerate(FEATURE_NAMES) if (fn in TECHNICAL_FEATURE_NAMES or fn == "cross_alpha_bench_20d")
    ]
    idxs_macro_compartilhadas = [i for i in range(len(FEATURE_NAMES)) if i not in idxs_ativos]
    grupos_interacao = [idxs_ativos + [m_idx] for m_idx in idxs_macro_compartilhadas] or [idxs_ativos]

    params_xgb: Dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 3,
        "min_child_weight": 25,
        "subsample": 0.72,
        "colsample_bytree": 0.72,
        "colsample_bynode": 0.65,
        "learning_rate": 0.035,
        "reg_lambda": 5.0,
        "reg_alpha": 1.0,
        "gamma": 0.15,
        "interaction_constraints": json.dumps(grupos_interacao),
        "tree_method": "hist",
        "seed": 42,
        "nthread": 2,
    }
    pesos_colunas = np.asarray(
        [1.0 if i in idxs_ativos else 0.20 for i in range(len(FEATURE_NAMES))],
        dtype=np.float32,
    )

    margens_oos_list: List[np.ndarray] = []
    y_oos_list: List[np.ndarray] = []
    r_oos_list: List[np.ndarray] = []
    melhores_iters: List[int] = []

    for idx_tr, idx_va in splits:
        y_tr = y_ord[idx_tr]
        pos = float(np.sum(y_tr == 1))
        neg = float(np.sum(y_tr == 0))
        params_fold = dict(params_xgb)
        params_fold["min_child_weight"] = max(25, min(280, int(len(idx_tr) * 0.012)))
        # Usa a taxa base empírica real do treino como prior (evita distorcer logloss no early stopping)
        params_fold["base_score"] = round(max(0.15, min(0.85, pos / max(pos + neg, 1.0))), 4)

        dtrain = xgb.DMatrix(
            X_ord[idx_tr],
            label=y_tr,
            feature_names=list(FEATURE_NAMES),
            feature_weights=pesos_colunas,
        )
        dval = xgb.DMatrix(X_ord[idx_va], label=y_ord[idx_va], feature_names=list(FEATURE_NAMES))

        bst_fold = xgb.train(
            params_fold,
            dtrain,
            num_boost_round=320,
            evals=[(dval, "val")],
            early_stopping_rounds=35,
            verbose_eval=False,
        )
        best_ntree = max(12, int(getattr(bst_fold, "best_iteration", 40)) + 1)
        bst_fold_slice = bst_fold[: min(best_ntree, bst_fold.num_boosted_rounds())]
        melhores_iters.append(bst_fold_slice.num_boosted_rounds())

        margem_va = bst_fold_slice.predict(dval, output_margin=True)
        margens_oos_list.append(margem_va)
        y_oos_list.append(y_ord[idx_va])
        r_oos_list.append(r_ord[idx_va])

    margens_oos = np.concatenate(margens_oos_list)
    y_oos = np.concatenate(y_oos_list)
    r_oos = np.concatenate(r_oos_list)

    platt_a, platt_b = ajustar_calibrador_platt_oos(margens_oos, y_oos)
    probs_oos = _sigmoid_estavel(platt_a * margens_oos + platt_b)

    auc_oos = float(roc_auc_score(y_oos, probs_oos)) if (TEM_SKLEARN and len(np.unique(y_oos)) > 1) else 0.5
    brier_oos = float(brier_score_loss(y_oos, probs_oos)) if TEM_SKLEARN else float(np.mean((probs_oos - y_oos) ** 2))
    logloss_oos = float(log_loss(y_oos, np.clip(probs_oos, 1e-6, 1.0 - 1e-6))) if TEM_SKLEARN else 0.693

    wins_oos = r_oos[r_oos > 0.0]
    losses_oos = np.abs(r_oos[r_oos <= 0.0])
    avg_win_r = float(np.mean(wins_oos)) if len(wins_oos) > 0 else float(rr_alvo - custo_r)
    avg_loss_r = float(np.mean(losses_oos)) if len(losses_oos) > 0 else float(1.0 + custo_r)

    q75 = float(np.quantile(probs_oos, 0.75))
    ev_top_q = float(np.mean(r_oos[probs_oos >= q75])) if np.any(probs_oos >= q75) else 0.0

    # Treino do modelo final de produção com holdout temporal purgado (últimos 15% como early-stopping)
    t_holdout = float(np.quantile( np.unique(ts_ord), 0.85 ))
    idx_tr_fin = np.flatnonzero(ts_ord <= (t_holdout - purge_s))
    idx_va_fin = np.flatnonzero(ts_ord >= (t_holdout + embargo_s))

    pos_f = float(np.sum(y_ord[idx_tr_fin] == 1))
    neg_f = float(np.sum(y_ord[idx_tr_fin] == 0))
    params_fin = dict(params_xgb)
    params_fin["min_child_weight"] = max(25, min(280, int(len(idx_tr_fin) * 0.012)))
    params_fin["base_score"] = round(max(0.15, min(0.85, pos_f / max(pos_f + neg_f, 1.0))), 4)

    dtr_fin = xgb.DMatrix(
        X_ord[idx_tr_fin],
        label=y_ord[idx_tr_fin],
        feature_names=list(FEATURE_NAMES),
        feature_weights=pesos_colunas,
    )
    if len(idx_va_fin) >= 30:
        dva_fin = xgb.DMatrix(X_ord[idx_va_fin], label=y_ord[idx_va_fin], feature_names=list(FEATURE_NAMES))
        bst_final = xgb.train(
            params_fin,
            dtr_fin,
            num_boost_round=350,
            evals=[(dva_fin, "val")],
            early_stopping_rounds=35,
            verbose_eval=False,
        )
        med_rounds = int(max(15, np.median(melhores_iters)))
        best_round_raw = int(getattr(bst_final, "best_iteration", med_rounds)) + 1
        best_round_fin = max(15, best_round_raw) if best_round_raw >= 8 else med_rounds
        bst_final = bst_final[: min(best_round_fin, bst_final.num_boosted_rounds())]
        best_round_fin = bst_final.num_boosted_rounds()
    else:
        n_rounds_med = int(max(35, np.median(melhores_iters)))
        bst_final = xgb.train(params_fin, dtr_fin, num_boost_round=n_rounds_med, verbose_eval=False)
        best_round_fin = n_rounds_med

    models_dir.mkdir(parents=True, exist_ok=True)
    caminho_ubj = models_dir / f"{modelo_id}.ubj"
    caminho_meta = models_dir / f"{modelo_id}.meta.json"
    bst_final.save_model(str(caminho_ubj))

    importancias_gain = bst_final.get_score(importance_type="gain")
    top_gain = sorted(importancias_gain.items(), key=lambda kv: kv[1], reverse=True)[:6]

    meta: Dict[str, Any] = {
        "modelo_id": modelo_id,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "direcao": direcao.upper(),
        "intervalo_base": intervalo,
        "horizonte_bars": horizonte_bars,
        "rr_alvo": rr_alvo,
        "mult_atr_stop": mult_atr_stop,
        "custo_r": custo_r,
        "num_trees": int(best_round_fin),
        "platt_a": platt_a,
        "platt_b": platt_b,
        "oos_samples": int(len(y_oos)),
        "oos_folds": int(len(splits)),
        "oos_base_win_rate": round(float(np.mean(y_oos)), 4),
        "oos_roc_auc": round(auc_oos, 4),
        "oos_brier_score": round(brier_oos, 4),
        "oos_logloss": round(logloss_oos, 4),
        "oos_avg_win_net_r": round(avg_win_r, 4),
        "oos_avg_loss_net_r": round(avg_loss_r, 4),
        "oos_top_quartile_ev_r": round(ev_top_q, 4),
        "qualidade_oos_aprovada": bool(auc_oos >= MIN_OOS_ROC_AUC),
        "top_features_gain": top_gain,
        "trained_until_utc": dt.datetime.fromtimestamp(float(ts_ord[-1]), tz=dt.timezone.utc).isoformat(),
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    caminho_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _CACHE_MODELOS_CARREGADOS.pop(modelo_id, None)
    return meta


# ==============================================================================
# 7. INFERÊNCIA AO VIVO COM PARIDADE ESTRITA E TREESHAP NATIVO
# ==============================================================================
def resolver_modelo_id(screener: str, simbolo: str, direcao: str) -> str:
    dir_tag = "long" if direcao.strip().upper() == "COMPRA" else "short"
    scr = (screener or "").strip().lower()
    sim = (simbolo or "").strip().upper()
    if scr == "crypto" or sim.endswith("USDT"):
        seg = "cripto"
    elif sim.endswith("34") or sim in ("IVVB11", "SPXI11", "NASD11"):
        seg = "bdrs"
    elif scr == "brazil":
        seg = "b3"
    else:
        seg = "fx_metais"
    return f"xgb_{seg}_{dir_tag}"


def carregar_modelo_serializado(
    modelo_id: str,
    models_dir: Path = MODELS_DIR_DEFAULT,
) -> Optional[Tuple[Any, Dict[str, Any]]]:
    if not TEM_XGBOOST_REAL or xgb is None:
        return None
    chave_cache = f"{models_dir.resolve()}::{modelo_id}"
    if chave_cache in _CACHE_MODELOS_CARREGADOS:
        return _CACHE_MODELOS_CARREGADOS[chave_cache]

    caminho_ubj = models_dir / f"{modelo_id}.ubj"
    caminho_meta = models_dir / f"{modelo_id}.meta.json"
    if not caminho_ubj.exists() or not caminho_meta.exists():
        return None

    try:
        meta = json.loads(caminho_meta.read_text(encoding="utf-8"))
        if meta.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
            logger.error("Versão de schema incompatível em %s: %s", modelo_id, meta.get("feature_schema_version"))
            return None
        if meta.get("feature_names") != list(FEATURE_NAMES):
            logger.error("Ordem/nomes de features divergentes no manifesto de %s.", modelo_id)
            return None

        bst = xgb.Booster()
        bst.load_model(str(caminho_ubj))
        _CACHE_MODELOS_CARREGADOS[chave_cache] = (bst, meta)
        return bst, meta
    except Exception as exc:
        logger.warning("Falha ao carregar modelo XGBoost %s: %s", modelo_id, exc)
        return None


def prever_probabilidade_xgboost(
    velas: Sequence[Tuple[float, float, float, float, float, float]],
    intervalo: str,
    screener: str,
    simbolo: str,
    direcao: str,
    agora_utc_ts: Optional[float] = None,
    models_dir: Path = MODELS_DIR_DEFAULT,
    painel_macro: Optional[PainelMacro10Anos] = None,
) -> PredicaoXGBoostReal:
    """Executa inferência real `Booster.predict` + Platt OOS + TreeSHAP exclusivamente em velas fechadas."""
    tf_norm = (intervalo or "1d").strip().lower()
    if tf_norm not in TIMEFRAMES_COMPATIVEIS_MODELO_DIARIO:
        return PredicaoXGBoostReal(
            disponivel=False,
            prob_vitoria_calibrada=0.0,
            prob_alta_pct=50.0,
            sinal_label=f"INTRADIÁRIO {tf_norm.upper()} (BACKTEST EMPÍRICO DO TF)",
            fator_chave_shap="Modelo 1D bloqueado em timeframe curto",
            modelo_id="bloqueado_tf_curto",
        )

    velas_fechadas, _ = separar_velas_fechadas(velas, intervalo=tf_norm, agora_utc_ts=agora_utc_ts)
    if len(velas_fechadas) < 55:
        return PredicaoXGBoostReal(
            disponivel=False,
            prob_vitoria_calibrada=0.0,
            prob_alta_pct=50.0,
            sinal_label="HISTÓRICO INSUFICIENTE P/ ML",
            fator_chave_shap="Amostra < 55 velas fechadas",
            modelo_id="indisponivel",
        )

    dir_norm = "COMPRA" if direcao.strip().upper() == "COMPRA" else "VENDA"
    modelo_id = resolver_modelo_id(screener, simbolo, dir_norm)
    modelo_fb = f"xgb_geral_{'long' if dir_norm == 'COMPRA' else 'short'}"
    carregado = carregar_modelo_serializado(modelo_id, models_dir=models_dir)

    if carregado is None:
        carregado = carregar_modelo_serializado(modelo_fb, models_dir=models_dir)
        if carregado is not None:
            modelo_id = modelo_fb
    else:
        # Gate de qualidade Out-of-Sample: se o modelo especializado tiver amostra de produção
        # (>= 650) e ROC-AUC OOS abaixo do limiar mínimo, tenta fallback geral ou coloca em quarentena.
        _, meta_esp = carregado
        auc_esp = float(meta_esp.get("oos_roc_auc", 0.5))
        n_oos_esp = int(meta_esp.get("oos_samples", 0))
        if n_oos_esp >= 650 and auc_esp < MIN_OOS_ROC_AUC:
            carregado_fb = carregar_modelo_serializado(modelo_fb, models_dir=models_dir)
            if carregado_fb is not None and float(carregado_fb[1].get("oos_roc_auc", 0.5)) >= max(MIN_OOS_ROC_AUC, auc_esp):
                carregado = carregado_fb
                modelo_id = modelo_fb
            else:
                return PredicaoXGBoostReal(
                    disponivel=False,
                    prob_vitoria_calibrada=0.0,
                    prob_alta_pct=50.0,
                    sinal_label="MODELO EM QUARENTENA OOS (BACKTEST 10A)",
                    fator_chave_shap=f"OOS AUC {auc_esp:.3f} < {MIN_OOS_ROC_AUC:.3f}",
                    modelo_id=modelo_id,
                    oos_roc_auc=auc_esp,
                )

    if carregado is None:
        return PredicaoXGBoostReal(
            disponivel=False,
            prob_vitoria_calibrada=0.0,
            prob_alta_pct=50.0,
            sinal_label="MODELO XGBOOST NÃO TREINADO",
            fator_chave_shap="Artefato .ubj ausente",
            modelo_id=modelo_id,
        )

    bst, meta = carregado
    painel_efetivo = painel_macro
    if painel_efetivo is None and velas_fechadas[-1][0] > 86400.0:
        painel_efetivo = _desserializar_painel(CACHE_MACRO_PATH, ignorar_ttl=True)

    X_t = extrair_vetor_features_fechadas(
        velas_fechadas,
        painel_macro=painel_efetivo,
        screener=screener,
        simbolo=simbolo,
        duracao_vela_s=float(duracao_intervalo_segundos(tf_norm)),
    )
    if X_t.shape != (1, len(FEATURE_NAMES)):
        raise RuntimeError("Quebra de paridade na dimensão do vetor de inferência XGBoost.")

    dmat = xgb.DMatrix(X_t, feature_names=list(FEATURE_NAMES))
    margem = float(bst.predict(dmat, output_margin=True)[0])
    platt_a = float(meta.get("platt_a", 1.0))
    platt_b = float(meta.get("platt_b", 0.0))
    prob_cal = float(_sigmoid_estavel(np.asarray([platt_a * margem + platt_b]))[0])
    prob_cal = max(0.05, min(0.92, prob_cal))

    # Explicabilidade real via TreeSHAP nativo (última coluna é o bias term)
    contribs = bst.predict(dmat, pred_contribs=True)[0][:-1]
    pares_shap = sorted(
        zip(FEATURE_NAMES, contribs),
        key=lambda kv: abs(float(kv[1])),
        reverse=True,
    )[:2]
    partes_shap: List[str] = []
    for fname, val_s in pares_shap:
        sinal_s = "+" if float(val_s) >= 0 else "-"
        partes_shap.append(f"{LABELS_FEATURES_PT.get(fname, fname)} ({sinal_s})")
    fator_shap = " + ".join(partes_shap) if partes_shap else "TreeSHAP Neutro"

    prob_alta_equivalente = round((prob_cal if dir_norm == "COMPRA" else (1.0 - prob_cal)) * 100.0, 1)
    if prob_cal >= 0.62:
        label = f"ALTA PROBABILIDADE OOS ({dir_norm})"
    elif prob_cal >= 0.52:
        label = f"VANTAGEM MODERADA OOS ({dir_norm})"
    elif prob_cal >= 0.44:
        label = "NEUTRO / AGUARDAR PULLBACK"
    else:
        label = f"BAIXA PROBABILIDADE ({dir_norm} VETADO)"

    return PredicaoXGBoostReal(
        disponivel=True,
        prob_vitoria_calibrada=round(prob_cal, 4),
        prob_alta_pct=prob_alta_equivalente,
        sinal_label=label,
        fator_chave_shap=fator_shap,
        modelo_id=modelo_id,
        oos_roc_auc=float(meta.get("oos_roc_auc", 0.5)),
        oos_brier=float(meta.get("oos_brier_score", 0.25)),
        avg_win_liquido_r=float(meta.get("oos_avg_win_net_r", 1.4)),
        avg_loss_liquido_r=float(meta.get("oos_avg_loss_net_r", 1.05)),
    )
