import csv
import datetime as dt
import html
import io
import json
import logging
import math
import os
import re
import socket
import struct
import sys
import time
import zlib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ==============================================================================
# 1. BLINDAGEM DE REDE IPv4-FIRST (EVITA [Errno 101] NO GITHUB ACTIONS)
# ==============================================================================
_ORIG_GETADDRINFO = socket.getaddrinfo


def _getaddrinfo_ipv4_first(
    host: Any, port: Any, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0
) -> Any:
    res = _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    ipv4 = [r for r in res if r[0] == socket.AF_INET]
    return ipv4 if ipv4 else res


socket.getaddrinfo = _getaddrinfo_ipv4_first  # type: ignore[assignment]

import requests

try:
    from tradingview_ta import Interval, TA_Handler
except Exception:  # pragma: no cover
    Interval = None  # type: ignore[assignment]
    TA_Handler = None  # type: ignore[assignment]

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    _TEM_MATPLOTLIB = True
except Exception:
    plt = None  # type: ignore[assignment]
    Rectangle = None  # type: ignore[assignment]
    _TEM_MATPLOTLIB = False

from macro_engine import (
    PainelMacro10Anos,
    _MAPA_ADR_B3,
    _obter_cotacao_driver_rapida,
    carregar_painel_macro_10_anos,
    estado_macro_para_dict,
    formatar_linha_macro_curta,
    obter_estado_macro_asof,
)
from memoria_historica_10a import (
    REGEX_PEDIDO_CANDLE,
    analisar_candle_price_action,
    construir_memoria_causal_10a,
    consultar_dados_historicos_10a,
    extrair_periodo_historico_da_pergunta,
)
from quant_xgboost import (
    MIN_WARMUP_BARS,
    PredicaoXGBoostReal,
    calc_atr_wilder_serie_causal,
    calc_ema_serie_causal,
    calc_rsi_wilder_serie_causal,
    calc_sma_serie_estrita,
    prever_probabilidade_xgboost,
    separar_velas_fechadas,
    simular_trade_triple_barrier,
    verificar_frescor_velas,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("RoboMagnataBot")

# ==============================================================================
# 2. CONFIGURAÇÕES GERAIS E VARIÁVEIS DE AMBIENTE (GITHUB SECRETS)
# ==============================================================================
TELEGRAM_BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
TELEGRAM_GROUP_ID = (os.environ.get("TELEGRAM_GROUP_ID") or "").strip()
GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY") or "").strip().strip('"').strip("'")

HISTORICO_PATH = Path(os.environ.get("HISTORICO_ARQUIVO", "historico.json"))
INTRADAY_CSV_DIR = Path(__file__).resolve().parent / "data" / "intraday"
_ENV_TF = (
    os.environ.get("SWING_INTERVAL")
    or os.environ.get("POSITION_INTERVAL")
    or os.environ.get("DAYTRADE_INTERVAL")
    or "1d"
).strip().lower()
TIMEFRAME_PADRAO = "1d" if _ENV_TF in ("", "15m") else _ENV_TF

ATR_MULTIPLIER = float(os.environ.get("ATR_MULTIPLIER", "1.5"))
ATR_MULTIPLIER_SWING = float(os.environ.get("ATR_MULTIPLIER_SWING", "1.8"))
ATR_MULTIPLIER_POSITION = float(os.environ.get("ATR_MULTIPLIER_POSITION", "2.2"))
NOTA_MINIMA_IA = int(os.environ.get("NOTA_MINIMA_IA", "76"))
COOLDOWN_SINAL_MINUTOS = int(os.environ.get("COOLDOWN_SINAL_MINUTOS", "360"))
MAX_SINAIS_POR_CICLO = int(os.environ.get("MAX_SINAIS_POR_CICLO", "3"))

# Modo estrito por comandos (/sugestao, /analise) + @menção/Reply direto ao bot
SOMENTE_COMANDOS = (os.environ.get("ONLY_COMMANDS_MODE") or "true").strip().lower() not in (
    "0",
    "false",
    "nao",
    "não",
    "no",
)
APENAS_QUANDO_MENCIONADO = (os.environ.get("ONLY_WHEN_MENTIONED") or "true").strip().lower() not in (
    "0",
    "false",
    "nao",
    "não",
    "no",
)
VARREDURA_AUTOMATICA_ATIVA = (os.environ.get("AUTO_SCAN_ENABLED") or "false").strip().lower() in (
    "1",
    "true",
    "sim",
    "yes",
)
# Modo Híbrido Inteligente ("hybrid" por padrão):
# - Comandos puros (/analise TICKER e /sugestao): 0 tokens gastos (card quantitativo determinístico + gráfico PNG).
# - Perguntas explicativas ("por que caiu?", "analise o candle?") ou consultas a dados passados com @menção/Reply:
# ativa explicação contextualizada com dados reais + fallback determinístico se a API Gemini estiver indisponível.
_MODO_GEMINI_ENV = (os.environ.get("USE_GEMINI_CHAT") or "hybrid").strip().lower()
USAR_GEMINI_NO_CHAT = _MODO_GEMINI_ENV in ("1", "true", "sim", "yes")
USAR_GEMINI_HIBRIDO_PERGUNTAS = _MODO_GEMINI_ENV not in ("0", "false", "nao", "não", "no", "off")

TZ_BRT = dt.timezone(dt.timedelta(hours=-3))

_HEADERS_NAVEGADOR: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
}

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MODELS_FALLBACK: Tuple[str, ...] = (
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-latest",
)
_MODELOS_GEMINI_EXCLUSAO = (
    "embedding", "imagen", "veo", "tts", "audio", "live", "robotics",
    "computer-use", "deep-research", "aqa", "gemma", "learnlm", "vision",
    "image", "customtools", "thinking-exp", "omni", "transcribe", "translate",
    "nano-banana",
)
_CACHE_MODELOS_ATIVOS: List[str] = []
_MODELO_VENCEDOR_SESSAO: Optional[str] = None
_MODELOS_BLOQUEADOS_SESSAO: Set[str] = set()
_MODELOS_DEGRADADOS_SESSAO: Set[str] = set()

_CACHE_SNAPSHOT_CICLO: Dict[str, Tuple[float, Any]] = {}
_CACHE_VELAS_REAIS: Dict[str, Tuple[float, List[Tuple[float, float, float, float, float, float]]]] = {}
_CACHE_HISTORICO_10A: Dict[str, Tuple[float, List[Tuple[float, float, float, float, float, float]], str]] = {}
_CACHE_HISTORICO_TF: Dict[str, Tuple[float, List[Tuple[float, float, float, float, float, float]], str]] = {}
_CACHE_TTL_SEGUNDOS = 60.0
_CACHE_10A_TTL_SEGUNDOS = 1800.0
_RADAR_PADROES_10A: Dict[str, Tuple[float, float, str, Any, Any, bool, str]] = {}
_IDX_CURSOR_RADAR_10A: int = 0
_ULTIMA_REQ_TV_TS: float = 0.0
_PRIMEIRO_POLL_SESSAO: bool = True
_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update(_HEADERS_NAVEGADOR)


def _mascarar_segredos(texto: Any) -> str:
    s = str(texto or "")
    for seg in (TELEGRAM_BOT_TOKEN, GEMINI_API_KEY):
        if seg and len(seg) >= 8:
            s = s.replace(seg, "***REDACTED***")
    s = re.sub(r"bot\d{6,14}:[A-Za-z0-9_-]{20,}", "bot***REDACTED***", s)
    return s


def _http_get(url: str, **kwargs: Any) -> Any:
    fn = getattr(requests, "get", None)
    usar_sessao = bool(fn is not None and getattr(fn, "__module__", "").startswith("requests"))
    cliente_get = _HTTP_SESSION.get if usar_sessao else fn
    if cliente_get is None:
        raise RuntimeError("Cliente HTTP GET indisponível.")
    resp = cliente_get(url, **kwargs)
    if usar_sessao and getattr(resp, "status_code", 0) in (429, 502, 503):
        time.sleep(0.35)
        resp = cliente_get(url, **kwargs)
    return resp


def _http_post(url: str, **kwargs: Any) -> Any:
    fn = getattr(requests, "post", None)
    usar_sessao = bool(fn is not None and getattr(fn, "__module__", "").startswith("requests"))
    cliente_post = _HTTP_SESSION.post if usar_sessao else fn
    if cliente_post is None:
        raise RuntimeError("Cliente HTTP POST indisponível.")
    resp = cliente_post(url, **kwargs)
    if usar_sessao and getattr(resp, "status_code", 0) in (429, 502, 503):
        time.sleep(0.35)
        resp = cliente_post(url, **kwargs)
    return resp


MAPA_SUFIXO_BATCH_TV: Dict[str, str] = {
    "5m": "|5",
    "15m": "|15",
    "30m": "|30",
    "1h": "|60",
    "4h": "|240",
    "1d": "",
    "1w": "|1W",
}
COLUNAS_BATCH_TV: Tuple[str, ...] = (
    "Recommend.All",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "change",
    "EMA9",
    "EMA10",
    "EMA20",
    "EMA21",
    "SMA50",
    "SMA200",
    "EMA200",
    "VWMA",
    "RSI",
    "MACD.macd",
    "MACD.signal",
    "ADX",
    "ADX+DI",
    "ADX-DI",
    "ATR",
    "BB.upper",
    "BB.lower",
    "Stoch.K",
    "Stoch.D",
    "Pivot.M.Classic.Middle",
    "Pivot.M.Classic.R1",
    "Pivot.M.Classic.R2",
    "Pivot.M.Classic.S1",
    "Pivot.M.Classic.S2",
    "Pivot.M.Fibonacci.Middle",
    "Pivot.M.Fibonacci.R1",
    "Pivot.M.Fibonacci.R2",
    "Pivot.M.Fibonacci.S1",
    "Pivot.M.Fibonacci.S2",
)

MAPA_INTERVALOS_TV: Dict[str, Any] = {
    "5m": getattr(Interval, "INTERVAL_5_MINUTES", "5m"),
    "15m": getattr(Interval, "INTERVAL_15_MINUTES", "15m"),
    "30m": getattr(Interval, "INTERVAL_30_MINUTES", "30m"),
    "1h": getattr(Interval, "INTERVAL_1_HOUR", "1h"),
    "4h": getattr(Interval, "INTERVAL_4_HOURS", "4h"),
    "1d": getattr(Interval, "INTERVAL_1_DAY", "1d"),
    "1w": getattr(Interval, "INTERVAL_1_WEEK", "1w"),
}


@dataclass(frozen=True)
class AtivoMonitorado:
    simbolo: str
    exchange: str
    screener: str
    moeda: str
    casas_decimais: int = 2
    apenas_pregao_b3: bool = False


ATIVO_LIDER_B3 = AtivoMonitorado("BOVA11", "BMFBOVESPA", "brazil", "R$", 2, True)
ATIVO_LIDER_CRIPTO = AtivoMonitorado("BTCUSDT", "BINANCE", "crypto", "US$", 2, False)

CARTEIRA_SWING_B3: Tuple[AtivoMonitorado, ...] = (
    AtivoMonitorado("PETR4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("VALE3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("ITUB4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("BBAS3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("PRIO3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("WEGE3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("BPAC11", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("GGBR4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("ITSA4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("BBDC4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("B3SA3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("CMIG4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("SBSP3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("RENT3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("SUZB3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("EQTL3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("RADL3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("JBSS3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("KLBN11", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("TAEE11", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("BBSE3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("SANB11", "BMFBOVESPA", "brazil", "R$", 2, False),
)

CARTEIRA_SWING_CRIPTO: Tuple[AtivoMonitorado, ...] = (
    AtivoMonitorado("BTCUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("ETHUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("SOLUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("BNBUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("XRPUSDT", "BINANCE", "crypto", "US$", 4, False),
    AtivoMonitorado("ADAUSDT", "BINANCE", "crypto", "US$", 4, False),
    AtivoMonitorado("DOGEUSDT", "BINANCE", "crypto", "US$", 5, False),
    AtivoMonitorado("AVAXUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("LINKUSDT", "BINANCE", "crypto", "US$", 3, False),
    AtivoMonitorado("SUIUSDT", "BINANCE", "crypto", "US$", 4, False),
    AtivoMonitorado("DOTUSDT", "BINANCE", "crypto", "US$", 3, False),
    AtivoMonitorado("NEARUSDT", "BINANCE", "crypto", "US$", 3, False),
    AtivoMonitorado("LTCUSDT", "BINANCE", "crypto", "US$", 2, False),
)

CARTEIRA_SWING_GLOBAL_MACRO: Tuple[AtivoMonitorado, ...] = (
    AtivoMonitorado("XAUUSD", "OANDA", "cfd", "US$", 2, False),
    AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    AtivoMonitorado("NVDC34", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("IVVB11", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("AAPL34", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("TSLA34", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("MSFT34", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("AMZO34", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("GOGL34", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("M1TA34", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("BOVA11", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("EURUSD", "FX_IDC", "forex", "US$", 4, False),
    AtivoMonitorado("XAGUSD", "OANDA", "cfd", "US$", 3, False),
)

WATCHLIST_PADRAO: Tuple[AtivoMonitorado, ...] = (
    AtivoMonitorado("PETR4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("VALE3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("ITUB4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("BBAS3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("PRIO3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("WEGE3", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("ITSA4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("CMIG4", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("BPAC11", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("BTCUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("ETHUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("SOLUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("BNBUSDT", "BINANCE", "crypto", "US$", 2, False),
    AtivoMonitorado("XRPUSDT", "BINANCE", "crypto", "US$", 4, False),
    AtivoMonitorado("LINKUSDT", "BINANCE", "crypto", "US$", 3, False),
    AtivoMonitorado("XAUUSD", "OANDA", "cfd", "US$", 2, False),
    AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    AtivoMonitorado("NVDC34", "BMFBOVESPA", "brazil", "R$", 2, False),
    AtivoMonitorado("IVVB11", "BMFBOVESPA", "brazil", "R$", 2, False),
)

ALIASES_ATIVOS_CHAT: Dict[str, AtivoMonitorado] = {
    "bitcoin": AtivoMonitorado("BTCUSDT", "BINANCE", "crypto", "US$", 2, False),
    "btc": AtivoMonitorado("BTCUSDT", "BINANCE", "crypto", "US$", 2, False),
    "ethereum": AtivoMonitorado("ETHUSDT", "BINANCE", "crypto", "US$", 2, False),
    "ether": AtivoMonitorado("ETHUSDT", "BINANCE", "crypto", "US$", 2, False),
    "eth": AtivoMonitorado("ETHUSDT", "BINANCE", "crypto", "US$", 2, False),
    "solana": AtivoMonitorado("SOLUSDT", "BINANCE", "crypto", "US$", 2, False),
    "sol": AtivoMonitorado("SOLUSDT", "BINANCE", "crypto", "US$", 2, False),
    "bnb": AtivoMonitorado("BNBUSDT", "BINANCE", "crypto", "US$", 2, False),
    "xrp": AtivoMonitorado("XRPUSDT", "BINANCE", "crypto", "US$", 4, False),
    "ripple": AtivoMonitorado("XRPUSDT", "BINANCE", "crypto", "US$", 4, False),
    "cardano": AtivoMonitorado("ADAUSDT", "BINANCE", "crypto", "US$", 4, False),
    "ada": AtivoMonitorado("ADAUSDT", "BINANCE", "crypto", "US$", 4, False),
    "doge": AtivoMonitorado("DOGEUSDT", "BINANCE", "crypto", "US$", 5, False),
    "dogecoin": AtivoMonitorado("DOGEUSDT", "BINANCE", "crypto", "US$", 5, False),
    "avax": AtivoMonitorado("AVAXUSDT", "BINANCE", "crypto", "US$", 2, False),
    "avalanche": AtivoMonitorado("AVAXUSDT", "BINANCE", "crypto", "US$", 2, False),
    "link": AtivoMonitorado("LINKUSDT", "BINANCE", "crypto", "US$", 3, False),
    "chainlink": AtivoMonitorado("LINKUSDT", "BINANCE", "crypto", "US$", 3, False),
    "sui": AtivoMonitorado("SUIUSDT", "BINANCE", "crypto", "US$", 4, False),
    "petrobras": AtivoMonitorado("PETR4", "BMFBOVESPA", "brazil", "R$", 2, True),
    "petro": AtivoMonitorado("PETR4", "BMFBOVESPA", "brazil", "R$", 2, True),
    "vale": AtivoMonitorado("VALE3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "itau": AtivoMonitorado("ITUB4", "BMFBOVESPA", "brazil", "R$", 2, True),
    "itaú": AtivoMonitorado("ITUB4", "BMFBOVESPA", "brazil", "R$", 2, True),
    "banco do brasil": AtivoMonitorado("BBAS3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "bradesco": AtivoMonitorado("BBDC4", "BMFBOVESPA", "brazil", "R$", 2, True),
    "prio": AtivoMonitorado("PRIO3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "petrorio": AtivoMonitorado("PRIO3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "weg": AtivoMonitorado("WEGE3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "magalu": AtivoMonitorado("MGLU3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "magazine luiza": AtivoMonitorado("MGLU3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "ambev": AtivoMonitorado("ABEV3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "eletrobras": AtivoMonitorado("ELET3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "sabesp": AtivoMonitorado("SBSP3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "localiza": AtivoMonitorado("RENT3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "suzano": AtivoMonitorado("SUZB3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "klabin": AtivoMonitorado("KLBN11", "BMFBOVESPA", "brazil", "R$", 2, True),
    "gerdau": AtivoMonitorado("GGBR4", "BMFBOVESPA", "brazil", "R$", 2, True),
    "csn": AtivoMonitorado("CSNA3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "usiminas": AtivoMonitorado("USIM5", "BMFBOVESPA", "brazil", "R$", 2, True),
    "btg": AtivoMonitorado("BPAC11", "BMFBOVESPA", "brazil", "R$", 2, True),
    "santander": AtivoMonitorado("SANB11", "BMFBOVESPA", "brazil", "R$", 2, True),
    "b3": AtivoMonitorado("B3SA3", "BMFBOVESPA", "brazil", "R$", 2, True),
    "ibovespa": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "bovespa": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "ibov": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "mini indice": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "mini índice": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "mini-indice": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "mini-índice": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "indice futuro": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "índice futuro": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "win": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "winfut": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "ind": AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
    "bova11": AtivoMonitorado("BOVA11", "BMFBOVESPA", "brazil", "R$", 2, False),
    "nvidia": AtivoMonitorado("NVDC34", "BMFBOVESPA", "brazil", "R$", 2, False),
    "apple": AtivoMonitorado("AAPL34", "BMFBOVESPA", "brazil", "R$", 2, False),
    "tesla": AtivoMonitorado("TSLA34", "BMFBOVESPA", "brazil", "R$", 2, False),
    "microsoft": AtivoMonitorado("MSFT34", "BMFBOVESPA", "brazil", "R$", 2, False),
    "amazon": AtivoMonitorado("AMZO34", "BMFBOVESPA", "brazil", "R$", 2, False),
    "google": AtivoMonitorado("GOGL34", "BMFBOVESPA", "brazil", "R$", 2, False),
    "meta": AtivoMonitorado("M1TA34", "BMFBOVESPA", "brazil", "R$", 2, False),
    "sp500": AtivoMonitorado("IVVB11", "BMFBOVESPA", "brazil", "R$", 2, False),
    "s&p": AtivoMonitorado("IVVB11", "BMFBOVESPA", "brazil", "R$", 2, False),
    "ivvb11": AtivoMonitorado("IVVB11", "BMFBOVESPA", "brazil", "R$", 2, False),
    "dolar": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "dólar": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "mini dolar": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "mini dólar": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "mini-dolar": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "mini-dólar": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "dolar futuro": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "dólar futuro": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "wdo": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "wdofut": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "usdbrl": AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    "euro": AtivoMonitorado("EURUSD", "FX_IDC", "forex", "US$", 4, False),
    "eurusd": AtivoMonitorado("EURUSD", "FX_IDC", "forex", "US$", 4, False),
    "ouro": AtivoMonitorado("XAUUSD", "OANDA", "cfd", "US$", 2, False),
    "xauusd": AtivoMonitorado("XAUUSD", "OANDA", "cfd", "US$", 2, False),
    "prata": AtivoMonitorado("XAGUSD", "OANDA", "cfd", "US$", 3, False),
    "xagusd": AtivoMonitorado("XAGUSD", "OANDA", "cfd", "US$", 3, False),
    "polkadot": AtivoMonitorado("DOTUSDT", "BINANCE", "crypto", "US$", 3, False),
    "dot": AtivoMonitorado("DOTUSDT", "BINANCE", "crypto", "US$", 3, False),
    "near": AtivoMonitorado("NEARUSDT", "BINANCE", "crypto", "US$", 3, False),
    "itausa": AtivoMonitorado("ITSA4", "BMFBOVESPA", "brazil", "R$", 2, False),
    "itaúsa": AtivoMonitorado("ITSA4", "BMFBOVESPA", "brazil", "R$", 2, False),
    "itsa": AtivoMonitorado("ITSA4", "BMFBOVESPA", "brazil", "R$", 2, False),
    "cemig": AtivoMonitorado("CMIG4", "BMFBOVESPA", "brazil", "R$", 2, False),
    "taesa": AtivoMonitorado("TAEE11", "BMFBOVESPA", "brazil", "R$", 2, False),
    "bb seguridade": AtivoMonitorado("BBSE3", "BMFBOVESPA", "brazil", "R$", 2, False),
    "litecoin": AtivoMonitorado("LTCUSDT", "BINANCE", "crypto", "US$", 2, False),
    "ltc": AtivoMonitorado("LTCUSDT", "BINANCE", "crypto", "US$", 2, False),
}

REGEX_TICKER_B3 = re.compile(r"\b([A-Z]{4}(?:3|4|5|6|11|31|32|33|34|35|39)|B3SA3)F?\b")
REGEX_PAR_CRIPTO = re.compile(r"\b([A-Z0-9]{2,10}USDT)\b")
# Comandos oficiais configurados no @BotFather (/analise e /sugestao) + sinônimos
REGEX_COMANDO_CHAT = re.compile(
    r"^/(?:analise|análise|analisar|grafico|gráfico|ativo|sinal|avaliar)(?:@[A-Za-z0-9_]+)?\b",
    flags=re.IGNORECASE,
)
REGEX_COMANDO_RANKING = re.compile(
    r"^/(?:sugestao|sugestão|sugerir|position|positiontrade|swing|swingtrade|daytrade|oportunidades|recomendacao|recomendar|top|top3|calls|radar|baratas|fracionario)(?:@[A-Za-z0-9_]+)?\b",
    flags=re.IGNORECASE,
)
REGEX_COMANDO_START = re.compile(r"^/(?:start|ajuda|help|menu)(?:@[A-Za-z0-9_]+)?\b", flags=re.IGNORECASE)
REGEX_CHAMADO_ROBO = re.compile(
    r"\b(?:rob[ôo]\s*magnata|magnata|osmagnatasdab3bot|faria_limerbot|peregr1nobot)\b",
    flags=re.IGNORECASE,
)
REGEX_PERGUNTA_CAUSAL_OU_MACRO = re.compile(
    r"(?:\?|\bpor\s*qu[êe]\b|\bporque\b|\bpq\b|"
    r"\bo\s*que\s+(?:explica|causou|motivou|aconteceu|houve|move|est[áa]\s+acontecendo|t[áa]\s+acontecendo|fez)\b|"
    r"\bqual\s+(?:o\s+motivo|a\s+raz[ãa]o|a\s+causa|a\s+explica[çc][ãa]o|foi|era)\b|"
    r"\bquanto\s+(?:estava|era|custava|valia|caiu|subiu|bateu|fechou|chegou|rendeu|variou)\b|"
    r"\b(?:caindo|subindo|derretendo|disparando|desabando|caiu|subiu|despencou|disparou|recuando|recuou)\b|"
    r"\b(?:barra|barras|vela|velas|candle|candles|candlestick|positiv[ao]|negativ[ao]|martelo|doji|engolfo|pavio|price\s*action)\b|"
    r"\b(?:selic|ipca|infla[çc][ãa]o|juros?|copom|fomc|fed|treasur\w*|vix|dxy|cen[áa]rio\s+macro|macroeconomia)\b)",
    flags=re.IGNORECASE,
)
REGEX_INTENCAO_PERGUNTA = re.compile(
    r"(?:\?|o\s*que\s+(?:vc\s+|voc[êe]\s+)?acha|oque\s+acha|analis\w*|an[áa]lis\w*|avali\w*|"
    r"como\s+(?:est[áa]|t[áa]|ta)\b|gr[áa]fic\w*|setup|vale\s+a\s+pena|compensa|"
    r"compr\w*|vend\w*|subi\w*|sobe|cai\w*|alta|baixa|long|short|candle\w*|vela\w*|barra\w*|"
    r"entrar|entrada|opini\w*|tend[êe]nci\w*|alvo|stop|position\w*|swing\w*|day\s*trade|sinal|call|hoje|agora|pouca\s+grana|fracion[áa]rio)",
    flags=re.IGNORECASE,
)
REGEX_PEDIDO_RECOMENDACAO = re.compile(
    r"(?:sugest[ãa]o|sugere|sugerir|"
    r"qual\s+(?:a\s+|o\s+)?(?:melhor\s+)?(?:a[çc][ãa]o|ativo|cripto\w*|moeda|papel|mercado|trade|op[çc][ãa]o|opera[çc][ãa]o|position)|"
    r"quais\s+(?:as\s+|os\s+)?(?:melhores\s+)?(?:a[çc][õo]es|ativos|cripto\w*|moedas|pap[ée]is|op[çc][õo]es|opera[çc][õo]es|oportunidades)|"
    r"(?:quero|fazer|busco|procuro|tem|algum\w*|melhor(?:es)?|d[áa]\s+um|me\s+d[áa]|mand[ae]|mostr[ae]|fala|diz)\s+(?:fazer\s+)?(?:um\s+|uma\s+|algum\w*\s+|mais\s+|outr[oa]s?\s+|boas?\s+)?(?:sugest[ãa]o|call\w*|oportunidade\w*|recomenda[çc]\w*|indica[çc]\w*|setup\w*|sinal|sinais|position\s*trade|position|swing\s*trade|day\s*trade|ativo\w*|a[çc][ãa]o|a[çc][õo]es|cripto\w*|op[çc][ãa]o|op[çc][õo]es|opera[çc][ãa]o|opera[çc][õo]es|trade|entrada|dica\w*|long|short)|"
    r"(?:recomenda\w*|indica\w*|sugere\w*)\s*(?:um\s+|uma\s+|algum\w*\s+|boas?\s+|bons?\s+|algo\s+|pra\s+|de\s+)?(?:a[çc][ãa]o|a[çc][õo]es|ativo\w*|cripto\w*|moeda\w*|papel|position\s*trade|position|swing\s*trade|day\s*trade|call|hoje|agora|tudo|pouca\s+grana|opera[çc][ãa]o|long|short)?|"
    r"o\s+que\s+(?:comprar|operar|vender|tem\s+de\s+bom|est[áa]\s+bom|t[áa]\s+bom|acumular)\b|"
    r"\b(?:tem\s+outr[oa]s?|qual\s+outr[oa]|quais\s+outros|me\s+fala\s+outr[oa]|mais\s+op[çc][õo]es|outros\s+ativos|swing\s+em\s+tudo|position\s+em\s+tudo|onde\s+entrar)\b|"
    r"^(?:sugest[ãa]o|position\s*trade|position|swing\s*trade|day\s*trade|oportunidades|calls|recomenda[çc][ãa]o)\??$)",
    flags=re.IGNORECASE,
)


@dataclass
class ResultadoQuant10Anos:
    nome_padrao: str = "Em análise"
    anos_analisados: float = 10.0
    total_velas_10a: int = 0
    ocorrencias_similares: int = 0
    win_rate_pct: float = 50.0
    ganho_medio_r: float = 1.5
    perda_media_r: float = 1.0
    esperanca_matematica_r: float = 0.0
    payoff_risco_retorno: float = 1.5
    win_rate_minimo_empate: float = 40.0
    prob_violinada_pct: float = 25.0
    estrategia_teoria_jogos: str = "🟡 AGUARDAR PULLBACK"
    utilidade_entrar_r: float = 0.0
    utilidade_pullback_r: float = 0.0
    kelly_seguro_pct: float = 0.0
    vantagem_estatistica: bool = False
    prob_vitoria_xgb: float = 0.0
    modelo_xgb_id: str = ""
    custo_operacional_r: float = 0.06
    unidade_tempo_backtest: str = "anos"
    margem_erro_wr_95_pct: float = 0.0
    erro_padrao_ev_r: float = 0.0
    t_stat_ev: float = 0.0
    ev_conservador_r: float = 0.0
    regime_monetario_atual: str = "JURO_NEUTRO"
    ocorrencias_mesmo_regime: int = 0
    wr_mesmo_regime_pct: float = 0.0
    ev_mesmo_regime_r: float = 0.0
    linha_macro_atual: str = ""
    linha_memoria_10a: str = ""
    alerta_calendario_macro: str = ""
    contexto_macro_dict: Dict[str, Any] = field(default_factory=dict)
    episodios_10a_lista: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class SnapshotIndicadores:
    simbolo: str
    exchange: str
    screener: str
    intervalo: str
    moeda: str
    casas_decimais: int
    preco_atual: float
    abertura: float
    maxima: float
    minima: float
    ema_9: float
    ema_21: float
    sma_200: float
    rsi: float
    macd_line: float
    macd_signal: float
    macd_hist: float
    volume: float
    atr: float
    adx: float
    recomendacao_tv: str
    direcao_preliminar: str
    vwma: float = 0.0
    di_plus: float = 20.0
    di_minus: float = 20.0
    bb_upper: float = 0.0
    bb_lower: float = 0.0
    stoch_k: float = 50.0
    stoch_d: float = 50.0
    pivot_p: float = 0.0
    pivot_r1: float = 0.0
    pivot_s1: float = 0.0
    pivot_r2: float = 0.0
    pivot_s2: float = 0.0
    sma_50: float = 0.0
    suporte_consolidado_1: float = 0.0
    suporte_consolidado_2: float = 0.0
    resistencia_consolidada_1: float = 0.0
    resistencia_consolidada_2: float = 0.0
    zona_sr_descricao: str = "EM OBSERVAÇÃO"
    toques_suporte: int = 2
    toques_resistencia: int = 2
    padrao_vela_gatilho: str = "NEUTRO"
    payoff_sr_real: float = 1.8
    fib_382: float = 0.0
    fib_500: float = 0.0
    fib_618: float = 0.0
    fib_ext_1618: float = 0.0
    fib_topo: float = 0.0
    fib_fundo: float = 0.0
    perna_fib_direcao: str = "ALTA"
    variacao_pct: float = 0.0
    alpha_vs_lider_pct: float = 0.0
    tf_superior: str = "1w"
    tendencia_mtf_superior: str = "NEUTRA"
    tf_inferior: str = "4h"
    confirmacao_mtf_inferior: str = "FAVORAVEL"
    ativo_lider: str = ""
    vies_ativo_lider: str = "NEUTRO"
    score_quant_local: int = 50
    tipo_setup: str = "CONFLUÊNCIA PADRÃO"
    preco_pullback_ideal: float = 0.0
    prob_alta_xgboost: float = 50.0
    sinal_xgboost: str = "NEUTRO"
    fator_chave_xgboost: str = "TreeSHAP Neutro"
    xgb_disponivel: bool = False
    fonte_velas_reais: str = ""
    # Lista de velas reais: (timestamp_unix, open, high, low, close, volume)
    velas_reais: List[Tuple[float, float, float, float, float, float]] = field(default_factory=list)
    quant_10a: Optional[ResultadoQuant10Anos] = None


@dataclass
class PlanoRisco:
    direcao: str
    entrada: float
    stop_loss: float
    risco_unitario: float
    risco_percentual: float
    alvo_1: float
    alvo_2: float
    alvo_3: float
    rr_alvo_1: float = 1.5
    rr_alvo_2: float = 2.5
    gatilho_breakeven: float = 0.0
    modalidade: str = "SWING TRADE"
    horizonte_estimado: str = "3 a 15 dias úteis"
    capital_referencia: float = 10000.0
    risco_max_1pct_capital: float = 100.0
    quantidade_sugerida_1pct: float = 0.0
    exposicao_total_sugerida: float = 0.0
    regra_execucao: str = (
        "Realizar 50% no Alvo 1 e mover Stop Loss para a Entrada (0x0 Break-Even); "
        "30% no Alvo 2; 20% final no Alvo 3."
    )


@dataclass
class AuditoriaIA:
    aprovado: bool
    nota_confluencia: int
    regime_mercado: str
    racional_tecnico: str
    alerta_risco: str
    motivo_veto: str = ""
    modelo_utilizado: str = ""


# ==============================================================================
# 3. MOTOR DE VELAS 100% REAIS + CÁLCULO EXATO DE INDICADORES (WILDER / TRADINGVIEW)
# ==============================================================================
def pregao_b3_aberto(agora_utc: Optional[dt.datetime] = None) -> bool:
    agora_brt = (agora_utc or dt.datetime.now(dt.timezone.utc)).astimezone(TZ_BRT)
    if agora_brt.weekday() >= 5:
        return False
    minutos_dia = agora_brt.hour * 60 + agora_brt.minute
    return (10 * 60 + 5) <= minutos_dia <= (17 * 60 + 50)


def _num(val: Any, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        f = float(val)
        return f if f == f else default
    except (TypeError, ValueError):
        return default


def obter_pares_mtf(intervalo_operacional: str) -> Tuple[str, str]:
    tf = (intervalo_operacional or "15m").lower().strip()
    mapa = {
        "5m": ("15m", "5m"),
        "15m": ("1h", "5m"),
        "30m": ("1h", "15m"),
        "1h": ("4h", "15m"),
        "4h": ("1d", "1h"),
        "1d": ("1w", "4h"),
        "1w": ("1w", "1d"),
    }
    return mapa.get(tf, ("1h", "5m"))


def _mapear_simbolo_yahoo(ativo: AtivoMonitorado) -> str:
    s = ativo.simbolo.upper()
    if s == "IBOV":
        return "^BVSP"
    if s == "USDBRL":
        return "BRL=X"
    if s == "EURUSD" or (ativo.screener == "forex" and len(s) == 6):
        return f"{s}=X"
    if s == "XAUUSD":
        return "GC=F"
    if s == "XAGUSD":
        return "SI=F"
    if ativo.screener == "crypto":
        moeda_base = s[:-4] if s.endswith("USDT") else s
        return f"{moeda_base}-USD"
    if ativo.screener == "brazil":
        return f"{s}.SA"
    return s


def _casas_decimais_dinamicas(preco: float, casas_padrao: int) -> int:
    if 0.0 < preco < 0.01:
        exp = int(-math.floor(math.log10(max(preco, 1e-12))))
        return min(8, max(casas_padrao, exp + 3))
    if 0.0 < preco < 1.0 and casas_padrao <= 2:
        return 4
    return casas_padrao


def _ajustar_velas_intradiarias_proventos_yahoo(
    velas_brutas: List[Tuple[float, float, float, float, float, float]],
    res0_yahoo: Dict[str, Any],
    screener: str,
) -> List[Tuple[float, float, float, float, float, float]]:
    """Ajusta retroativamente velas intradiárias (5m/15m/30m/1h) da B3 por dividendos/JCP e splits
    reportados em `events` pelo Yahoo Finance, mantendo o preço atual 100% intacto (`fator = 1.0` hoje).
    """
    if (screener or "").lower() != "brazil" or len(velas_brutas) < 2:
        return velas_brutas

    eventos = (res0_yahoo or {}).get("events") or {}
    divs = eventos.get("dividends") or {}
    splits = eventos.get("splits") or {}
    if not divs and not splits:
        return velas_brutas

    ajustadas = list(velas_brutas)
    ts_min = ajustadas[0][0]
    ts_max = ajustadas[-1][0]

    # 1. Desdobramentos / Grupamentos (splits) dentro da janela intradiária
    if isinstance(splits, dict):
        for sp in sorted(splits.values(), key=lambda x: float((x or {}).get("date") or 0.0)):
            if not isinstance(sp, dict):
                continue
            ts_sp = float(sp.get("date") or 0.0)
            num = float(sp.get("numerator") or 0.0)
            den = float(sp.get("denominator") or 0.0)
            if ts_min < ts_sp <= ts_max and num > 0.0 and den > 0.0:
                fator_sp = den / num
                if 0.02 <= fator_sp <= 50.0 and abs(fator_sp - 1.0) > 1e-6:
                    ajustadas = [
                        (t, o * fator_sp, h * fator_sp, l * fator_sp, c * fator_sp, v) if t < ts_sp else (t, o, h, l, c, v)
                        for (t, o, h, l, c, v) in ajustadas
                    ]

    # 2. Dividendos e JCP (fator proporcional `(C_cum - provento) / C_cum` nas barras anteriores à data-ex)
    if isinstance(divs, dict):
        for dv in sorted(divs.values(), key=lambda x: float((x or {}).get("date") or 0.0)):
            if not isinstance(dv, dict):
                continue
            ts_div = float(dv.get("date") or 0.0)
            val_div = float(dv.get("amount") or 0.0)
            if not (ts_min < ts_div <= ts_max and val_div > 0.0):
                continue
            anteriores = [v[4] for v in ajustadas if v[0] < ts_div and v[4] > 0]
            if not anteriores:
                continue
            c_cum = anteriores[-1]
            if c_cum > val_div * 1.25:
                fator_div = (c_cum - val_div) / c_cum
                if 0.50 <= fator_div < 1.0:
                    ajustadas = [
                        (t, o * fator_div, h * fator_div, l * fator_div, c * fator_div, v)
                        if t < ts_div
                        else (t, o, h, l, c, v)
                        for (t, o, h, l, c, v) in ajustadas
                    ]

    return ajustadas


def _agregar_velas_bloco(
    velas: List[Tuple[float, float, float, float, float, float]],
    fator: int,
    screener: str = "",
) -> List[Tuple[float, float, float, float, float, float]]:
    """Agrega velas em janelas fixas de relógio (impede historical repainting a cada nova vela horária)."""
    if fator <= 1 or len(velas) < fator:
        return velas

    tem_timestamps_validos = all(v[0] > 86400.0 for v in velas)
    blocos: List[List[Tuple[float, float, float, float, float, float]]] = []

    if tem_timestamps_validos:
        chave_atual: Optional[Tuple[int, int]] = None
        bloco_atual: List[Tuple[float, float, float, float, float, float]] = []
        eh_b3 = (screener or "").lower() == "brazil"
        janela_s = fator * 3600

        for v in velas:
            ts_v = float(v[0])
            if eh_b3:
                d_brt = dt.datetime.fromtimestamp(ts_v, tz=TZ_BRT)
                bucket = (d_brt.date().toordinal(), max(0, (d_brt.hour - 10)) // fator)
            else:
                bucket = (0, int(ts_v // janela_s))
            if bucket != chave_atual:
                if bloco_atual:
                    blocos.append(bloco_atual)
                bloco_atual = [v]
                chave_atual = bucket
            else:
                bloco_atual.append(v)
        if bloco_atual:
            blocos.append(bloco_atual)
    else:
        for idx in range(0, len(velas), fator):
            blocos.append(velas[idx : idx + fator])

    agregadas: List[Tuple[float, float, float, float, float, float]] = []
    for b in blocos:
        if not b:
            continue
        agregadas.append(
            (
                b[0][0],
                b[0][1],
                max(x[2] for x in b),
                min(x[3] for x in b),
                b[-1][4],
                sum(x[5] for x in b),
            )
        )
    return agregadas


def _parse_float_flex(val: Any) -> float:
    s = str(val or "").strip().replace(" ", "")
    if not s:
        return 0.0
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        partes = s.split(",")
        if len(partes) == 2 and len(partes[1]) == 3 and len(partes[0]) <= 3:
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return 0.0


def _parse_timestamp_csv_br(data_str: str, hora_str: str = "") -> Optional[float]:
    txt = f"{data_str.strip()} {hora_str.strip()}".strip()
    if not txt:
        return None
    if re.fullmatch(r"\d{10}(?:\.\d+)?", txt):
        return float(txt)
    if re.fullmatch(r"\d{13}", txt):
        return float(txt) / 1000.0
    for fmt in (
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y.%m.%d %H:%M:%S",
        "%Y.%m.%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%d/%m/%Y",
        "%Y-%m-%d",
    ):
        try:
            d_obj = dt.datetime.strptime(txt[:19], fmt)
            return d_obj.replace(tzinfo=TZ_BRT).timestamp()
        except ValueError:
            continue
    return None


def _carregar_velas_csv_local(
    ativo: AtivoMonitorado,
    intervalo_str: str,
    ts_inicio: float,
    ts_fim: float,
    texto_original: str = "",
    base_dir: Optional[Path] = None,
) -> Tuple[List[Tuple[float, float, float, float, float, float]], str]:
    """Lê candles históricos de CSV exportado do ProfitChart/MT5/TradingView em `data/intraday/`.
    Exemplos de nomes aceitos: `WIN_15m.csv`, `WINFUT_15m.csv`, `IBOV_15m.csv`, `WDO_15m.csv`, `PETR4_15m.csv`.
    """
    pasta = base_dir or INTRADAY_CSV_DIR
    if not pasta.exists() or not pasta.is_dir():
        return [], ""

    tf = (intervalo_str or "15m").strip().lower()
    t_low = (texto_original or "").lower()
    aliases_busca: List[str] = []
    if re.search(r"\b(?:win|winfut|mini[\s-]*[íi]ndice)\b", t_low) or ativo.simbolo.upper() == "IBOV":
        aliases_busca.extend(["WIN", "WINFUT", "IND", "INDFUT", "IBOV"])
    if re.search(r"\b(?:wdo|wdofut|mini[\s-]*d[óo]lar)\b", t_low) or ativo.simbolo.upper() == "USDBRL":
        aliases_busca.extend(["WDO", "WDOFUT", "DOL", "DOLFUT", "USDBRL"])
    aliases_busca.append(ativo.simbolo.upper())

    arquivos_cand: List[Path] = []
    vistos_arq: Set[str] = set()
    for alias in aliases_busca:
        for pad in (f"{alias}_{tf}.csv", f"{alias.lower()}_{tf}.csv", f"{alias}-{tf}.csv", f"{alias}.csv"):
            p = pasta / pad
            if p.exists() and str(p) not in vistos_arq:
                vistos_arq.add(str(p))
                arquivos_cand.append(p)

    if not arquivos_cand:
        return [], ""

    for arq in arquivos_cand:
        try:
            conteudo = arq.read_text(encoding="utf-8-sig", errors="ignore")
            amostra = conteudo[:2048]
            delim = ";" if amostra.count(";") >= amostra.count(",") else ","
            leitor = csv.reader(io.StringIO(conteudo), delimiter=delim)
            linhas = [ln for ln in leitor if ln and any(c.strip() for c in ln)]
            if len(linhas) < 2:
                continue

            cab = [c.strip().lower() for c in linhas[0]]
            idx_dt = next((i for i, h in enumerate(cab) if h in ("data", "date", "datetime", "time", "timestamp", "<date>")), 0)
            idx_hr = next((i for i, h in enumerate(cab) if h in ("hora", "horario", "horário", "<time>") and i != idx_dt), -1)
            idx_o = next((i for i, h in enumerate(cab) if h in ("abertura", "open", "<open>")), -1)
            idx_h = next((i for i, h in enumerate(cab) if h in ("maxima", "máxima", "high", "<high>")), -1)
            idx_l = next((i for i, h in enumerate(cab) if h in ("minima", "mínima", "low", "<low>")), -1)
            idx_c = next((i for i, h in enumerate(cab) if h in ("fechamento", "close", "<close>")), -1)
            idx_v = next((i for i, h in enumerate(cab) if h in ("volume", "vol", "<tickvol>", "<vol>")), -1)

            tem_cabecalho = idx_o >= 0 and idx_c >= 0
            if not tem_cabecalho:
                # Fallback posicional: Data, [Hora], Open, High, Low, Close, [Vol]
                if len(linhas[0]) >= 6 and ":" in linhas[0][1]:
                    idx_dt, idx_hr, idx_o, idx_h, idx_l, idx_c, idx_v = 0, 1, 2, 3, 4, 5, (6 if len(linhas[0]) > 6 else -1)
                elif len(linhas[0]) >= 5:
                    idx_dt, idx_hr, idx_o, idx_h, idx_l, idx_c, idx_v = 0, -1, 1, 2, 3, 4, (5 if len(linhas[0]) > 5 else -1)
                else:
                    continue

            velas_csv: List[Tuple[float, float, float, float, float, float]] = []
            for row in (linhas[1:] if tem_cabecalho else linhas):
                if len(row) <= max(idx_dt, idx_o, idx_h, idx_l, idx_c):
                    continue
                ts_r = _parse_timestamp_csv_br(row[idx_dt], row[idx_hr] if idx_hr >= 0 else "")
                if ts_r is None:
                    continue
                if not (ts_inicio <= ts_r <= ts_fim):
                    continue
                o = _parse_float_flex(row[idx_o])
                h = _parse_float_flex(row[idx_h])
                l = _parse_float_flex(row[idx_l])
                c = _parse_float_flex(row[idx_c])
                v = _parse_float_flex(row[idx_v]) if idx_v >= 0 and idx_v < len(row) else 0.0
                if c > 0 and o > 0:
                    velas_csv.append((ts_r, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))

            if velas_csv:
                velas_csv.sort(key=lambda x: x[0])
                return velas_csv, f"CSV Local ({arq.name})"
        except Exception as exc:
            logger.debug("Aviso ao ler CSV local %s: %s", arq.name, str(exc)[:90])
            continue

    return [], ""


def obter_velas_historicas_periodo(
    ativo: AtivoMonitorado,
    intervalo_str: str,
    ts_inicio: float,
    ts_fim: float,
    texto_original: str = "",
) -> Tuple[List[Tuple[float, float, float, float, float, float]], str]:
    """Coleta candles intradiários reais para uma data/período específico:
    1) CSV local em `data/intraday/` (ProfitChart/MT5 — funciona para qualquer ano e contrato WIN/WDO);
    2) Binance Vision/API com `startTime`/`endTime` (Cripto — funciona para qualquer ano desde 2017 em 5m/15m/30m/1h/4h);
    3) Yahoo Finance v8 com `period1`/`period2` (B3/FX/Ouro dentro da janela de retenção: 58d p/ 5m-30m, 720d p/ 1h-4h).
    """
    tf = (intervalo_str or "15m").strip().lower()
    if tf not in ("5m", "15m", "30m", "1h", "4h"):
        return [], ""

    # 1. CSV Local (prioridade máxima — permite WIN/WDO/B3 antigos exportados do Profit/MT5)
    velas_csv, fonte_csv = _carregar_velas_csv_local(
        ativo=ativo,
        intervalo_str=tf,
        ts_inicio=ts_inicio,
        ts_fim=ts_fim,
        texto_original=texto_original,
    )
    if velas_csv:
        return velas_csv, fonte_csv

    if not hasattr(requests, "get"):
        return [], ""

    # 2. Cripto via Binance com startTime/endTime (histórico intradiário multi-ano real!)
    if ativo.screener == "crypto":
        start_ms = int(max(0.0, ts_inicio) * 1000.0)
        end_ms = int(ts_fim * 1000.0)
        for base_url, nome_f in (
            ("https://data-api.binance.vision/api/v3/klines", f"Binance Vision ({tf})"),
            ("https://api.binance.com/api/v3/klines", f"Binance ({tf})"),
        ):
            try:
                resp = _http_get(
                    base_url,
                    params={
                        "symbol": ativo.simbolo.upper(),
                        "interval": tf,
                        "startTime": start_ms,
                        "endTime": end_ms,
                        "limit": 1000,
                    },
                    headers=_HEADERS_NAVEGADOR,
                    timeout=8,
                )
                if resp.status_code != 200:
                    continue
                dados_k = resp.json() or []
                velas_bin: List[Tuple[float, float, float, float, float, float]] = []
                for k in dados_k:
                    if isinstance(k, list) and len(k) >= 6:
                        ts_k = _num(k[0]) / 1000.0
                        c = _num(k[4])
                        if c > 0 and ts_inicio <= ts_k <= ts_fim:
                            o, h, l, v = _num(k[1], c), _num(k[2], c), _num(k[3], c), _num(k[5])
                            velas_bin.append((ts_k, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))
                if velas_bin:
                    return velas_bin, nome_f
            except Exception:
                continue
        return [], ""

    # 3. B3 / Forex / Ouro / BDRs via Yahoo Finance v8 (period1/period2 dentro do limite de retenção)
    agora_ts = dt.datetime.now(dt.timezone.utc).timestamp()
    dias_atras = (agora_ts - ts_inicio) / 86400.0
    limite_yf = 58.0 if tf in ("5m", "15m", "30m") else 720.0
    if dias_atras > limite_yf:
        return [], ""

    yf_sym = _mapear_simbolo_yahoo(ativo)
    yf_int = "60m" if tf in ("1h", "4h") else tf
    fator_agg = 4 if tf == "4h" else 1
    p1 = int(max(0.0, ts_inicio - 3600.0))
    p2 = int(min(agora_ts, ts_fim + 3600.0))

    for host_yf in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
        try:
            resp_yf = _http_get(
                f"https://{host_yf}/v8/finance/chart/{yf_sym}",
                params={"interval": yf_int, "period1": p1, "period2": p2, "includePrePost": "false", "events": "div,split"},
                headers=_HEADERS_NAVEGADOR,
                timeout=8,
            )
            if resp_yf.status_code != 200:
                continue
            res0 = ((resp_yf.json() or {}).get("chart", {}).get("result") or [{}])[0] or {}
            timestamps = res0.get("timestamp") or []
            q0 = ((res0.get("indicators", {}).get("quote") or [{}])[0]) or {}
            opens = q0.get("open") or []
            highs = q0.get("high") or []
            lows = q0.get("low") or []
            closes = q0.get("close") or []
            vols = q0.get("volume") or []
            brutas: List[Tuple[float, float, float, float, float, float]] = []
            for i in range(min(len(closes), len(opens), len(highs), len(lows), len(timestamps))):
                c = _num(closes[i])
                if c <= 0:
                    continue
                ts_i = _num(timestamps[i])
                o, h, l = _num(opens[i], c), _num(highs[i], c), _num(lows[i], c)
                v = _num(vols[i] if i < len(vols) else 0.0)
                if ts_inicio <= ts_i <= ts_fim:
                    brutas.append((ts_i, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))
            if brutas:
                proc = _agregar_velas_bloco(brutas, fator_agg, screener=ativo.screener) if fator_agg > 1 else brutas
                return proc, f"Yahoo Finance ({tf})"
        except Exception:
            continue

    return [], ""


def obter_velas_reais_mercado(
    ativo: AtivoMonitorado,
    intervalo_str: str = "1d",
    qtd: int = 260,
) -> Tuple[List[Tuple[float, float, float, float, float, float]], str]:
    """Busca >= 260 velas OHLCV 100% REAIS para convergência exata de SMA(200), EMA, Wilder RSI/ATR/ADX e XGBoost."""
    tf = (intervalo_str or "1d").lower().strip()
    chave = f"{ativo.exchange}:{ativo.simbolo}:{tf}"
    agora_m = time.monotonic()
    if chave in _CACHE_VELAS_REAIS:
        ts_c, velas_c = _CACHE_VELAS_REAIS[chave]
        if (agora_m - ts_c) <= _CACHE_TTL_SEGUNDOS and len(velas_c) >= min(qtd, 30):
            return list(velas_c[-qtd:]), "CACHE_REAL"

    if not hasattr(requests, "get"):
        return [], ""

    velas: List[Tuple[float, float, float, float, float, float]] = []
    fonte = ""
    qtd_busca = max(qtd, 260)

    # 1. CRIPTOMOEDAS: Binance Vision CDN + CryptoCompare
    if ativo.screener == "crypto":
        mapa_bin = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h", "1d": "1d", "1w": "1w"}
        int_bin = mapa_bin.get(tf, "1d")
        for base_url, nome_f in (
            ("https://data-api.binance.vision/api/v3/klines", "Binance Vision"),
            ("https://api.binance.com/api/v3/klines", "Binance"),
        ):
            try:
                resp = _http_get(
                    base_url,
                    params={"symbol": ativo.simbolo.upper(), "interval": int_bin, "limit": min(1000, qtd_busca)},
                    headers=_HEADERS_NAVEGADOR,
                    timeout=7,
                )
                if resp.status_code == 200:
                    dados_k = resp.json() or []
                    for k in dados_k:
                        if isinstance(k, list) and len(k) >= 6:
                            ts_k = _num(k[0]) / 1000.0
                            o, h, l, c, v = _num(k[1]), _num(k[2]), _num(k[3]), _num(k[4]), _num(k[5])
                            if c > 0:
                                velas.append((ts_k, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))
                    if len(velas) >= 20:
                        fonte = nome_f
                        break
                    velas.clear()
            except Exception:
                velas.clear()

        if len(velas) < 20:
            moeda_base = ativo.simbolo.upper()[:-4] if ativo.simbolo.upper().endswith("USDT") else ativo.simbolo.upper()
            mapa_cc = {
                "5m": ("histominute", 5),
                "15m": ("histominute", 15),
                "30m": ("histominute", 30),
                "1h": ("histohour", 1),
                "4h": ("histohour", 4),
                "1d": ("histoday", 1),
                "1w": ("histoday", 7),
            }
            ep_cc, agg_cc = mapa_cc.get(tf, ("histoday", 1))
            try:
                resp_cc = _http_get(
                    f"https://min-api.cryptocompare.com/data/v2/{ep_cc}",
                    params={"fsym": moeda_base, "tsym": "USDT", "limit": min(2000, qtd_busca), "aggregate": agg_cc},
                    headers=_HEADERS_NAVEGADOR,
                    timeout=7,
                )
                if resp_cc.status_code == 200:
                    lista_cc = ((resp_cc.json() or {}).get("Data") or {}).get("Data") or []
                    for item in lista_cc:
                        if isinstance(item, dict):
                            c = _num(item.get("close"))
                            if c <= 0:
                                continue
                            ts_i = _num(item.get("time"))
                            o = _num(item.get("open"), c)
                            h = max(_num(item.get("high"), c), o, c)
                            l = min(_num(item.get("low"), c), o, c)
                            v = _num(item.get("volumefrom") or item.get("volumeto"))
                            velas.append((ts_i, o, h, l, c, max(v, 0.0)))
                    if len(velas) >= 20:
                        fonte = "CryptoCompare"
            except Exception:
                velas.clear()

    # 2. B3, MINI-ÍNDICE, DÓLAR, OURO, BDRs (e Fallback Cripto 3): Yahoo Finance v8 (janelas amplas p/ SMA 200 real)
    if len(velas) < 20:
        yf_sym = _mapear_simbolo_yahoo(ativo)
        simbolos_yf = [yf_sym]
        if ativo.simbolo.upper() == "XAUUSD":
            simbolos_yf.append("XAUUSD=X")
        elif ativo.simbolo.upper() == "XAGUSD":
            simbolos_yf.append("XAGUSD=X")

        mapa_yf = {
            "5m": ("5m", "10d", 1),
            "15m": ("15m", "1mo", 1),
            "30m": ("30m", "1mo", 1),
            "1h": ("60m", "3mo", 1),
            "4h": ("60m", "1y", 4),
            "1d": ("1d", "2y", 1),
            "1w": ("1wk", "5y", 1),
        }
        yf_int, yf_rng, fator_agg = mapa_yf.get(tf, ("1d", "2y", 1))

        for sym_try in simbolos_yf:
            if len(velas) >= 20:
                break
            for host_yf in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
                try:
                    resp_yf = _http_get(
                        f"https://{host_yf}/v8/finance/chart/{sym_try}",
                        params={"interval": yf_int, "range": yf_rng, "includePrePost": "false", "events": "div,split"},
                        headers=_HEADERS_NAVEGADOR,
                        timeout=8,
                    )
                    if resp_yf.status_code != 200:
                        continue
                    res0 = ((resp_yf.json() or {}).get("chart", {}).get("result") or [{}])[0] or {}
                    timestamps = res0.get("timestamp") or []
                    q0 = ((res0.get("indicators", {}).get("quote") or [{}])[0]) or {}
                    opens = q0.get("open") or []
                    highs = q0.get("high") or []
                    lows = q0.get("low") or []
                    closes = q0.get("close") or []
                    vols = q0.get("volume") or []

                    brutas: List[Tuple[float, float, float, float, float, float]] = []
                    n_pts = min(len(closes), len(opens), len(highs), len(lows))
                    for i in range(n_pts):
                        c = _num(closes[i])
                        if c <= 0:
                            continue
                        ts_i = _num(timestamps[i] if i < len(timestamps) else (time.time() - (n_pts - i) * 3600))
                        o = _num(opens[i], c)
                        h = max(_num(highs[i], c), o, c)
                        l = min(_num(lows[i], c), o, c)
                        v = _num(vols[i] if i < len(vols) else 0.0)
                        brutas.append((ts_i, o, h, l, c, max(v, 0.0)))

                    brutas = _ajustar_velas_intradiarias_proventos_yahoo(brutas, res0, ativo.screener)
                    meta_yf = res0.get("meta") or {}
                    preco_live_yf = _num(meta_yf.get("regularMarketPrice"))
                    if brutas and preco_live_yf > 0:
                        ult = brutas[-1]
                        if abs(preco_live_yf - ult[4]) / max(ult[4], 1e-9) <= 0.04:
                            brutas[-1] = (
                                ult[0],
                                ult[1],
                                max(ult[2], preco_live_yf),
                                min(ult[3], preco_live_yf),
                                preco_live_yf,
                                ult[5],
                            )

                    processadas = _agregar_velas_bloco(brutas, fator_agg, screener=ativo.screener) if fator_agg > 1 else brutas
                    if len(processadas) >= 15:
                        velas = processadas
                        fonte = "Yahoo Finance"
                        break
                except Exception:
                    velas.clear()

    # 3. Fallback Diário/Semanal Stooq CSV
    if len(velas) < 15 and tf in ("1d", "1w"):
        s_up = ativo.simbolo.upper()
        stooq_sym = (
            "^bvp"
            if s_up == "IBOV"
            else (f"{s_up.lower()}.br" if ativo.screener == "brazil" else s_up.lower())
        )
        int_stq = "w" if tf == "1w" else "d"
        try:
            resp_stq = _http_get(
                "https://stooq.com/q/d/l/",
                params={"s": stooq_sym, "i": int_stq},
                headers=_HEADERS_NAVEGADOR,
                timeout=8,
            )
            if resp_stq.status_code == 200 and "Date,Open,High,Low,Close" in resp_stq.text:
                linhas_csv = [ln.strip() for ln in resp_stq.text.splitlines() if ln.strip()][1:]
                for ln in linhas_csv[-qtd_busca:]:
                    partes = ln.split(",")
                    if len(partes) >= 5:
                        try:
                            dt_d = dt.datetime.strptime(partes[0], "%Y-%m-%d").replace(tzinfo=TZ_BRT)
                            ts_d = dt_d.timestamp()
                        except Exception:
                            ts_d = time.time()
                        o, h, l, c = _num(partes[1]), _num(partes[2]), _num(partes[3]), _num(partes[4])
                        v = _num(partes[5]) if len(partes) >= 6 else 0.0
                        if c > 0:
                            velas.append((ts_d, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))
                if len(velas) >= 15:
                    fonte = "Stooq Market Data"
        except Exception:
            velas.clear()

    if len(velas) >= 15:
        recorte = velas[-qtd_busca:]
        _CACHE_VELAS_REAIS[chave] = (time.monotonic(), recorte)
        return list(recorte[-qtd:]), fonte

    return [], ""


def _calc_ema_serie(valores: List[float], periodo: int) -> List[float]:
    return calc_ema_serie_causal(valores, periodo)


def _calc_rsi_wilder_serie(closes: List[float], periodo: int = 14) -> List[float]:
    """Calcula a série RSI(14) exata pelo método RMA de Wilder (idêntico ao TradingView e ProfitChart)."""
    n = len(closes)
    if n < 2:
        return [50.0] * n
    rsis = [50.0] * n
    ganhos = [0.0] * n
    perdas = [0.0] * n
    for i in range(1, n):
        diff = closes[i] - closes[i - 1]
        ganhos[i] = max(diff, 0.0)
        perdas[i] = max(-diff, 0.0)

    p = min(periodo, n - 1)
    avg_gain = sum(ganhos[1 : p + 1]) / float(max(p, 1))
    avg_loss = sum(perdas[1 : p + 1]) / float(max(p, 1))
    rsis[p] = 100.0 if avg_loss <= 1e-12 else (100.0 - (100.0 / (1.0 + avg_gain / avg_loss)))

    for i in range(p + 1, n):
        avg_gain = (avg_gain * (periodo - 1) + ganhos[i]) / float(periodo)
        avg_loss = (avg_loss * (periodo - 1) + perdas[i]) / float(periodo)
        rsis[i] = 100.0 if avg_loss <= 1e-12 else (100.0 - (100.0 / (1.0 + avg_gain / avg_loss)))
    return rsis


def _calc_atr_wilder_serie(highs: List[float], lows: List[float], closes: List[float], periodo: int = 14) -> List[float]:
    n = len(closes)
    if n == 0:
        return []
    trs: List[float] = [max(highs[0] - lows[0], closes[0] * 0.004)]
    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    p = min(periodo, n)
    media_inicial = sum(trs[:p]) / float(max(p, 1))
    atrs = [max(media_inicial, closes[i] * 0.003) for i in range(p)]
    atr_atual = media_inicial
    for i in range(p, n):
        atr_atual = (atr_atual * (periodo - 1) + trs[i]) / float(periodo)
        atrs.append(max(atr_atual, closes[i] * 0.003))
    return atrs


def _calc_atr_wilder(highs: List[float], lows: List[float], closes: List[float], periodo: int = 14) -> float:
    serie = _calc_atr_wilder_serie(highs, lows, closes, periodo)
    return serie[-1] if serie else 0.0


def obter_historico_10_anos(
    ativo: AtivoMonitorado,
    ajustar_proventos: bool = True,
) -> Tuple[List[Tuple[float, float, float, float, float, float]], str]:
    """Busca 10 ANOS completos de dados históricos reais (~2.520 a 3.650 velas diárias OHLCV)
    com cache de 30 minutos. Armazena simultaneamente a série ajustada por proventos (`ADJ`, para backtest/ML)
    e a série nominal de tela (`RAW`, para consultas de cotações históricas exatas da época).
    """
    sufixo_modo = "ADJ" if ajustar_proventos else "RAW"
    chave = f"{ativo.exchange}:{ativo.simbolo}:10Y:{sufixo_modo}"
    chave_adj = f"{ativo.exchange}:{ativo.simbolo}:10Y:ADJ"
    chave_raw = f"{ativo.exchange}:{ativo.simbolo}:10Y:RAW"
    agora_m = time.monotonic()
    if chave in _CACHE_HISTORICO_10A:
        ts_c, velas_c, fonte_c = _CACHE_HISTORICO_10A[chave]
        if (agora_m - ts_c) <= _CACHE_10A_TTL_SEGUNDOS and len(velas_c) >= 40:
            return velas_c, fonte_c

    if not hasattr(requests, "get"):
        return [], ""

    velas: List[Tuple[float, float, float, float, float, float]] = []
    velas_nominais_par: List[Tuple[float, float, float, float, float, float]] = []
    fonte = ""

    # 1. Yahoo Finance v8 (range=10y, interval=1d): retorna 10 anos em 1 requisição para B3, WIN/IBOV, WDO, Ouro, BDRs e Cripto
    yf_sym = _mapear_simbolo_yahoo(ativo)
    simbolos_yf = [yf_sym]
    if ativo.simbolo.upper() == "XAUUSD":
        simbolos_yf.append("XAUUSD=X")
    elif ativo.simbolo.upper() == "XAGUSD":
        simbolos_yf.append("XAGUSD=X")

    for sym_try in simbolos_yf:
        if len(velas) >= 200:
            break
        for host_yf in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
            try:
                resp_yf = _http_get(
                    f"https://{host_yf}/v8/finance/chart/{sym_try}",
                    params={"interval": "1d", "range": "10y", "includePrePost": "false"},
                    headers=_HEADERS_NAVEGADOR,
                    timeout=9,
                )
                if resp_yf.status_code != 200:
                    continue
                res0 = ((resp_yf.json() or {}).get("chart", {}).get("result") or [{}])[0] or {}
                timestamps = res0.get("timestamp") or []
                q0 = ((res0.get("indicators", {}).get("quote") or [{}])[0]) or {}
                adj_list = ((res0.get("indicators", {}).get("adjclose") or [{}])[0] or {}).get("adjclose") or []
                opens = q0.get("open") or []
                highs = q0.get("high") or []
                lows = q0.get("low") or []
                closes = q0.get("close") or []
                vols = q0.get("volume") or []
                usar_adj = (ativo.screener == "brazil") and (len(adj_list) == len(closes))
                n_pts = min(len(closes), len(opens), len(highs), len(lows))
                coletadas_adj: List[Tuple[float, float, float, float, float, float]] = []
                coletadas_raw: List[Tuple[float, float, float, float, float, float]] = []
                for i in range(n_pts):
                    c_raw = _num(closes[i])
                    if c_raw <= 0:
                        continue
                    ts_i = _num(timestamps[i] if i < len(timestamps) else 0.0)
                    o_raw = _num(opens[i], c_raw)
                    h_raw = max(_num(highs[i], c_raw), o_raw, c_raw)
                    l_raw = min(_num(lows[i], c_raw), o_raw, c_raw)
                    v = max(_num(vols[i] if i < len(vols) else 0.0), 0.0)
                    coletadas_raw.append((ts_i, o_raw, h_raw, l_raw, c_raw, v))

                    fator_adj = 1.0
                    if usar_adj and adj_list[i] is not None:
                        adj_c = _num(adj_list[i])
                        if adj_c > 0 and 0.02 <= (adj_c / c_raw) <= 20.0:
                            fator_adj = adj_c / c_raw
                    c_a = c_raw * fator_adj
                    o_a = o_raw * fator_adj
                    h_a = max(h_raw * fator_adj, o_a, c_a)
                    l_a = min(l_raw * fator_adj, o_a, c_a)
                    coletadas_adj.append((ts_i, o_a, h_a, l_a, c_a, v))
                if len(coletadas_adj) >= 40:
                    velas = coletadas_adj
                    velas_nominais_par = coletadas_raw
                    fonte = "Yahoo Finance 10Y"
                    break
            except Exception:
                velas.clear()
                velas_nominais_par.clear()

    # 2. Cripto Multi-Página Binance Vision CDN (até 4x1000 = 4.000 dias ~ 10,9 anos)
    if ativo.screener == "crypto" and len(velas) < 365:
        for base_url, nome_f in (
            ("https://data-api.binance.vision/api/v3/klines", "Binance Vision 10Y"),
            ("https://api.binance.com/api/v3/klines", "Binance 10Y"),
        ):
            blocos_paginados: List[List[Tuple[float, float, float, float, float, float]]] = []
            end_time_ms: Optional[int] = None
            menor_ts_anterior: Optional[int] = None
            try:
                for _ in range(4):
                    params_b: Dict[str, Any] = {"symbol": ativo.simbolo.upper(), "interval": "1d", "limit": 1000}
                    if end_time_ms is not None:
                        params_b["endTime"] = end_time_ms
                    resp_b = _http_get(base_url, params=params_b, headers=_HEADERS_NAVEGADOR, timeout=8)
                    if resp_b.status_code != 200:
                        break
                    dados_k = resp_b.json() or []
                    if not dados_k or not isinstance(dados_k, list):
                        break
                    ts_primeiro_ms = int(_num(dados_k[0][0])) if isinstance(dados_k[0], list) and dados_k[0] else 0
                    if menor_ts_anterior is not None and ts_primeiro_ms >= menor_ts_anterior:
                        break
                    menor_ts_anterior = ts_primeiro_ms
                    pagina: List[Tuple[float, float, float, float, float, float]] = []
                    for k in dados_k:
                        if isinstance(k, list) and len(k) >= 6:
                            c = _num(k[4])
                            if c > 0:
                                o, h, l, v = _num(k[1], c), _num(k[2], c), _num(k[3], c), _num(k[5])
                                pagina.append((_num(k[0]) / 1000.0, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))
                    if not pagina:
                        break
                    blocos_paginados.append(pagina)
                    if len(dados_k) < 1000 or ts_primeiro_ms <= 0:
                        break
                    end_time_ms = ts_primeiro_ms - 1
                combinadas: List[Tuple[float, float, float, float, float, float]] = []
                for bl in reversed(blocos_paginados):
                    combinadas.extend(bl)
                if len(combinadas) > len(velas) and len(combinadas) >= 40:
                    velas = combinadas[-3655:]
                    fonte = nome_f
                    break
            except Exception:
                pass

    # 3. Fallback Stooq 10 Anos CSV (B3, Forex e Metais)
    if len(velas) < 200 and ativo.screener != "crypto":
        s_up = ativo.simbolo.upper()
        stooq_sym = "^bvp" if s_up == "IBOV" else (f"{s_up.lower()}.br" if ativo.screener == "brazil" else s_up.lower())
        try:
            resp_stq = _http_get(
                "https://stooq.com/q/d/l/",
                params={"s": stooq_sym, "i": "d"},
                headers=_HEADERS_NAVEGADOR,
                timeout=9,
            )
            if resp_stq.status_code == 200 and "Date,Open,High,Low,Close" in resp_stq.text:
                linhas_csv = [ln.strip() for ln in resp_stq.text.splitlines() if ln.strip()][1:]
                coletadas_stq: List[Tuple[float, float, float, float, float, float]] = []
                for ln in linhas_csv[-2600:]:
                    partes = ln.split(",")
                    if len(partes) >= 5:
                        c = _num(partes[4])
                        if c <= 0:
                            continue
                        try:
                            ts_d = dt.datetime.strptime(partes[0], "%Y-%m-%d").replace(tzinfo=TZ_BRT).timestamp()
                        except Exception:
                            ts_d = time.time()
                        o, h, l = _num(partes[1], c), _num(partes[2], c), _num(partes[3], c)
                        v = _num(partes[5]) if len(partes) >= 6 else 0.0
                        coletadas_stq.append((ts_d, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))
                if len(coletadas_stq) > len(velas) and len(coletadas_stq) >= 40:
                    velas = coletadas_stq
                    fonte = "Stooq 10Y"
        except Exception:
            pass

    if len(velas) >= 40:
        ts_save = time.monotonic()
        _CACHE_HISTORICO_10A[chave_adj] = (ts_save, velas, fonte)
        _CACHE_HISTORICO_10A[chave_raw] = (ts_save, velas_nominais_par if velas_nominais_par else velas, fonte)
        return (_CACHE_HISTORICO_10A[chave][1], fonte)

    return [], ""


def obter_historico_backtest_timeframe(
    ativo: AtivoMonitorado,
    intervalo_str: str = "1d",
) -> Tuple[List[Tuple[float, float, float, float, float, float]], str]:
    """Busca série histórica coerente com o `intervalo_str` solicitado (impede mistura de 5m/15m com velas 1d)."""
    tf = (intervalo_str or "1d").strip().lower()
    if tf == "1d":
        return obter_historico_10_anos(ativo)

    chave_tf = f"{ativo.exchange}:{ativo.simbolo}:HIST:{tf}"
    agora_m = time.monotonic()
    if chave_tf in _CACHE_HISTORICO_TF:
        ts_c, velas_c, fonte_c = _CACHE_HISTORICO_TF[chave_tf]
        if (agora_m - ts_c) <= _CACHE_10A_TTL_SEGUNDOS and len(velas_c) >= 60:
            return velas_c, fonte_c

    if tf == "1w":
        velas_d, fonte_d = obter_historico_10_anos(ativo)
        if len(velas_d) >= 50:
            semanas: List[List[Tuple[float, float, float, float, float, float]]] = []
            iso_atual: Optional[Tuple[int, int]] = None
            bloco_s: List[Tuple[float, float, float, float, float, float]] = []
            for v in velas_d:
                iso_cal = dt.datetime.fromtimestamp(v[0], tz=dt.timezone.utc).isocalendar()
                chave_iso = (int(iso_cal[0]), int(iso_cal[1]))
                if chave_iso != iso_atual:
                    if bloco_s:
                        semanas.append(bloco_s)
                    bloco_s = [v]
                    iso_atual = chave_iso
                else:
                    bloco_s.append(v)
            if bloco_s:
                semanas.append(bloco_s)
            velas_w = [
                (b[0][0], b[0][1], max(x[2] for x in b), min(x[3] for x in b), b[-1][4], sum(x[5] for x in b))
                for b in semanas
                if b
            ]
            if len(velas_w) >= 50:
                _CACHE_HISTORICO_TF[chave_tf] = (agora_m, velas_w, f"{fonte_d} (1W)")
                return velas_w, f"{fonte_d} (1W)"

    if not hasattr(requests, "get"):
        return [], ""

    velas: List[Tuple[float, float, float, float, float, float]] = []
    fonte = ""

    # Intradiário Cripto: paginação Binance (até 4.000 velas do exato timeframe 5m/15m/30m/1h/4h)
    if ativo.screener == "crypto" and tf in ("5m", "15m", "30m", "1h", "4h"):
        for base_url, nome_f in (
            ("https://data-api.binance.vision/api/v3/klines", f"Binance Vision ({tf})"),
            ("https://api.binance.com/api/v3/klines", f"Binance ({tf})"),
        ):
            blocos_p: List[List[Tuple[float, float, float, float, float, float]]] = []
            end_ms: Optional[int] = None
            menor_ant: Optional[int] = None
            try:
                for _ in range(4):
                    p_req: Dict[str, Any] = {"symbol": ativo.simbolo.upper(), "interval": tf, "limit": 1000}
                    if end_ms is not None:
                        p_req["endTime"] = end_ms
                    r_b = _http_get(base_url, params=p_req, headers=_HEADERS_NAVEGADOR, timeout=8)
                    if r_b.status_code != 200:
                        break
                    dk = r_b.json() or []
                    if not dk or not isinstance(dk, list):
                        break
                    ts0_ms = int(_num(dk[0][0])) if isinstance(dk[0], list) and dk[0] else 0
                    if menor_ant is not None and ts0_ms >= menor_ant:
                        break
                    menor_ant = ts0_ms
                    pag: List[Tuple[float, float, float, float, float, float]] = []
                    for k in dk:
                        if isinstance(k, list) and len(k) >= 6:
                            c = _num(k[4])
                            if c > 0:
                                o, h, l, v = _num(k[1], c), _num(k[2], c), _num(k[3], c), _num(k[5])
                                pag.append((_num(k[0]) / 1000.0, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))
                    if not pag:
                        break
                    blocos_p.append(pag)
                    if len(dk) < 1000 or ts0_ms <= 0:
                        break
                    end_ms = ts0_ms - 1
                comb: List[Tuple[float, float, float, float, float, float]] = []
                for bl in reversed(blocos_p):
                    comb.extend(bl)
                if len(comb) >= 120:
                    velas = comb
                    fonte = nome_f
                    break
            except Exception:
                pass

    # Intradiário B3 / Forex / Ouro / BDRs (e fallback Cripto): janela máxima nativa do Yahoo Finance no mesmo timeframe
    if len(velas) < 120:
        yf_sym = _mapear_simbolo_yahoo(ativo)
        mapa_hist_yf = {
            "5m": ("5m", "60d", 1),
            "15m": ("15m", "60d", 1),
            "30m": ("30m", "60d", 1),
            "1h": ("60m", "730d", 1),
            "4h": ("60m", "730d", 4),
            "1w": ("1wk", "10y", 1),
        }
        yf_int, yf_rng, fator_agg = mapa_hist_yf.get(tf, ("60m", "730d", 1))
        for host_yf in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
            try:
                resp_yf = _http_get(
                    f"https://{host_yf}/v8/finance/chart/{yf_sym}",
                    params={"interval": yf_int, "range": yf_rng, "includePrePost": "false", "events": "div,split"},
                    headers=_HEADERS_NAVEGADOR,
                    timeout=9,
                )
                if resp_yf.status_code != 200:
                    continue
                res0 = ((resp_yf.json() or {}).get("chart", {}).get("result") or [{}])[0] or {}
                timestamps = res0.get("timestamp") or []
                q0 = ((res0.get("indicators", {}).get("quote") or [{}])[0]) or {}
                opens = q0.get("open") or []
                highs = q0.get("high") or []
                lows = q0.get("low") or []
                closes = q0.get("close") or []
                vols = q0.get("volume") or []
                n_pts = min(len(closes), len(opens), len(highs), len(lows))
                brutas: List[Tuple[float, float, float, float, float, float]] = []
                for i in range(n_pts):
                    c = _num(closes[i])
                    if c <= 0:
                        continue
                    ts_i = _num(timestamps[i] if i < len(timestamps) else 0.0)
                    o, h, l = _num(opens[i], c), _num(highs[i], c), _num(lows[i], c)
                    v = _num(vols[i] if i < len(vols) else 0.0)
                    brutas.append((ts_i, o, max(h, o, c), min(l, o, c), c, max(v, 0.0)))
                brutas = _ajustar_velas_intradiarias_proventos_yahoo(brutas, res0, ativo.screener)
                proc = _agregar_velas_bloco(brutas, fator_agg, screener=ativo.screener) if fator_agg > 1 else brutas
                if len(proc) >= 60:
                    velas = proc
                    fonte = f"Yahoo Finance ({tf})"
                    break
            except Exception:
                pass

    if len(velas) >= 60:
        _CACHE_HISTORICO_TF[chave_tf] = (agora_m, velas, fonte)
        return velas, fonte

    return obter_velas_reais_mercado(ativo, tf, qtd=260)


def _calc_adx_wilder(
    highs: List[float], lows: List[float], closes: List[float], periodo: int = 14
) -> Tuple[float, float, float]:
    """Calcula (ADX, +DI, -DI) com suavização RMA de Wilder."""
    n = len(closes)
    if n < periodo + 2:
        return 20.0, 20.0, 20.0
    trs: List[float] = []
    pdm: List[float] = []
    ndm: List[float] = []
    for i in range(1, n):
        up = highs[i] - highs[i - 1]
        dn = lows[i - 1] - lows[i]
        pdm.append(up if (up > dn and up > 0) else 0.0)
        ndm.append(dn if (dn > up and dn > 0) else 0.0)
        tr = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        trs.append(tr)

    sm_tr = sum(trs[:periodo])
    sm_p = sum(pdm[:periodo])
    sm_n = sum(ndm[:periodo])
    dxs: List[float] = []
    di_p_last, di_n_last = 20.0, 20.0

    for i in range(periodo, len(trs)):
        if i > periodo:
            sm_tr = sm_tr - (sm_tr / periodo) + trs[i]
            sm_p = sm_p - (sm_p / periodo) + pdm[i]
            sm_n = sm_n - (sm_n / periodo) + ndm[i]
        di_p = 100.0 * (sm_p / max(sm_tr, 1e-9))
        di_n = 100.0 * (sm_n / max(sm_tr, 1e-9))
        dx = 100.0 * abs(di_p - di_n) / max(di_p + di_n, 1e-9)
        dxs.append(dx)
        di_p_last, di_n_last = di_p, di_n

    if not dxs:
        return 20.0, di_p_last, di_n_last
    p_dx = min(periodo, len(dxs))
    adx = sum(dxs[:p_dx]) / float(p_dx)
    for dx in dxs[p_dx:]:
        adx = (adx * (periodo - 1) + dx) / float(periodo)
    return round(adx, 2), round(di_p_last, 2), round(di_n_last, 2)


def _calcular_estrutura_velas_reais(
    velas: List[Tuple[float, float, float, float, float, float]],
    close: float,
    atr: float,
    vwma: float,
    casas: int,
) -> Dict[str, Any]:
    """Extrai Topos/Fundos Estruturais reais (Swing Highs & Swing Lows) e traça a Retração/Extensão
    de Fibonacci cronológica na perna de impulso ativa das últimas 55 velas reais.
    """
    janela = velas[-55:] if len(velas) >= 55 else velas
    atr_s = max(atr, close * 0.005, 1e-9)

    highs_j = [v[2] for v in janela]
    lows_j = [v[3] for v in janela]

    # 1. Detecta pivôs fractais locais (topos e fundos reais testados no gráfico)
    pivots_low: List[float] = []
    pivots_high: List[float] = []
    for i in range(2, len(janela) - 2):
        if lows_j[i] <= min(lows_j[i - 1], lows_j[i - 2], lows_j[i + 1], lows_j[i + 2]):
            pivots_low.append(lows_j[i])
        if highs_j[i] >= max(highs_j[i - 1], highs_j[i - 2], highs_j[i + 1], highs_j[i + 2]):
            pivots_high.append(highs_j[i])

    # Perna estrutural recente (últimas 45 velas) para traçar Fibonacci cronológico real
    perna = janela[-45:] if len(janela) >= 45 else janela
    idx_min = min(range(len(perna)), key=lambda k: perna[k][3])
    idx_max = max(range(len(perna)), key=lambda k: perna[k][2])
    fundo_perna = perna[idx_min][3]
    topo_perna = perna[idx_max][2]
    amp_fib = max(topo_perna - fundo_perna, atr_s * 1.5)

    if idx_min <= idx_max:
        perna_dir = "ALTA"
        f_382 = topo_perna - 0.382 * amp_fib
        f_500 = topo_perna - 0.500 * amp_fib
        f_618 = topo_perna - 0.618 * amp_fib
        f_ext_1618 = topo_perna + 0.618 * amp_fib
    else:
        perna_dir = "BAIXA"
        f_382 = fundo_perna + 0.382 * amp_fib
        f_500 = fundo_perna + 0.500 * amp_fib
        f_618 = fundo_perna + 0.618 * amp_fib
        piso_fib = max(fundo_perna * 0.005, 10.0 ** (-max(casas, 2)))
        f_ext_1618 = max(piso_fib, fundo_perna - 0.618 * amp_fib)

    # 2. Seleção de Suportes Reais abaixo do preço atual (prioriza Swing Lows reais do timeframe)
    abaixo = sorted(
        [p for p in (*pivots_low, fundo_perna, f_618, f_500) if 0 < p <= close - (0.28 * atr_s)],
        reverse=True,
    )
    sup_1 = abaixo[0] if abaixo else min(fundo_perna, close - 1.2 * atr_s)
    if sup_1 >= close:
        sup_1 = close - 1.2 * atr_s

    abaixo_2 = [p for p in (*pivots_low, fundo_perna) if 0 < p <= sup_1 - (0.5 * atr_s)]
    sup_2 = max(abaixo_2) if abaixo_2 else (sup_1 - 1.4 * atr_s)

    # 3. Seleção de Resistências Reais acima do preço atual (prioriza Swing Highs reais do timeframe)
    acima = sorted(
        [p for p in (*pivots_high, topo_perna, f_382, f_618) if p >= close + (0.35 * atr_s)]
    )
    res_1 = acima[0] if acima else max(topo_perna, close + 1.5 * atr_s)
    if res_1 <= close:
        res_1 = close + 1.5 * atr_s

    acima_2 = [p for p in (*pivots_high, topo_perna, f_ext_1618) if p >= res_1 + (0.6 * atr_s)]
    res_2 = min(acima_2) if acima_2 else (res_1 + 1.5 * atr_s)

    # Conta toques reais das velas nas zonas de Suporte 1 e Resistência 1
    tol = max(atr_s * 0.38, close * 0.004)
    toques_sup = max(1, sum(1 for v in janela if abs(min(v[3], v[4]) - sup_1) <= tol))
    toques_res = max(1, sum(1 for v in janela if abs(max(v[2], v[4]) - res_1) <= tol))

    dist_sup_atr = (close - sup_1) / atr_s
    dist_res_atr = (res_1 - close) / atr_s

    if dist_sup_atr <= 1.10 and close >= sup_1:
        zona_desc = "APOIADO EM SUPORTE CONSOLIDADO (Risco curto abaixo do suporte e espaço livre até a resistência)"
    elif close >= topo_perna * 0.998 and close >= vwma:
        zona_desc = "ROMPENDO TOPO / RESISTÊNCIA COM FLUXO COMPRADOR"
    elif dist_res_atr <= 0.75:
        zona_desc = "TESTANDO TETO DE RESISTÊNCIA (Evitar compra esticada no topo — aguardar rompimento ou pullback)"
    else:
        zona_desc = "MEIO DE CANAL ENTRE SUPORTE E RESISTÊNCIA (Aguardar pullback em Fibonacci ou rompimento)"

    return {
        "sup_1": round(sup_1, casas),
        "sup_2": round(sup_2, casas),
        "res_1": round(res_1, casas),
        "res_2": round(res_2, casas),
        "zona_desc": zona_desc,
        "toques_sup": toques_sup,
        "toques_res": toques_res,
        "fib_382": round(f_382, casas),
        "fib_500": round(f_500, casas),
        "fib_618": round(f_618, casas),
        "fib_ext_1618": round(f_ext_1618, casas),
        "fib_topo": round(topo_perna, casas),
        "fib_fundo": round(fundo_perna, casas),
        "perna_dir": perna_dir,
    }


def classificar_tipo_setup(snap: SnapshotIndicadores, direcao: str) -> Tuple[str, float]:
    preco_pullback = round(snap.fib_618 if snap.fib_618 > 0 else snap.ema_9, snap.casas_decimais)
    if snap.atr <= 0 or snap.preco_atual <= 0:
        return "INDEFINIDO", preco_pullback

    dist_ema9_atr = abs(snap.preco_atual - snap.ema_9) / snap.atr
    spread_emas_pct = abs(snap.ema_9 - snap.ema_21) / snap.preco_atual

    if spread_emas_pct < 0.0010 or (0 < snap.adx < 18.0):
        return "CONSOLIDAÇÃO LATERAL (AGUARDAR ROMPIMENTO)", preco_pullback

    if direcao == "COMPRA":
        if snap.preco_atual >= snap.ema_9 > snap.ema_21 and dist_ema9_atr <= 0.95 and 48.0 <= snap.rsi <= 65.0:
            return "PULLBACK TÉCNICO NA EMA 9 / FIBONACCI (PONTO IDEAL)", round(snap.ema_9, snap.casas_decimais)
        if dist_ema9_atr > 1.75 or snap.rsi > 70.0:
            return f"PREÇO ESTICADO (AGUARDAR RECUO ATÉ {_fmt_preco(snap.ema_9, snap.moeda, snap.casas_decimais)})", round(snap.ema_9, snap.casas_decimais)
        return "TENDÊNCIA DE ALTA & FLUXO COMPRADOR", preco_pullback

    if direcao == "VENDA":
        if snap.preco_atual <= snap.ema_9 < snap.ema_21 and dist_ema9_atr <= 0.95 and 35.0 <= snap.rsi <= 52.0:
            return "PULLBACK VENDEDOR NA EMA 9 / FIBONACCI (PONTO DE SHORT)", round(snap.ema_9, snap.casas_decimais)
        if dist_ema9_atr > 1.75 or snap.rsi < 30.0:
            return f"SOBREVENDA ESTICADA (AGUARDAR REPIQUE ATÉ {_fmt_preco(snap.ema_9, snap.moeda, snap.casas_decimais)})", round(snap.ema_9, snap.casas_decimais)
        return "TENDÊNCIA DE BAIXA & FLUXO VENDEDOR", preco_pullback

    return "TRANSIÇÃO DE TENDÊNCIA", preco_pullback


def _construir_snapshot_de_velas_reais(
    ativo: AtivoMonitorado,
    intervalo_str: str,
    velas: List[Tuple[float, float, float, float, float, float]],
    fonte_velas: str,
    ind_tv: Optional[Dict[str, Any]] = None,
    rec_tv: str = "NEUTRAL",
) -> Optional[SnapshotIndicadores]:
    """Constrói o Snapshot 100% ancorado nas velas reais que serão desenhadas no gráfico PNG,
    garantindo que cotações, médias, RSI, Fibonacci e Suporte/Resistência batam 100% entre texto e imagem.
    """
    if len(velas) < 15:
        return None

    if ind_tv:
        tv_c = _num(ind_tv.get("close"))
        ult_ts, ult_o, ult_h, ult_l, ult_c, ult_v = velas[-1]
        if tv_c > 0 and abs(tv_c - ult_c) / max(ult_c, 1e-9) <= 0.025:
            velas[-1] = (
                ult_ts,
                ult_o,
                max(ult_h, tv_c),
                min(ult_l, tv_c),
                tv_c,
                max(ult_v, _num(ind_tv.get("volume"), ult_v)),
            )

    opens = [v[1] for v in velas]
    highs = [v[2] for v in velas]
    lows = [v[3] for v in velas]
    closes = [v[4] for v in velas]
    volumes = [v[5] for v in velas]

    close = closes[-1]
    open_p = opens[-1]
    high = highs[-1]
    low = lows[-1]
    prev_close = closes[-2] if len(closes) >= 2 else open_p
    change_pct = ((close - prev_close) / max(prev_close, 1e-9)) * 100.0

    casas = _casas_decimais_dinamicas(close, ativo.casas_decimais)

    ema9_s = _calc_ema_serie(closes, 9)
    ema21_s = _calc_ema_serie(closes, 21)
    ema_9 = ema9_s[-1]
    ema_21 = ema21_s[-1]
    sma_50 = sum(closes[-min(50, len(closes)) :]) / float(min(50, len(closes)))
    if len(closes) >= 200:
        sma_200 = sum(closes[-200:]) / 200.0
    elif ind_tv and _num(ind_tv.get("SMA200")) > 0:
        sma_200 = _num(ind_tv.get("SMA200"))
    else:
        sma_200 = sum(closes) / float(len(closes))

    janela_vw = min(20, len(closes))
    soma_vol_vw = sum(volumes[-janela_vw:])
    if soma_vol_vw > 0:
        vwma = sum(closes[-janela_vw + i] * volumes[-janela_vw + i] for i in range(janela_vw)) / soma_vol_vw
    else:
        vwma = ema_21

    rsi_s = _calc_rsi_wilder_serie(closes, 14)
    rsi = round(rsi_s[-1], 2)
    atr_raw = _calc_atr_wilder(highs, lows, closes, 14)
    adx, di_plus, di_minus = _calc_adx_wilder(highs, lows, closes, 14)

    ema12 = _calc_ema_serie(closes, 12)
    ema26 = _calc_ema_serie(closes, 26)
    macd_serie = [a - b for a, b in zip(ema12, ema26)]
    macd_sig_serie = _calc_ema_serie(macd_serie, 9)
    macd_line = macd_serie[-1]
    macd_signal = macd_sig_serie[-1]
    macd_hist = macd_line - macd_signal

    j_bb = closes[-min(20, len(closes)) :]
    media_bb = sum(j_bb) / float(len(j_bb))
    desvio_bb = math.sqrt(sum((x - media_bb) ** 2 for x in j_bb) / float(max(len(j_bb), 1)))
    bb_up = media_bb + 2.0 * desvio_bb
    bb_low = max(0.0, media_bb - 2.0 * desvio_bb)

    est = _calcular_estrutura_velas_reais(velas, close, atr_raw, vwma, casas)
    sup_1 = est["sup_1"]
    sup_2 = est["sup_2"]
    res_1 = est["res_1"]
    res_2 = est["res_2"]

    eh_vies_alta = close >= ema_21
    if eh_vies_alta:
        risco_est = max(close - (sup_1 - 0.35 * atr_raw), atr_raw * 0.9, 1e-9)
        retorno_est = max(res_1 - close, atr_raw * 0.5)
    else:
        risco_est = max((res_1 + 0.35 * atr_raw) - close, atr_raw * 0.9, 1e-9)
        retorno_est = max(close - sup_1, atr_raw * 0.5)
    payoff_sr = round(retorno_est / risco_est, 2)

    pa_ult = analisar_candle_price_action(velas[-1], velas[-2] if len(velas) >= 2 else None)
    padrao_vela = pa_ult.padrao_candle.upper()

    tf_sup, tf_inf = obter_pares_mtf(intervalo_str)
    volume_atual = volumes[-1] if volumes[-1] > 0 else (_num(ind_tv.get("volume")) if ind_tv else 1000.0)

    return SnapshotIndicadores(
        simbolo=ativo.simbolo,
        exchange=ativo.exchange,
        screener=ativo.screener,
        intervalo=intervalo_str,
        moeda=ativo.moeda,
        casas_decimais=casas,
        preco_atual=round(close, casas),
        abertura=round(open_p, casas),
        maxima=round(high, casas),
        minima=round(low, casas),
        ema_9=round(ema_9, casas),
        ema_21=round(ema_21, casas),
        sma_200=round(sma_200, casas),
        rsi=rsi,
        macd_line=macd_line,
        macd_signal=macd_signal,
        macd_hist=macd_hist,
        volume=volume_atual,
        atr=atr_raw,
        adx=adx,
        recomendacao_tv=rec_tv,
        direcao_preliminar="NEUTRO",
        vwma=round(vwma, casas),
        di_plus=di_plus,
        di_minus=di_minus,
        bb_upper=round(bb_up, casas),
        bb_lower=round(bb_low, casas),
        pivot_p=round((high + low + close) / 3.0, casas),
        pivot_r1=res_1,
        pivot_s1=sup_1,
        pivot_r2=res_2,
        pivot_s2=sup_2,
        sma_50=round(sma_50, casas),
        suporte_consolidado_1=sup_1,
        suporte_consolidado_2=sup_2,
        resistencia_consolidada_1=res_1,
        resistencia_consolidada_2=res_2,
        zona_sr_descricao=est["zona_desc"],
        toques_suporte=est["toques_sup"],
        toques_resistencia=est["toques_res"],
        padrao_vela_gatilho=padrao_vela,
        payoff_sr_real=payoff_sr,
        fib_382=est["fib_382"],
        fib_500=est["fib_500"],
        fib_618=est["fib_618"],
        fib_ext_1618=est["fib_ext_1618"],
        fib_topo=est["fib_topo"],
        fib_fundo=est["fib_fundo"],
        perna_fib_direcao=est["perna_dir"],
        variacao_pct=round(change_pct, 2),
        tf_superior=tf_sup,
        tf_inferior=tf_inf,
        preco_pullback_ideal=est["fib_618"] if est["fib_618"] > 0 else round(ema_9, casas),
        fonte_velas_reais=fonte_velas,
        velas_reais=list(velas[-260:]),
    )


def _calcular_mapa_sr_consolidado_tv_fallback(
    close: float,
    atr: float,
    low: float,
    high: float,
    ema_9: float,
    ema_21: float,
    sma_50: float,
    sma_200: float,
    vwma: float,
    bb_low: float,
    bb_up: float,
    casas: int,
) -> Tuple[float, float, float, float, str]:
    """Usado apenas se nenhuma fonte de velas históricas estiver acessível (ex.: ambiente offline de teste)."""
    atr_safe = max(atr, close * 0.01, 1e-9)
    cands_sup = sorted(
        [p for p in (ema_21, sma_50, bb_low, sma_200, low) if 0 < p <= close - 0.25 * atr_safe],
        reverse=True,
    )
    sup_1 = cands_sup[0] if cands_sup else (close - 1.5 * atr_safe)
    sup_2 = sup_1 - 1.5 * atr_safe

    cands_res = sorted([p for p in (bb_up, sma_50, sma_200, high) if p >= close + 0.40 * atr_safe])
    res_1 = cands_res[0] if cands_res else (close + 2.0 * atr_safe)
    res_2 = res_1 + 1.5 * atr_safe

    dist_sup_atr = (close - sup_1) / atr_safe
    if dist_sup_atr <= 1.15 and close >= sup_1:
        zona_desc = "APOIADO EM SUPORTE CONSOLIDADO"
    elif (res_1 - close) / atr_safe <= 0.75:
        zona_desc = "TESTANDO TETO DE RESISTÊNCIA"
    else:
        zona_desc = "MEIO DE CANAL ENTRE SUPORTE E RESISTÊNCIA"

    return round(sup_1, casas), round(sup_2, casas), round(res_1, casas), round(res_2, casas), zona_desc


def _construir_snapshot_de_indicadores(
    ativo: AtivoMonitorado,
    intervalo_str: str,
    ind: Dict[str, Any],
    rec_tv: str = "NEUTRAL",
) -> Optional[SnapshotIndicadores]:
    velas_reais, fonte_v = obter_velas_reais_mercado(ativo, intervalo_str, qtd=260)
    if len(velas_reais) >= 15:
        return _construir_snapshot_de_velas_reais(ativo, intervalo_str, velas_reais, fonte_v, ind_tv=ind, rec_tv=rec_tv)

    close = _num(ind.get("close"))
    if close <= 0:
        return None

    high = _num(ind.get("high"), close)
    low = _num(ind.get("low"), close)
    open_p = _num(ind.get("open"), close)
    change_pct = _num(ind.get("change"), ((close - open_p) / open_p * 100.0) if open_p > 0 else 0.0)

    ema_9 = _num(ind.get("EMA9"), _num(ind.get("EMA10"), close))
    ema_21 = _num(ind.get("EMA21"), _num(ind.get("EMA20"), close))
    sma_50 = _num(ind.get("SMA50"), ema_21)
    sma_200 = _num(ind.get("SMA200"), _num(ind.get("EMA200"), close))
    vwma = _num(ind.get("VWMA"), ema_21)
    rsi = _num(ind.get("RSI"), 50.0)
    macd_line = _num(ind.get("MACD.macd"))
    macd_signal = _num(ind.get("MACD.signal"))
    macd_hist = macd_line - macd_signal
    volume = _num(ind.get("volume"))
    adx = _num(ind.get("ADX"), 20.0)
    di_plus = _num(ind.get("ADX+DI"), 22.0 if close >= ema_21 else 18.0)
    di_minus = _num(ind.get("ADX-DI"), 18.0 if close >= ema_21 else 22.0)
    bb_up = _num(ind.get("BB.upper"))
    bb_low = _num(ind.get("BB.lower"))
    atr_raw = _num(ind.get("ATR")) or max(abs(high - low), close * 0.01)

    casas = _casas_decimais_dinamicas(close, ativo.casas_decimais)
    tf_sup, tf_inf = obter_pares_mtf(intervalo_str)
    sup_1, sup_2, res_1, res_2, zona_sr = _calcular_mapa_sr_consolidado_tv_fallback(
        close, atr_raw, low, high, ema_9, ema_21, sma_50, sma_200, vwma, bb_low, bb_up, casas
    )
    amp_fib = max(res_1 - sup_1, atr_raw * 2.0)
    f_382 = round(res_1 - 0.382 * amp_fib, casas)
    f_500 = round(res_1 - 0.500 * amp_fib, casas)
    f_618 = round(res_1 - 0.618 * amp_fib, casas)
    f_ext_1618 = round(res_1 + 0.618 * amp_fib, casas)
    payoff_sr = round(max(res_1 - close, 0.0) / max(close - (sup_1 - 0.4 * atr_raw), atr_raw * 0.8, 1e-9), 2)

    return SnapshotIndicadores(
        simbolo=ativo.simbolo,
        exchange=ativo.exchange,
        screener=ativo.screener,
        intervalo=intervalo_str,
        moeda=ativo.moeda,
        casas_decimais=casas,
        preco_atual=close,
        abertura=open_p,
        maxima=high,
        minima=low,
        ema_9=ema_9,
        ema_21=ema_21,
        sma_200=sma_200,
        rsi=rsi,
        macd_line=macd_line,
        macd_signal=macd_signal,
        macd_hist=macd_hist,
        volume=volume,
        atr=atr_raw,
        adx=adx,
        recomendacao_tv=rec_tv,
        direcao_preliminar="NEUTRO",
        vwma=vwma,
        di_plus=di_plus,
        di_minus=di_minus,
        bb_upper=bb_up,
        bb_lower=bb_low,
        pivot_p=_num(ind.get("Pivot.M.Classic.Middle"), close),
        pivot_r1=_num(ind.get("Pivot.M.Classic.R1"), res_1),
        pivot_s1=_num(ind.get("Pivot.M.Classic.S1"), sup_1),
        pivot_r2=res_2,
        pivot_s2=sup_2,
        sma_50=sma_50,
        suporte_consolidado_1=sup_1,
        suporte_consolidado_2=sup_2,
        resistencia_consolidada_1=res_1,
        resistencia_consolidada_2=res_2,
        zona_sr_descricao=zona_sr,
        padrao_vela_gatilho="NEGOCIAÇÃO NORMAL",
        payoff_sr_real=payoff_sr,
        fib_382=f_382,
        fib_500=f_500,
        fib_618=f_618,
        fib_ext_1618=f_ext_1618,
        fib_topo=res_1,
        fib_fundo=sup_1,
        perna_fib_direcao="ALTA" if close >= ema_21 else "BAIXA",
        variacao_pct=change_pct,
        tf_superior=tf_sup,
        tf_inferior=tf_inf,
        preco_pullback_ideal=f_618,
        fonte_velas_reais="",
        velas_reais=[],
    )


def pre_carregar_lote_tradingview(ativos: Tuple[AtivoMonitorado, ...], intervalo_str: str) -> int:
    global _ULTIMA_REQ_TV_TS
    if not hasattr(requests, "post"):
        return 0

    sufixo = MAPA_SUFIXO_BATCH_TV.get(intervalo_str, "|15")
    colunas_req = [f"{col}{sufixo}" for col in COLUNAS_BATCH_TV]
    por_screener: Dict[str, Dict[str, AtivoMonitorado]] = {}
    agora_mono = time.monotonic()

    for a in ativos:
        chave_cache = f"{a.exchange}:{a.simbolo}:{intervalo_str}"
        if chave_cache in _CACHE_SNAPSHOT_CICLO and (agora_mono - _CACHE_SNAPSHOT_CICLO[chave_cache][0]) <= _CACHE_TTL_SEGUNDOS:
            continue
        por_screener.setdefault(a.screener.lower(), {})[f"{a.exchange.upper()}:{a.simbolo.upper()}"] = a

    carregados = 0
    for screener, mapa_tickers in por_screener.items():
        if not mapa_tickers:
            continue
        espera = 0.35 - (time.monotonic() - _ULTIMA_REQ_TV_TS)
        if espera > 0:
            time.sleep(espera)

        url = f"https://scanner.tradingview.com/{screener}/scan"
        payload = {
            "symbols": {"tickers": list(mapa_tickers.keys()), "query": {"types": []}},
            "columns": colunas_req,
        }
        try:
            _ULTIMA_REQ_TV_TS = time.monotonic()
            resp = _http_post(url, json=payload, headers=_HEADERS_NAVEGADOR, timeout=10)
            if resp.status_code != 200:
                continue
            linhas = (resp.json() or {}).get("data") or []
            ts_agora = time.monotonic()
            for item in linhas:
                if not isinstance(item, dict):
                    continue
                ticker_full = str(item.get("s") or "").upper()
                valores = item.get("d") or []
                ativo_obj = mapa_tickers.get(ticker_full)
                if not ativo_obj or len(valores) != len(COLUNAS_BATCH_TV):
                    continue
                ind_dict = dict(zip(COLUNAS_BATCH_TV, valores))
                rec_val = _num(ind_dict.get("Recommend.All"), 0.0)
                rec_str = (
                    "STRONG_BUY"
                    if rec_val >= 0.5
                    else ("BUY" if rec_val >= 0.1 else ("STRONG_SELL" if rec_val <= -0.5 else ("SELL" if rec_val <= -0.1 else "NEUTRAL")))
                )
                snap = _construir_snapshot_de_indicadores(ativo_obj, intervalo_str, ind_dict, rec_str)
                if snap:
                    _CACHE_SNAPSHOT_CICLO[f"{ativo_obj.exchange}:{ativo_obj.simbolo}:{intervalo_str}"] = (ts_agora, snap)
                    carregados += 1
        except Exception:
            continue
    return carregados


def _extrair_snapshot_base(ativo: AtivoMonitorado, intervalo_str: str) -> Optional[SnapshotIndicadores]:
    global _ULTIMA_REQ_TV_TS
    chave_cache = f"{ativo.exchange}:{ativo.simbolo}:{intervalo_str}"
    agora_mono = time.monotonic()
    if chave_cache in _CACHE_SNAPSHOT_CICLO:
        ts_salvo, snap_salvo = _CACHE_SNAPSHOT_CICLO[chave_cache]
        if (agora_mono - ts_salvo) <= _CACHE_TTL_SEGUNDOS and snap_salvo is not None:
            return replace(snap_salvo, velas_reais=list(snap_salvo.velas_reais))

    velas_reais, fonte_v = obter_velas_reais_mercado(ativo, intervalo_str, qtd=260)
    ind_tv: Optional[Dict[str, Any]] = None
    rec_tv = "NEUTRAL"

    if TA_Handler is not None:
        tv_interval = MAPA_INTERVALOS_TV.get(intervalo_str, "1d")
        espera = 0.25 - (time.monotonic() - _ULTIMA_REQ_TV_TS)
        if espera > 0 and not velas_reais:
            time.sleep(espera)
        try:
            _ULTIMA_REQ_TV_TS = time.monotonic()
            handler = TA_Handler(
                symbol=ativo.simbolo,
                screener=ativo.screener,
                exchange=ativo.exchange,
                interval=tv_interval,
                timeout=8,
            )
            try:
                handler.add_indicators(["EMA9", "EMA21", "ATR"])
            except Exception:
                pass
            analise = handler.get_analysis()
            if analise and getattr(analise, "indicators", None):
                ind_tv = analise.indicators
                summary = getattr(analise, "summary", {}) or {}
                rec_tv = str(summary.get("RECOMMENDATION") or "NEUTRAL").upper()
        except Exception as exc:
            if not velas_reais:
                logger.warning("Aviso TradingView %s:%s (%s)", ativo.exchange, ativo.simbolo, str(exc)[:100])

    if len(velas_reais) >= 15:
        snap = _construir_snapshot_de_velas_reais(ativo, intervalo_str, velas_reais, fonte_v, ind_tv=ind_tv, rec_tv=rec_tv)
        if snap:
            _CACHE_SNAPSHOT_CICLO[chave_cache] = (time.monotonic(), replace(snap, velas_reais=list(snap.velas_reais)))
            return snap

    if ind_tv:
        snap = _construir_snapshot_de_indicadores(ativo, intervalo_str, ind_tv, rec_tv)
        if snap:
            _CACHE_SNAPSHOT_CICLO[chave_cache] = (time.monotonic(), replace(snap, velas_reais=list(snap.velas_reais)))
            return snap

    return None


def _classificar_tendencia_macro(snap_macro: Optional[SnapshotIndicadores]) -> str:
    if not snap_macro:
        return "NEUTRA"
    alta = snap_macro.preco_atual >= snap_macro.ema_21 and snap_macro.macd_line >= snap_macro.macd_signal
    baixa = snap_macro.preco_atual <= snap_macro.ema_21 and snap_macro.macd_line <= snap_macro.macd_signal
    if alta and snap_macro.rsi >= 48.0:
        return "ALTA"
    if baixa and snap_macro.rsi <= 52.0:
        return "BAIXA"
    return "LATERAL"


def _classificar_gatilho_curto(snap_curto: Optional[SnapshotIndicadores]) -> str:
    if not snap_curto:
        return "FAVORAVEL"
    if snap_curto.rsi > 78.0:
        return "EXAUSTAO_ALTA"
    if snap_curto.rsi < 22.0:
        return "EXAUSTAO_BAIXA"
    if snap_curto.preco_atual < snap_curto.ema_21 and snap_curto.macd_hist < 0 and snap_curto.rsi < 43.0:
        return "CONTRA_COMPRA"
    if snap_curto.preco_atual > snap_curto.ema_21 and snap_curto.macd_hist > 0 and snap_curto.rsi > 57.0:
        return "CONTRA_VENDA"
    return "FAVORAVEL"


def _avaliar_ativo_lider(ativo: AtivoMonitorado, intervalo_str: str) -> Tuple[str, str, float]:
    if ativo.screener == "brazil":
        if ativo.simbolo in (ATIVO_LIDER_B3.simbolo, "IBOV"):
            return ativo.simbolo, "PROPRIO", 0.0
        snap_lider = _extrair_snapshot_base(ATIVO_LIDER_B3, intervalo_str)
        nome_lider = "BOVA11"
    elif ativo.screener == "crypto":
        if ativo.simbolo == ATIVO_LIDER_CRIPTO.simbolo:
            return "BTCUSDT", "PROPRIO", 0.0
        snap_lider = _extrair_snapshot_base(ATIVO_LIDER_CRIPTO, intervalo_str)
        nome_lider = "BTCUSDT"
    else:
        return ativo.simbolo, "PROPRIO", 0.0

    if not snap_lider:
        return nome_lider, "NEUTRO", 0.0

    var_lider = snap_lider.variacao_pct
    if (
        snap_lider.preco_atual > snap_lider.ema_21
        and snap_lider.ema_9 >= snap_lider.ema_21
        and snap_lider.macd_line > snap_lider.macd_signal
        and snap_lider.rsi >= 54.0
    ):
        return nome_lider, "ALTA_FORTE", var_lider
    if (
        snap_lider.preco_atual < snap_lider.ema_21
        and snap_lider.ema_9 <= snap_lider.ema_21
        and snap_lider.macd_line < snap_lider.macd_signal
        and snap_lider.rsi <= 46.0
    ):
        return nome_lider, "BAIXA_FORTE", var_lider
    return nome_lider, "NEUTRO", var_lider


def calcular_score_quant_local(snap: SnapshotIndicadores, direcao_alvo: str = "NEUTRO") -> int:
    dir_eval = direcao_alvo if direcao_alvo in ("COMPRA", "VENDA") else (
        "COMPRA" if snap.preco_atual >= snap.ema_21 else "VENDA"
    )
    pontos = 0
    risco_r = max(snap.atr * ATR_MULTIPLIER, snap.preco_atual * 0.0025, 1e-9)

    if dir_eval == "COMPRA":
        if snap.preco_atual > snap.ema_9 > snap.ema_21:
            pontos += 15
        if snap.preco_atual > snap.sma_200:
            pontos += 10
        if snap.vwma <= 0 or snap.preco_atual >= snap.vwma:
            pontos += 15
        if snap.di_plus >= snap.di_minus:
            pontos += 8
        if snap.adx >= 23.0:
            pontos += 7
        elif snap.adx >= 18.0:
            pontos += 4
        if snap.macd_line > snap.macd_signal:
            pontos += 8
        if 50.0 <= snap.rsi <= 68.0:
            pontos += 7
        elif 46.0 <= snap.rsi <= 72.0:
            pontos += 3
        if snap.tendencia_mtf_superior in ("ALTA", "NEUTRA"):
            pontos += 10 if snap.tendencia_mtf_superior == "ALTA" else 6
        if snap.confirmacao_mtf_inferior not in ("EXAUSTAO_ALTA", "CONTRA_COMPRA"):
            pontos += 5
        if snap.vies_ativo_lider != "BAIXA_FORTE":
            pontos += 8
        if snap.resistencia_consolidada_1 <= snap.preco_atual or (snap.resistencia_consolidada_1 - snap.preco_atual) >= (0.60 * risco_r):
            pontos += 7
    else:
        if snap.preco_atual < snap.ema_9 < snap.ema_21:
            pontos += 15
        if snap.preco_atual < snap.sma_200:
            pontos += 10
        if snap.vwma <= 0 or snap.preco_atual <= snap.vwma:
            pontos += 15
        if snap.di_minus >= snap.di_plus:
            pontos += 8
        if snap.adx >= 23.0:
            pontos += 7
        elif snap.adx >= 18.0:
            pontos += 4
        if snap.macd_line < snap.macd_signal:
            pontos += 8
        if 32.0 <= snap.rsi <= 50.0:
            pontos += 7
        elif 28.0 <= snap.rsi <= 53.0:
            pontos += 3
        if snap.tendencia_mtf_superior in ("BAIXA", "NEUTRA"):
            pontos += 10 if snap.tendencia_mtf_superior == "BAIXA" else 6
        if snap.confirmacao_mtf_inferior not in ("EXAUSTAO_BAIXA", "CONTRA_VENDA"):
            pontos += 5
        if snap.vies_ativo_lider != "ALTA_FORTE":
            pontos += 8
        if snap.suporte_consolidado_1 <= 0 or snap.suporte_consolidado_1 >= snap.preco_atual or (snap.preco_atual - snap.suporte_consolidado_1) >= (0.60 * risco_r):
            pontos += 7

    return max(0, min(100, pontos))


def executar_ia_xgboost_grafico(
    snap: SnapshotIndicadores,
    direcao_alvo: str = "NEUTRO",
) -> Tuple[float, str, str]:
    """Executa inferência real via `xgboost.Booster` (.ubj) + Platt OOS + TreeSHAP em velas fechadas."""
    dir_eval = (
        direcao_alvo
        if direcao_alvo in ("COMPRA", "VENDA")
        else ("COMPRA" if snap.preco_atual >= snap.ema_21 else "VENDA")
    )
    pred: PredicaoXGBoostReal = prever_probabilidade_xgboost(
        velas=snap.velas_reais,
        intervalo=snap.intervalo,
        screener=snap.screener,
        simbolo=snap.simbolo,
        direcao=dir_eval,
    )
    snap.xgb_disponivel = pred.disponivel
    return pred.prob_alta_pct, pred.sinal_label, pred.fator_chave_shap


def extrair_dados_tradingview(
    ativo: AtivoMonitorado,
    intervalo_str: str = TIMEFRAME_PADRAO,
    enriquecer_mtf: bool = True,
) -> Optional[SnapshotIndicadores]:
    snap = _extrair_snapshot_base(ativo, intervalo_str)
    if not snap:
        return None

    if enriquecer_mtf:
        tf_sup, tf_inf = obter_pares_mtf(intervalo_str)
        snap.tf_superior = tf_sup
        snap.tf_inferior = tf_inf

        snap_sup = _extrair_snapshot_base(ativo, tf_sup) if tf_sup != intervalo_str else snap
        snap.tendencia_mtf_superior = _classificar_tendencia_macro(snap_sup)

        snap_inf = _extrair_snapshot_base(ativo, tf_inf) if tf_inf != intervalo_str else snap
        snap.confirmacao_mtf_inferior = _classificar_gatilho_curto(snap_inf)

        nome_lider, vies_lider, var_lider = _avaliar_ativo_lider(ativo, intervalo_str)
        snap.ativo_lider = nome_lider
        snap.vies_ativo_lider = vies_lider
        snap.alpha_vs_lider_pct = round(snap.variacao_pct - var_lider, 2) if vies_lider != "PROPRIO" else 0.0

    dir_estimada = "COMPRA" if snap.preco_atual >= snap.ema_21 else "VENDA"
    snap.score_quant_local = calcular_score_quant_local(snap, dir_estimada)
    snap.tipo_setup, snap.preco_pullback_ideal = classificar_tipo_setup(snap, dir_estimada)
    snap.prob_alta_xgboost, snap.sinal_xgboost, snap.fator_chave_xgboost = executar_ia_xgboost_grafico(
        snap, direcao_alvo=dir_estimada
    )
    return snap


def pre_filtrar_confluencia_quant(snap: SnapshotIndicadores) -> Tuple[bool, str]:
    if snap.volume <= 0 and snap.screener not in ("forex", "cfd") and snap.simbolo != "IBOV":
        return False, "Sem volume negociado no período."
    if snap.atr <= 0 or snap.preco_atual <= 0:
        return False, "ATR ou preço inválido."

    spread_emas_pct = abs(snap.ema_9 - snap.ema_21) / snap.preco_atual
    if spread_emas_pct < 0.0010:
        return False, f"Consolidação lateral: EMA9 e EMA21 coladas ({spread_emas_pct * 100:.2f}%)."

    if 0 < snap.adx < 18.0:
        return False, f"Mercado lateral sem força direcional (ADX {snap.adx:.1f} < 18)."

    dist_ema9_atr = abs(snap.preco_atual - snap.ema_9) / snap.atr
    if dist_ema9_atr > 2.2:
        return False, f"Preço esticado ({dist_ema9_atr:.1f}x ATR da EMA9 — aguardar pullback)."

    mult_atr = ATR_MULTIPLIER_SWING if snap.intervalo in ("4h", "1d", "1w") else ATR_MULTIPLIER
    risco_r = max(snap.atr * mult_atr, snap.preco_atual * 0.0025)

    tendencia_alta = snap.preco_atual > snap.ema_9 and snap.ema_9 > snap.ema_21 and snap.preco_atual > snap.sma_200
    momentum_alta = snap.macd_line > snap.macd_signal and 50.0 <= snap.rsi <= 71.0

    tendencia_baixa = snap.preco_atual < snap.ema_9 and snap.ema_9 < snap.ema_21 and snap.preco_atual < snap.sma_200
    momentum_baixa = snap.macd_line < snap.macd_signal and 29.0 <= snap.rsi <= 50.0

    if tendencia_alta and momentum_alta:
        if snap.vwma > 0 and snap.preco_atual < snap.vwma:
            return False, "Preço abaixo da VWMA institucional."
        if snap.di_plus < snap.di_minus:
            return False, "Sem dominância compradora (DI+ < DI-)."
        if snap.bb_upper > 0 and snap.preco_atual > (snap.bb_upper * 1.003) and snap.rsi > 68.0:
            return False, "Exaustão de topo na Banda Superior de Bollinger."
        if snap.pivot_r1 > snap.preco_atual and (snap.pivot_r1 - snap.preco_atual) < (0.50 * risco_r):
            return False, f"Resistência imediata em {_fmt_preco(snap.pivot_r1, snap.moeda, snap.casas_decimais)} comprimindo o risco/retorno."
        if snap.tendencia_mtf_superior == "BAIXA":
            return False, f"Conflito MTF: gráfico {snap.tf_superior.upper()} em tendência de baixa."
        if snap.confirmacao_mtf_inferior in ("EXAUSTAO_ALTA", "CONTRA_COMPRA"):
            return False, f"Gatilho {snap.tf_inferior.upper()} em exaustão."
        if snap.vies_ativo_lider == "BAIXA_FORTE":
            return False, f"Ativo líder ({snap.ativo_lider}) em queda forte."

        snap.direcao_preliminar = "COMPRA"
        snap.score_quant_local = calcular_score_quant_local(snap, "COMPRA")
        snap.tipo_setup, snap.preco_pullback_ideal = classificar_tipo_setup(snap, "COMPRA")
        return True, f"Confluência de COMPRA confirmada ({snap.score_quant_local}/100)."

    if tendencia_baixa and momentum_baixa:
        if snap.vwma > 0 and snap.preco_atual > snap.vwma:
            return False, "Preço acima da VWMA compradora."
        if snap.di_minus < snap.di_plus:
            return False, "Sem dominância vendedora (DI- < DI+)."
        if snap.bb_lower > 0 and snap.preco_atual < (snap.bb_lower * 0.997) and snap.rsi < 32.0:
            return False, "Exaustão de fundo na Banda Inferior de Bollinger."
        if 0 < snap.pivot_s1 < snap.preco_atual and (snap.preco_atual - snap.pivot_s1) < (0.50 * risco_r):
            return False, f"Suporte imediato em {_fmt_preco(snap.pivot_s1, snap.moeda, snap.casas_decimais)} comprimindo o alvo."
        if snap.tendencia_mtf_superior == "ALTA":
            return False, f"Conflito MTF: gráfico {snap.tf_superior.upper()} em tendência de alta."
        if snap.confirmacao_mtf_inferior in ("EXAUSTAO_BAIXA", "CONTRA_VENDA"):
            return False, f"Gatilho {snap.tf_inferior.upper()} em exaustão vendedora."
        if snap.vies_ativo_lider == "ALTA_FORTE":
            return False, f"Ativo líder ({snap.ativo_lider}) em alta forte."

        snap.direcao_preliminar = "VENDA"
        snap.score_quant_local = calcular_score_quant_local(snap, "VENDA")
        snap.tipo_setup, snap.preco_pullback_ideal = classificar_tipo_setup(snap, "VENDA")
        return True, f"Confluência de VENDA confirmada ({snap.score_quant_local}/100)."

    return False, "Sem alinhamento simultâneo de médias (EMA9/21/SMA200) e momentum (MACD/RSI)."


def diagnosticar_direcao_sob_demanda(snap: SnapshotIndicadores) -> Tuple[str, str]:
    ok_confluencia, _ = pre_filtrar_confluencia_quant(snap)
    if ok_confluencia and snap.direcao_preliminar in ("COMPRA", "VENDA"):
        return snap.direcao_preliminar, "GATILHO CONFIRMADO"

    pontos_alta = 0
    pontos_baixa = 0
    for cond in (
        snap.preco_atual > snap.ema_9,
        snap.ema_9 > snap.ema_21,
        snap.preco_atual > snap.sma_200,
        snap.vwma <= 0 or snap.preco_atual >= snap.vwma,
        snap.macd_line > snap.macd_signal,
        snap.di_plus >= snap.di_minus,
    ):
        if cond:
            pontos_alta += 1
        else:
            pontos_baixa += 1
    if snap.rsi >= 53.0:
        pontos_alta += 1
    elif snap.rsi <= 47.0:
        pontos_baixa += 1

    vies = "COMPRA" if pontos_alta >= pontos_baixa else "VENDA"
    snap.score_quant_local = calcular_score_quant_local(snap, vies)
    snap.tipo_setup, snap.preco_pullback_ideal = classificar_tipo_setup(snap, vies)
    snap.prob_alta_xgboost, snap.sinal_xgboost, snap.fator_chave_xgboost = executar_ia_xgboost_grafico(
        snap, direcao_alvo=vies
    )

    spread_emas_pct = abs(snap.ema_9 - snap.ema_21) / max(snap.preco_atual, 1e-9)
    if spread_emas_pct < 0.0010 or (0 < snap.adx < 18.0):
        return vies, "LATERAL / AGUARDAR ROMPIMENTO"
    if vies == "COMPRA" and ("TESTANDO TETO" in snap.zona_sr_descricao or snap.rsi > 70.0):
        return vies, "ESTICADO NO TOPO / AGUARDAR PULLBACK"
    if vies == "VENDA" and snap.rsi < 30.0:
        return vies, "SOBREVENDA / AGUARDAR REPIQUE"
    if vies == "COMPRA" and snap.tendencia_mtf_superior == "BAIXA":
        return "COMPRA", f"CONTRA TENDÊNCIA MACRO ({snap.tf_superior.upper()} EM BAIXA)"
    if vies == "VENDA" and snap.tendencia_mtf_superior == "ALTA":
        return "VENDA", f"CONTRA TENDÊNCIA MACRO ({snap.tf_superior.upper()} EM ALTA)"
    if vies == "VENDA":
        return "VENDA", "AGUARDAR REPIQUE EM FIBONACCI / RESISTÊNCIA"
    return "COMPRA", "AGUARDAR PULLBACK EM FIBONACCI / SUPORTE"


# ==============================================================================
# 4. GESTÃO MATEMÁTICA DE RISCO + BREAK-EVEN + DIMENSIONAMENTO DE LOTE
# ==============================================================================
def calcular_gestao_risco(
    preco_entrada: float,
    atr: float,
    direcao: str,
    multiplicador_atr: float = ATR_MULTIPLIER,
    casas_decimais: int = 2,
    modalidade: str = "DAY TRADE",
    moeda: str = "R$",
    suporte_ref: float = 0.0,
    resistencia_ref: float = 0.0,
) -> PlanoRisco:
    if preco_entrada <= 0 or atr <= 0:
        raise ValueError("Preço de entrada e ATR devem ser maiores que zero.")

    dir_norm = direcao.strip().upper()
    if dir_norm not in ("COMPRA", "VENDA"):
        raise ValueError(f"Direção inválida para cálculo de risco: {direcao}")

    mod_norm = modalidade.strip().upper()
    eh_position = "POSITION" in mod_norm
    eh_swing = "SWING" in mod_norm or eh_position
    piso_pct = 0.0120 if eh_position else (0.0080 if eh_swing else 0.0025)
    teto_pct = 0.1750 if eh_position else (0.1150 if eh_swing else 0.0380)

    casas_efetivas = _casas_decimais_dinamicas(preco_entrada, casas_decimais)
    piso_preco = max(preco_entrada * 0.005, 10.0 ** (-max(casas_efetivas, 2)))
    risco_atr = min(preco_entrada * teto_pct, max(atr * multiplicador_atr, preco_entrada * piso_pct))

    if dir_norm == "COMPRA":
        if 0 < suporte_ref < preco_entrada and (preco_entrada - suporte_ref) <= (2.2 * atr):
            stop_estrutural = suporte_ref - (0.35 * atr)
            risco_cand = max(preco_entrada - stop_estrutural, preco_entrada * piso_pct)
            risco_r = risco_cand if risco_cand <= (preco_entrada * teto_pct) else risco_atr
        else:
            risco_r = risco_atr
        stop_loss = max(piso_preco, preco_entrada - risco_r)
        risco_r = max(preco_entrada - stop_loss, 10.0 ** (-max(casas_efetivas, 2)))
        alvo_1 = resistencia_ref if (resistencia_ref >= preco_entrada + 1.25 * risco_r) else (preco_entrada + 1.5 * risco_r)
        alvo_2 = max(alvo_1 + 0.8 * risco_r, preco_entrada + 2.2 * risco_r)
        alvo_3 = max(alvo_2 + 1.0 * risco_r, preco_entrada + 3.2 * risco_r)
    else:
        if resistencia_ref > preco_entrada and (resistencia_ref - preco_entrada) <= (2.2 * atr):
            stop_estrutural = resistencia_ref + (0.35 * atr)
            risco_cand = max(stop_estrutural - preco_entrada, preco_entrada * piso_pct)
            risco_r = risco_cand if risco_cand <= (preco_entrada * teto_pct) else risco_atr
        else:
            risco_r = risco_atr
        stop_loss = preco_entrada + risco_r
        alvo_1_cand = suporte_ref if (piso_preco * 4.0 < suporte_ref <= preco_entrada - 1.25 * risco_r) else (preco_entrada - 1.5 * risco_r)
        alvo_1 = max(piso_preco * 3.0, min(preco_entrada - 0.5 * risco_r, alvo_1_cand))
        alvo_2 = max(piso_preco * 2.0, min(alvo_1 - 0.6 * risco_r, preco_entrada - 2.2 * risco_r))
        alvo_3 = max(piso_preco, min(alvo_2 - 0.6 * risco_r, preco_entrada - 3.2 * risco_r))

    risco_pct = (risco_r / preco_entrada) * 100.0
    capital_ref = 1000.0 if moeda == "US$" else 10000.0
    risco_max_1pct = capital_ref * 0.01
    qtd_bruta = risco_max_1pct / max(risco_r, 1e-9)
    if moeda == "R$" and preco_entrada >= 2.0:
        qtd_sugerida = float(max(1, int(round(qtd_bruta))))
    else:
        qtd_sugerida = round(qtd_bruta, 4 if preco_entrada >= 10 else 2)
    exposicao_sugerida = round(qtd_sugerida * preco_entrada, 2)

    if eh_position:
        horizonte = "Semanas a Meses (Position Trade)"
        mod_label = "POSITION TRADE"
    elif eh_swing:
        horizonte = "3 a 15 dias úteis (Swing Trade)"
        mod_label = "SWING TRADE"
    else:
        horizonte = "Intradiário (Day Trade)"
        mod_label = "DAY TRADE"

    ent_round = round(preco_entrada, casas_efetivas)
    stop_round = round(stop_loss, casas_efetivas)
    alvo_1_round = round(alvo_1, casas_efetivas)
    alvo_2_round = round(alvo_2, casas_efetivas)
    alvo_3_round = round(alvo_3, casas_efetivas)
    rr_1 = round(abs(alvo_1_round - ent_round) / max(abs(ent_round - stop_round), risco_r, 1e-9), 2)
    rr_2 = round(abs(alvo_2_round - ent_round) / max(abs(ent_round - stop_round), risco_r, 1e-9), 2)
    return PlanoRisco(
        direcao=dir_norm,
        entrada=ent_round,
        stop_loss=stop_round,
        risco_unitario=round(abs(ent_round - stop_round) or risco_r, casas_efetivas),
        risco_percentual=round(risco_pct, 2),
        alvo_1=alvo_1_round,
        alvo_2=alvo_2_round,
        alvo_3=alvo_3_round,
        rr_alvo_1=max(0.3, rr_1),
        rr_alvo_2=max(0.5, rr_2),
        gatilho_breakeven=alvo_1_round,
        modalidade=mod_label,
        horizonte_estimado=horizonte,
        capital_referencia=capital_ref,
        risco_max_1pct_capital=round(risco_max_1pct, 2),
        quantidade_sugerida_1pct=qtd_sugerida,
        exposicao_total_sugerida=exposicao_sugerida,
    )


def selecionar_preco_pullback_coerente(snap: SnapshotIndicadores, direcao: str) -> float:
    atr_s = max(snap.atr, snap.preco_atual * 0.008, 1e-9)
    casas = _casas_decimais_dinamicas(snap.preco_atual, snap.casas_decimais)
    p_atual = snap.preco_atual

    if direcao.strip().upper() == "COMPRA":
        candidatos = [
            p
            for p in (snap.fib_500, snap.fib_618, snap.ema_21, snap.suporte_consolidado_1, snap.ema_9)
            if (p_atual - 3.0 * atr_s) <= p <= (p_atual - 0.15 * atr_s) and p > 0
        ]
        escolhido = candidatos[0] if candidatos else max(p_atual * 0.5, p_atual - 0.55 * atr_s)
        return round(min(escolhido, p_atual), casas)

    candidatos_venda = [
        p
        for p in (snap.fib_500, snap.fib_618, snap.ema_21, snap.resistencia_consolidada_1, snap.ema_9)
        if (p_atual + 0.15 * atr_s) <= p <= (p_atual + 3.0 * atr_s)
    ]
    escolhido_v = candidatos_venda[0] if candidatos_venda else (p_atual + 0.55 * atr_s)
    return round(max(escolhido_v, p_atual), casas)


def resolver_plano_operacional_coerente(
    snap: SnapshotIndicadores,
    plano_base: PlanoRisco,
    estrategia_gt: str,
    multiplicador_atr: float,
    modalidade: str,
) -> PlanoRisco:
    if "PULLBACK" not in (estrategia_gt or "").upper():
        return plano_base

    dir_norm = plano_base.direcao
    entrada_pb = selecionar_preco_pullback_coerente(snap, dir_norm)
    snap.preco_pullback_ideal = entrada_pb

    suportes_abaixo = sorted(
        [p for p in (snap.suporte_consolidado_1, snap.suporte_consolidado_2, snap.fib_fundo) if 0 < p < entrada_pb],
        reverse=True,
    )
    resistencias_acima = sorted(
        [p for p in (snap.resistencia_consolidada_1, snap.resistencia_consolidada_2, snap.fib_topo) if p > entrada_pb]
    )
    sup_ref = suportes_abaixo[0] if suportes_abaixo else 0.0
    res_ref = resistencias_acima[0] if resistencias_acima else 0.0

    return calcular_gestao_risco(
        preco_entrada=entrada_pb,
        atr=snap.atr,
        direcao=dir_norm,
        multiplicador_atr=multiplicador_atr,
        casas_decimais=snap.casas_decimais,
        modalidade=modalidade,
        moeda=snap.moeda,
        suporte_ref=sup_ref,
        resistencia_ref=res_ref,
    )


def validar_sanidade_sinal(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    q10: Optional[ResultadoQuant10Anos] = None,
    exigir_vantagem_operacional: bool = False,
    verificar_frescor: bool = True,
) -> Tuple[bool, str]:
    valores_criticos = (
        snap.preco_atual,
        snap.atr,
        plano.entrada,
        plano.stop_loss,
        plano.alvo_1,
        plano.alvo_2,
        plano.risco_unitario,
    )
    if any((v is None or math.isnan(v) or math.isinf(v) or v <= 0.0) for v in valores_criticos):
        return False, "Valores numéricos inválidos (NaN/zero) no plano."

    if plano.direcao == "COMPRA":
        if not (0.0 < plano.stop_loss < plano.entrada < plano.alvo_1 < plano.alvo_2):
            return (
                False,
                f"Geometria LONG inválida: Stop ({plano.stop_loss}) / Entrada ({plano.entrada}) / Alvos ({plano.alvo_1}, {plano.alvo_2}).",
            )
    elif plano.direcao == "VENDA":
        if not (plano.stop_loss > plano.entrada > plano.alvo_1 > plano.alvo_2 > 0.0):
            return (
                False,
                f"Geometria SHORT inválida: Stop ({plano.stop_loss}) deve ser > Entrada ({plano.entrada}) > Alvos ({plano.alvo_1}, {plano.alvo_2}).",
            )
    else:
        return False, f"Direção desconhecida: {plano.direcao}"

    mod_up = (plano.modalidade or "").upper()
    teto_risco_pct = 18.5 if "POSITION" in mod_up else (12.5 if "SWING" in mod_up else 4.2)
    if plano.risco_percentual > teto_risco_pct:
        return False, f"Stop excessivamente longo ({plano.risco_percentual:.1f}% > teto {teto_risco_pct:.1f}%)."

    if plano.rr_alvo_1 < 1.20:
        return False, f"Risco/Retorno insuficiente (1:{plano.rr_alvo_1:.2f} < 1:1.20)."

    if verificar_frescor and snap.velas_reais and snap.velas_reais[-1][0] > 86400.0:
        ok_fresco, motivo_fresco = verificar_frescor_velas(snap.velas_reais, snap.intervalo, snap.screener)
        if not ok_fresco:
            return False, motivo_fresco

    if exigir_vantagem_operacional:
        if q10 is None:
            return False, "Sem auditoria quantitativa histórica."
        if not q10.vantagem_estatistica or q10.esperanca_matematica_r < 0.08:
            return False, f"Esperança matemática líquida insuficiente ({q10.esperanca_matematica_r:+.2f}R)."
        if "FICAR DE FORA" in q10.estrategia_teoria_jogos:
            return False, "Teoria dos Jogos determinou FICAR DE FORA."
        if snap.xgb_disponivel and q10.prob_vitoria_xgb < 0.48:
            return False, f"XGBoost OOS vetou o setup (p={q10.prob_vitoria_xgb * 100:.1f}% < 48%)."

    return True, "OK"


# ==============================================================================
# 4B. PADRÕES EM 10 ANOS + ESPERANÇA MATEMÁTICA (EV) + TEORIA DOS JOGOS + KELLY
# ==============================================================================
def _classificar_nome_padrao_10a(snap: SnapshotIndicadores, direcao: str) -> str:
    if (0 < snap.adx < 18.0) or "CONSOLIDAÇÃO" in snap.tipo_setup:
        return "Consolidação Lateral (Sem Tendência)"
    if direcao == "COMPRA":
        if "TESTANDO TETO" in snap.zona_sr_descricao or "ESTICADO" in snap.tipo_setup or snap.rsi > 70.0:
            return "Topo Esticado em Resistência"
        if "APOIADO EM SUPORTE" in snap.zona_sr_descricao:
            return "Defesa Institucional no Suporte"
        if "PULLBACK" in snap.tipo_setup or (
            snap.fib_618 > 0 and abs(snap.preco_atual - snap.fib_500) <= 1.25 * max(snap.atr, 1e-9)
        ):
            return "Pullback Fib 50%-61.8% em Alta"
        if "ROMPENDO" in snap.zona_sr_descricao:
            return "Rompimento de Pivô com Fluxo"
        return "Continuação de Tendência de Alta"

    if snap.rsi < 30.0 or "SOBREVENDA" in snap.tipo_setup:
        return "Sobrevenda Esticada no Fundo"
    if "PULLBACK" in snap.tipo_setup:
        return "Pullback Vendedor na EMA/Fib"
    return "Tendência de Baixa Confirmada"


def _canal_sr_estreito_demais(snap: SnapshotIndicadores) -> Tuple[bool, float, float]:
    sup1 = snap.suporte_consolidado_1
    res1 = snap.resistencia_consolidada_1
    p_atual = snap.preco_atual
    if sup1 <= 0.0 or res1 <= sup1 or p_atual <= 0.0:
        return False, 0.0, 0.0

    largura = res1 - sup1
    pct_canal = (largura / p_atual) * 100.0
    eh_intra = (snap.intervalo or "1d").strip().lower() in ("5m", "15m", "30m", "1h")
    min_atr_canal = 1.65 * max(snap.atr, 1e-9)
    min_pct_canal = 0.90 if eh_intra else 2.10
    estreito = (largura < min_atr_canal) or (pct_canal < min_pct_canal)
    return estreito, largura, round(pct_canal, 2)


def _custo_operacional_por_ativo_r(ativo: AtivoMonitorado, direcao: str, intervalo: str) -> float:
    tf = (intervalo or "1d").lower()
    fator_tf = 1.35 if tf in ("5m", "15m", "30m") else 1.0
    if ativo.screener == "crypto":
        return round(0.07 * fator_tf, 3)
    if ativo.screener == "brazil" and direcao == "VENDA":
        return round(0.09 * fator_tf, 3)
    return round(0.06 * fator_tf, 3)


def analisar_padrao_10_anos(
    ativo: AtivoMonitorado,
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
) -> ResultadoQuant10Anos:
    rr_real = round(max(0.3, plano.rr_alvo_1), 2)
    snap.payoff_sr_real = rr_real
    nome_padrao = _classificar_nome_padrao_10a(snap, plano.direcao)
    eh_compra = plano.direcao == "COMPRA"
    tf_analise = (snap.intervalo or "1d").lower().strip()
    custo_r = _custo_operacional_por_ativo_r(ativo, plano.direcao, tf_analise)

    velas_brutas, _ = obter_historico_backtest_timeframe(ativo, tf_analise)
    if len(velas_brutas) < 50 and len(snap.velas_reais) >= 50:
        velas_brutas = list(snap.velas_reais)

    velas_fechadas, _ = separar_velas_fechadas(velas_brutas, intervalo=tf_analise)
    if len(velas_fechadas) < 45 and len(velas_brutas) >= 45:
        velas_fechadas = list(velas_brutas[:-1]) if len(velas_brutas) > 45 else list(velas_brutas)

    n = len(velas_fechadas)
    if tf_analise in ("1d", "1w"):
        if n >= 2 and velas_fechadas[-1][0] > velas_fechadas[0][0] > 86400.0:
            span_anos = (velas_fechadas[-1][0] - velas_fechadas[0][0]) / (365.25 * 86400.0)
            periodo_num = round(min(10.5, max(0.2, span_anos)), 1)
        else:
            divisor = 52.0 if tf_analise == "1w" else (365.25 if ativo.screener == "crypto" else 252.0)
            periodo_num = round(min(10.0, max(0.2, n / divisor)), 1) if n > 0 else 0.0
        unidade_tempo = "anos"
    else:
        if n >= 2 and velas_fechadas[-1][0] > velas_fechadas[0][0] > 86400.0:
            span_dias = max(1.0, (velas_fechadas[-1][0] - velas_fechadas[0][0]) / 86400.0)
        else:
            span_dias = max(1.0, float(n) * 0.25)
        if span_dias >= 365.0:
            periodo_num = round(span_dias / 365.25, 1)
            unidade_tempo = "anos"
        else:
            periodo_num = round(span_dias, 0)
            unidade_tempo = "dias"

    painel_macro: Optional[PainelMacro10Anos] = None
    tem_ts_epoch = bool(velas_fechadas and velas_fechadas[-1][0] > 86400.0)
    if tem_ts_epoch:
        try:
            painel_macro = carregar_painel_macro_10_anos(forcar_atualizacao=False)
        except Exception:
            painel_macro = None

    velas_para_xgb = velas_fechadas if (tf_analise == "1d" and len(velas_fechadas) >= 210) else snap.velas_reais
    pred_xgb = prever_probabilidade_xgboost(
        velas=velas_para_xgb,
        intervalo=tf_analise,
        screener=ativo.screener,
        simbolo=ativo.simbolo,
        direcao=plano.direcao,
        painel_macro=painel_macro,
    )
    snap.xgb_disponivel = pred_xgb.disponivel
    if pred_xgb.disponivel:
        snap.prob_alta_xgboost = pred_xgb.prob_alta_pct
        snap.sinal_xgboost = pred_xgb.sinal_label
        snap.fator_chave_xgboost = pred_xgb.fator_chave_shap

    resultados_r: List[float] = []
    ts_analogos_exec: List[float] = []
    resultados_pb_r: List[float] = []
    tentativas_pb = 0
    qtd_violinadas = 0

    horizonte_fwd = 12 if tf_analise in ("1d", "4h") else (8 if tf_analise == "1w" else 16)
    mult_atr_hist = (
        ATR_MULTIPLIER_POSITION
        if "POSITION" in plano.modalidade
        else (ATR_MULTIPLIER_SWING if "SWING" in plano.modalidade else ATR_MULTIPLIER)
    )

    if n >= 65:
        opens = [float(v[1]) for v in velas_fechadas]
        highs = [float(v[2]) for v in velas_fechadas]
        lows = [float(v[3]) for v in velas_fechadas]
        closes = [float(v[4]) for v in velas_fechadas]

        ema9 = calc_ema_serie_causal(closes, 9)
        ema21 = calc_ema_serie_causal(closes, 21)
        rsi14 = calc_rsi_wilder_serie_causal(closes, 14)
        atr14 = calc_atr_wilder_serie_causal(highs, lows, closes, 14)

        usar_sma200_estrita = n >= (MIN_WARMUP_BARS + horizonte_fwd + 20)
        sma_macro = calc_sma_serie_estrita(closes, 200 if usar_sma200_estrita else 50)
        inicio_scan = MIN_WARMUP_BARS if usar_sma200_estrita else 52
        fim_scan = n - horizonte_fwd - 1

        idx_ref = n - 1
        s_macro_ref = sma_macro[idx_ref] if not math.isnan(sma_macro[idx_ref]) else snap.sma_200
        alvo_macro = 1 if closes[idx_ref] >= s_macro_ref else -1
        alvo_emas = 1 if ema9[idx_ref] >= ema21[idx_ref] else -1
        alvo_rsi = rsi14[idx_ref]
        j0_ref = max(0, idx_ref - 44)
        max_ref = max(highs[j0_ref : idx_ref + 1])
        min_ref = min(lows[j0_ref : idx_ref + 1])
        alvo_pos = (closes[idx_ref] - min_ref) / max(max_ref - min_ref, atr14[idx_ref], 1e-9)
        alvo_dist_ema = (closes[idx_ref] - ema21[idx_ref]) / max(atr14[idx_ref], 1e-9)

        indices_escolhidos: List[int] = []
        espacamento = max(horizonte_fwd, 6)

        for i in range(inicio_scan, max(inicio_scan, fim_scan)):
            if math.isnan(sma_macro[i]):
                continue
            macro_i = 1 if closes[i] >= sma_macro[i] else -1
            if macro_i != alvo_macro:
                continue

            j0 = max(0, i - 44)
            max_45 = max(highs[j0 : i + 1])
            min_45 = min(lows[j0 : i + 1])
            pos_i = (closes[i] - min_45) / max(max_45 - min_45, atr14[i], 1e-9)
            emas_i = 1 if ema9[i] >= ema21[i] else -1
            dist_ema_i = (closes[i] - ema21[i]) / max(atr14[i], 1e-9)

            pen_emas = 0.0 if emas_i == alvo_emas else 0.28
            diff_rsi = abs(rsi14[i] - alvo_rsi) / 50.0
            diff_pos = abs(pos_i - alvo_pos) * 0.85
            diff_dema = min(1.5, abs(dist_ema_i - alvo_dist_ema) / 3.0)
            dist_total = pen_emas + (0.45 * diff_rsi) + (0.45 * diff_pos) + (0.30 * diff_dema)

            if dist_total <= 0.46 and (not indices_escolhidos or (i - indices_escolhidos[-1]) >= espacamento):
                indices_escolhidos.append(i)

        rr_sim = max(0.6, min(rr_real, 4.0))

        for idx in indices_escolhidos:
            sim_mkt = simular_trade_triple_barrier(
                opens=opens,
                highs=highs,
                lows=lows,
                closes=closes,
                atr14=atr14,
                idx_sinal=idx,
                direcao=plano.direcao,
                horizonte_bars=horizonte_fwd,
                mult_atr_stop=mult_atr_hist,
                rr_alvo=rr_sim,
                custo_r=custo_r,
            )
            if sim_mkt is None:
                continue
            ret_liq, _, violinada = sim_mkt
            resultados_r.append(ret_liq)
            ts_analogos_exec.append(float(velas_fechadas[idx][0]))
            if violinada:
                qtd_violinadas += 1

            tentativas_pb += 1
            preco_lim = (closes[idx] - 0.50 * atr14[idx]) if eh_compra else (closes[idx] + 0.50 * atr14[idx])
            sim_pb = simular_trade_triple_barrier(
                opens=opens,
                highs=highs,
                lows=lows,
                closes=closes,
                atr14=atr14,
                idx_sinal=idx,
                direcao=plano.direcao,
                horizonte_bars=horizonte_fwd,
                mult_atr_stop=mult_atr_hist,
                rr_alvo=rr_sim,
                custo_r=custo_r,
                preco_entrada_limite=preco_lim,
            )
            if sim_pb is not None:
                resultados_pb_r.append(sim_pb[0])

    min_amostras_validas = 15 if tf_analise == "1d" else 10
    ocorrencias = len(resultados_r)

    if ocorrencias > 0:
        wins = [r for r in resultados_r if r > 0.0]
        losses = [abs(r) for r in resultados_r if r <= 0.0]
        p_emp = len(wins) / float(ocorrencias)
        avg_win_r = round(sum(wins) / float(len(wins)), 2) if wins else max(0.3, rr_real - custo_r)
        avg_loss_r = round(max(0.35, sum(losses) / float(len(losses))), 2) if losses else round(1.0 + custo_r, 2)
        prob_violinada = round((qtd_violinadas / float(max(len(wins), 1))) * 100.0, 1)
    else:
        p_emp = pred_xgb.prob_vitoria_calibrada if pred_xgb.disponivel else 0.40
        avg_win_r = round(pred_xgb.avg_win_liquido_r if pred_xgb.disponivel else max(0.3, rr_real - custo_r), 2)
        avg_loss_r = round(pred_xgb.avg_loss_liquido_r if pred_xgb.disponivel else (1.0 + custo_r), 2)
        prob_violinada = 30.0

    if pred_xgb.disponivel and ocorrencias > 0:
        peso_emp = ocorrencias / float(ocorrencias + 22.0)
        p_win = (peso_emp * p_emp) + ((1.0 - peso_emp) * pred_xgb.prob_vitoria_calibrada)
    elif pred_xgb.disponivel:
        p_win = pred_xgb.prob_vitoria_calibrada
    else:
        p_win = p_emp

    ev_r = round((p_win * avg_win_r) - ((1.0 - p_win) * avg_loss_r), 2)
    wr_pct = round(p_win * 100.0, 1)
    wr_min_empate = round((avg_loss_r / max(avg_win_r + avg_loss_r, 1e-9)) * 100.0, 1)

    n_eff = float(ocorrencias) + (22.0 if pred_xgb.disponivel else 0.0)
    if n_eff > 0.0:
        margem_wr_95 = round(1.96 * math.sqrt(max(p_win * (1.0 - p_win), 0.01) / max(n_eff, 1.0)) * 100.0, 1)
        if ocorrencias >= 5:
            mu_emp = sum(resultados_r) / float(ocorrencias)
            var_emp = sum((r - mu_emp) ** 2 for r in resultados_r) / float(max(ocorrencias - 1, 1))
            sd_r = max(0.35, math.sqrt(var_emp))
        else:
            sd_r = max(0.35, math.sqrt(max(p_win * (1.0 - p_win), 0.04)) * (avg_win_r + avg_loss_r))
        se_ev = round(sd_r / math.sqrt(max(n_eff, 1.0)), 3)
        t_stat = round(ev_r / max(se_ev, 0.01), 2)
        ev_conservador = round(ev_r - se_ev, 2)
    else:
        margem_wr_95 = 0.0
        se_ev = 0.0
        t_stat = 0.0
        ev_conservador = 0.0

    if len(resultados_pb_r) >= 6 and tentativas_pb > 0:
        taxa_fill = min(1.0, len(resultados_pb_r) / float(tentativas_pb))
        ev_pb_condicional = sum(resultados_pb_r) / float(len(resultados_pb_r))
        if pred_xgb.disponivel:
            ev_pb_condicional += (pred_xgb.prob_vitoria_calibrada - p_emp) * (avg_win_r + avg_loss_r) * 0.5
        u_pullback = round(taxa_fill * ev_pb_condicional, 2)
    else:
        u_pullback = round(ev_r * 0.85, 2)

    canal_estreito, _, _ = _canal_sr_estreito_demais(snap)
    congestao_estreita_sem_tendencia = canal_estreito and (0.0 < snap.adx < 20.0)

    esticado_ou_lateral = (
        (0 < snap.adx < 18.0)
        or (eh_compra and ("TESTANDO TETO" in snap.zona_sr_descricao or snap.rsi > 70.0))
        or ((not eh_compra) and snap.rsi < 30.0)
        or ("ESTICADO" in snap.tipo_setup)
    )
    penalidade_s1 = (0.25 if esticado_ou_lateral else 0.0) + (0.10 if prob_violinada >= 45.0 else 0.0)
    u_entrar = round(ev_r - penalidade_s1, 2)

    amostra_insuficiente = (ocorrencias < min_amostras_validas) and (not pred_xgb.disponivel)
    sem_significancia = (ev_r > 0.05) and (t_stat < 0.55) and (n_eff < 60.0)
    vetado_xgb = pred_xgb.disponivel and pred_xgb.prob_vitoria_calibrada < 0.45

    if (
        amostra_insuficiente
        or congestao_estreita_sem_tendencia
        or vetado_xgb
        or rr_real < 1.20
        or (ev_r <= 0.05 and u_pullback <= 0.06)
        or sem_significancia
        or (0 < snap.adx < 16.5 and ev_r < 0.16)
    ):
        if amostra_insuficiente:
            motivo_fora = "Amostra Insuficiente"
        elif congestao_estreita_sem_tendencia:
            motivo_fora = "Canal Estreito · Sem Amplitude"
        elif sem_significancia:
            motivo_fora = f"Sem Significância Estatística (±{margem_wr_95:.0f}%)"
        else:
            motivo_fora = "EV ≤ 0 · Proteger Banca"
        estrategia_gt = f"⚪ FICAR DE FORA ({motivo_fora})"
        tem_vantagem = False
    elif (
        u_entrar >= u_pullback
        and ev_r >= 0.15
        and ev_conservador > 0.0
        and t_stat >= 1.0
        and n_eff >= 25.0
        and rr_real >= 1.35
        and not esticado_ou_lateral
        and (not pred_xgb.disponivel or pred_xgb.prob_vitoria_calibrada >= 0.51)
    ):
        estrategia_gt = (
            "🟢 ENTRAR AGORA (Estratégia Dominante)"
            if eh_compra
            else "🔴 VENDA AGORA (Estratégia Dominante)"
        )
        tem_vantagem = True
    elif (u_pullback >= 0.07 or ev_r >= 0.08) and t_stat >= 0.55:
        estrategia_gt = "🟡 ORDEM NO PULLBACK (Defesa Anti-Violinada)"
        tem_vantagem = True
        ev_r = max(ev_r, u_pullback)
    else:
        estrategia_gt = "⚪ FICAR DE FORA (EV ≤ 0 · Proteger Banca)"
        tem_vantagem = False

    b_payoff = max(avg_win_r / max(avg_loss_r, 0.2), 0.4)
    f_kelly_full = max(0.0, (p_win * b_payoff - (1.0 - p_win)) / b_payoff) if (tem_vantagem and ev_r > 0.05) else 0.0
    fator_conf_kelly = min(1.0, max(0.30, t_stat / 1.60)) if t_stat > 0 else 0.5
    kelly_seguro = round(min(3.0, 0.25 * f_kelly_full * fator_conf_kelly * 100.0), 2) if tem_vantagem else 0.0

    linha_macro = ""
    alerta_cal = ""
    ctx_macro_dict: Dict[str, Any] = {}
    reg_atual = "JURO_NEUTRO"
    n_mesmo_reg = 0
    wr_mesmo_reg = 0.0
    ev_mesmo_reg = 0.0
    linha_mem_10a = ""
    episodios_10a: List[Dict[str, Any]] = []

    if painel_macro is not None and (len(painel_macro.selic_diaria) > 0 or len(painel_macro.vix) > 0):
        ts_ref_macro = dt.datetime.now(dt.timezone.utc).timestamp()
        if tem_ts_epoch and (ts_ref_macro - float(velas_fechadas[-1][0])) > (10.0 * 86400.0):
            ts_ref_macro = float(velas_fechadas[-1][0])

        est_macro = obter_estado_macro_asof(painel_macro, ts_consulta=ts_ref_macro)
        permitir_drivers_live = (dt.datetime.now(dt.timezone.utc).timestamp() - ts_ref_macro) < (5.0 * 86400.0)
        linha_macro = formatar_linha_macro_curta(
            est_macro,
            ativo.screener,
            intervalo=tf_analise,
            simbolo=ativo.simbolo,
            permitir_rede_intraday=permitir_drivers_live,
        )
        ctx_macro_dict = estado_macro_para_dict(est_macro)

        if est_macro.alerta_risco_evento:
            alerta_cal = f"{est_macro.proximo_evento_monetario} em {est_macro.horas_ate_evento:.0f}h"
            if kelly_seguro > 0:
                kelly_seguro = round(kelly_seguro * 0.5, 2)
            if "Estratégia Dominante" in estrategia_gt and ev_r < 0.25:
                estrategia_gt = "🟡 ORDEM NO PULLBACK (Defesa Pré-COPOM/FOMC)"

        mem_10a = construir_memoria_causal_10a(
            velas_fechadas=velas_fechadas,
            simbolo=ativo.simbolo,
            screener=ativo.screener,
            intervalo=tf_analise,
            painel_macro=painel_macro,
            ts_analogos=ts_analogos_exec,
            resultados_r_analogos=resultados_r,
            ts_limite_max=ts_ref_macro,
        )
        reg_atual = mem_10a.regime_monetario_atual
        n_mesmo_reg = mem_10a.ocorrencias_mesmo_regime
        wr_mesmo_reg = mem_10a.wr_mesmo_regime_pct
        ev_mesmo_reg = mem_10a.ev_mesmo_regime_r
        linha_mem_10a = mem_10a.linha_resumo_curta
        episodios_10a = mem_10a.episodios_para_dict()

    res_quant = ResultadoQuant10Anos(
        nome_padrao=nome_padrao,
        anos_analisados=periodo_num,
        total_velas_10a=n,
        ocorrencias_similares=ocorrencias,
        win_rate_pct=wr_pct,
        ganho_medio_r=avg_win_r,
        perda_media_r=avg_loss_r,
        esperanca_matematica_r=ev_r,
        payoff_risco_retorno=rr_real,
        win_rate_minimo_empate=wr_min_empate,
        prob_violinada_pct=prob_violinada,
        estrategia_teoria_jogos=estrategia_gt,
        utilidade_entrar_r=u_entrar,
        utilidade_pullback_r=u_pullback,
        kelly_seguro_pct=kelly_seguro,
        vantagem_estatistica=tem_vantagem,
        prob_vitoria_xgb=pred_xgb.prob_vitoria_calibrada if pred_xgb.disponivel else round(p_win, 4),
        modelo_xgb_id=pred_xgb.modelo_id,
        custo_operacional_r=custo_r,
        unidade_tempo_backtest=unidade_tempo,
        margem_erro_wr_95_pct=margem_wr_95,
        erro_padrao_ev_r=se_ev,
        t_stat_ev=t_stat,
        ev_conservador_r=ev_conservador,
        regime_monetario_atual=reg_atual,
        ocorrencias_mesmo_regime=n_mesmo_reg,
        wr_mesmo_regime_pct=wr_mesmo_reg,
        ev_mesmo_regime_r=ev_mesmo_reg,
        linha_macro_atual=linha_macro,
        linha_memoria_10a=linha_mem_10a,
        alerta_calendario_macro=alerta_cal,
        contexto_macro_dict=ctx_macro_dict,
        episodios_10a_lista=episodios_10a,
    )
    snap.quant_10a = res_quant
    return res_quant


def _montar_universo_radar_10a() -> Tuple[AtivoMonitorado, ...]:
    vistos: Set[str] = set()
    lista: List[AtivoMonitorado] = []
    for a in (*CARTEIRA_SWING_B3, *CARTEIRA_SWING_CRIPTO, *CARTEIRA_SWING_GLOBAL_MACRO):
        if a.simbolo.upper() not in vistos:
            vistos.add(a.simbolo.upper())
            lista.append(a)
    return tuple(lista)


UNIVERSO_RADAR_10_ANOS: Tuple[AtivoMonitorado, ...] = _montar_universo_radar_10a()


def _pontuar_setup_quant_10a(snap: SnapshotIndicadores, plano: PlanoRisco, aprovado_pre: bool) -> float:
    q = snap.quant_10a
    ev_pts = (q.esperanca_matematica_r * 55.0) if q else 0.0
    gt_pts = (
        28.0
        if (q and "Estratégia Dominante" in q.estrategia_teoria_jogos)
        else (10.0 if (q and "PULLBACK" in q.estrategia_teoria_jogos) else -75.0)
    )
    xgb_pts = ((q.prob_vitoria_xgb - 0.50) * 50.0) if (q and snap.xgb_disponivel) else 0.0
    rr_pts = min(24.0, plano.rr_alvo_1 * 9.0) if plano.rr_alvo_1 >= 1.25 else -18.0
    if plano.direcao == "COMPRA":
        sr_pts = (
            14.0
            if "APOIADO EM SUPORTE" in snap.zona_sr_descricao
            else (10.0 if "ROMPENDO" in snap.zona_sr_descricao else (-12.0 if "TESTANDO TETO" in snap.zona_sr_descricao else 0.0))
        )
    else:
        sr_pts = 12.0 if "TESTANDO TETO" in snap.zona_sr_descricao else 0.0
    return round(snap.score_quant_local + (20.0 if aprovado_pre else 0.0) + ev_pts + gt_pts + xgb_pts + rr_pts + sr_pts, 2)


def minerar_lote_radar_10_anos(qtd_ativos: int = 2) -> int:
    global _IDX_CURSOR_RADAR_10A
    if not UNIVERSO_RADAR_10_ANOS:
        return 0

    simbolos_global = {a.simbolo for a in CARTEIRA_SWING_GLOBAL_MACRO}
    minerados = 0
    total_u = len(UNIVERSO_RADAR_10_ANOS)

    for _ in range(max(1, qtd_ativos)):
        ativo = UNIVERSO_RADAR_10_ANOS[_IDX_CURSOR_RADAR_10A % total_u]
        _IDX_CURSOR_RADAR_10A = (_IDX_CURSOR_RADAR_10A + 1) % total_u

        snap = extrair_dados_tradingview(ativo, "1d", enriquecer_mtf=False)
        if not snap:
            continue
        aprovado_pre, _ = pre_filtrar_confluencia_quant(snap)
        direcao, status_vies = diagnosticar_direcao_sob_demanda(snap)
        plano = calcular_gestao_risco(
            preco_entrada=snap.preco_atual,
            atr=snap.atr,
            direcao=direcao,
            multiplicador_atr=ATR_MULTIPLIER_SWING,
            casas_decimais=snap.casas_decimais,
            modalidade="SWING TRADE",
            moeda=snap.moeda,
            suporte_ref=snap.suporte_consolidado_1,
            resistencia_ref=snap.resistencia_consolidada_1,
        )
        q10 = analisar_padrao_10_anos(ativo, snap, plano)
        plano = resolver_plano_operacional_coerente(
            snap=snap,
            plano_base=plano,
            estrategia_gt=q10.estrategia_teoria_jogos,
            multiplicador_atr=ATR_MULTIPLIER_SWING,
            modalidade="SWING TRADE",
        )
        ok_san, _ = validar_sanidade_sinal(snap, plano, q10=q10, exigir_vantagem_operacional=False)
        if not ok_san:
            continue
        nota_q = _pontuar_setup_quant_10a(snap, plano, aprovado_pre)

        classe_ativo = (
            "GLOBAL" if ativo.simbolo in simbolos_global else ("CRIPTO" if ativo.screener == "crypto" else "B3")
        )
        _RADAR_PADROES_10A[ativo.simbolo.upper()] = (
            time.monotonic(),
            nota_q,
            classe_ativo,
            snap,
            plano,
            aprovado_pre,
            "GATILHO CONFIRMADO" if aprovado_pre else status_vies,
        )
        minerados += 1

        if q10.esperanca_matematica_r >= 0.25 and "Estratégia Dominante" in q10.estrategia_teoria_jogos:
            logger.info(
                "🧬 [Radar 10 Anos] Padrão de EV+ detectado em %s: %s | EV=%+.2fR | WinRate=%.1f%% (%dx em %.1fa) | RR=1:%.1f",
                snap.simbolo,
                q10.nome_padrao,
                q10.esperanca_matematica_r,
                q10.win_rate_pct,
                q10.ocorrencias_similares,
                q10.anos_analisados,
                plano.rr_alvo_1,
            )

    return minerados


# ==============================================================================
# 5. AUDITORIA QUANTITATIVA VIA GEMINI API (FREE TIER + CIRCUIT BREAKER)
# ==============================================================================
def _pontuar_modelo_gemini(nome: str) -> int:
    n = (nome or "").lower().strip()
    if not n.startswith("gemini-") or "flash" not in n or any(x in n for x in _MODELOS_GEMINI_EXCLUSAO):
        return -1
    m_ver = re.search(r"gemini-(\d+)(?:\.(\d+))?", n)
    major = int(m_ver.group(1)) if m_ver else 0
    minor = int(m_ver.group(2) or 0) if m_ver else 0
    if m_ver and (major, minor) < (2, 5):
        return -1
    base_familia = 2000 if "flash-lite" in n else 1000
    penalidade = (-15 if ("preview" in n or "exp" in n) else 0) + (-20 if "latest" in n else 0)
    return base_familia + (major * 100 + minor * 10) + penalidade


def descobrir_modelos_gemini_gratuitos(api_key: str) -> List[str]:
    global _MODELO_VENCEDOR_SESSAO
    if not _CACHE_MODELOS_ATIVOS:
        descobertos: List[str] = []
        try:
            resp = requests.get(
                f"{GEMINI_API_BASE}?pageSize=100",
                headers={"Accept": "application/json", "x-goog-api-key": api_key},
                timeout=10,
            )
            if resp.status_code == 200:
                modelos = resp.json().get("models", [])
                ranqueados: List[Tuple[int, str]] = []
                for m in modelos:
                    if not isinstance(m, dict):
                        continue
                    if "generateContent" not in (m.get("supportedGenerationMethods") or []):
                        continue
                    nome = str(m.get("name") or "").replace("models/", "").strip()
                    sc = _pontuar_modelo_gemini(nome)
                    if sc > 0:
                        ranqueados.append((sc, nome))
                ranqueados.sort(key=lambda x: x[0], reverse=True)
                descobertos = [nome for _, nome in ranqueados[:10]]
        except Exception:
            pass

        combinados = list(dict.fromkeys([*(descobertos or []), *GEMINI_MODELS_FALLBACK]))
        _CACHE_MODELOS_ATIVOS.extend(combinados)

    ordenados: List[str] = []
    if (
        _MODELO_VENCEDOR_SESSAO
        and _MODELO_VENCEDOR_SESSAO in _CACHE_MODELOS_ATIVOS
        and _MODELO_VENCEDOR_SESSAO not in _MODELOS_BLOQUEADOS_SESSAO
        and _MODELO_VENCEDOR_SESSAO not in _MODELOS_DEGRADADOS_SESSAO
    ):
        ordenados.append(_MODELO_VENCEDOR_SESSAO)
    for m in _CACHE_MODELOS_ATIVOS:
        if m not in _MODELOS_BLOQUEADOS_SESSAO and m not in _MODELOS_DEGRADADOS_SESSAO and m not in ordenados:
            ordenados.append(m)
    for m in _CACHE_MODELOS_ATIVOS:
        if m not in _MODELOS_BLOQUEADOS_SESSAO and m in _MODELOS_DEGRADADOS_SESSAO and m not in ordenados:
            ordenados.append(m)
    return ordenados


def _extrair_json_resposta(texto: str) -> Optional[Dict[str, Any]]:
    if not texto:
        return None
    s = texto.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1)
    else:
        i, f = s.find("{"), s.rfind("}")
        if i != -1 and f > i:
            s = s[i : f + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def gerar_auditoria_quant_fallback(snap: SnapshotIndicadores, plano: PlanoRisco) -> AuditoriaIA:
    ok_pre, motivo = pre_filtrar_confluencia_quant(snap)
    m, c = snap.moeda, snap.casas_decimais
    pos_vwma = "acima" if (snap.vwma <= 0 or snap.preco_atual >= snap.vwma) else "abaixo"
    nota = calcular_score_quant_local(snap, plano.direcao)

    if ok_pre and nota >= NOTA_MINIMA_IA:
        regime = "TENDENCIA_FORTE" if snap.adx >= 25 else "TENDENCIA_MODERADA"
        racional = (
            f"{snap.simbolo} a {_fmt_preco(snap.preco_atual, m, c)} ({snap.tipo_setup}), "
            f"alinhado com EMA 9 ({_fmt_preco(snap.ema_9, m, c)}), EMA 21 ({_fmt_preco(snap.ema_21, m, c)}), "
            f"{pos_vwma} da VWMA ({_fmt_preco(snap.vwma or snap.ema_21, m, c)}) e Fib 61.8% em {_fmt_preco(snap.fib_618, m, c)}."
        )
        alerta = f"Parcial de 50% no Alvo 1 ({_fmt_preco(plano.alvo_1, m, c)}) e Stop no Break-Even ({_fmt_preco(plano.entrada, m, c)})."
        return AuditoriaIA(True, nota, regime, racional, alerta, "", "Motor Quant Institucional")

    regime = "CONSOLIDACAO" if (0 < snap.adx < 18.0) else "AGUARDANDO_GATILHO"
    racional = (
        f"No {snap.intervalo.upper()}, {snap.simbolo} negocia a {_fmt_preco(snap.preco_atual, m, c)} "
        f"(EMA 9: {_fmt_preco(snap.ema_9, m, c)} | EMA 21: {_fmt_preco(snap.ema_21, m, c)} | Fib 61.8%: {_fmt_preco(snap.fib_618, m, c)}). "
        f"Filtro: {motivo}"
    )
    alerta = f"Aguardar gatilho limpo na zona de Fibonacci 61.8% ({_fmt_preco(snap.fib_618, m, c)}) ou Suporte ({_fmt_preco(snap.suporte_consolidado_1, m, c)})."
    return AuditoriaIA(False, min(nota, 68), regime, racional, alerta, motivo, "Motor Quant Institucional")


def auditar_sinal_com_gemini(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    api_key: str = GEMINI_API_KEY,
) -> Optional[AuditoriaIA]:
    global _MODELO_VENCEDOR_SESSAO
    if not api_key:
        return None
    modelos = descobrir_modelos_gemini_gratuitos(api_key)
    if not modelos:
        return None

    q_ctx = snap.quant_10a
    payload_ind = {
        "ativo": snap.simbolo,
        "timeframe": snap.intervalo,
        "direcao": plano.direcao,
        "preco_atual": snap.preco_atual,
        "ema_9": snap.ema_9,
        "ema_21": snap.ema_21,
        "sma_200": snap.sma_200,
        "vwma": snap.vwma,
        "rsi_14": snap.rsi,
        "adx_14": snap.adx,
        "suporte_1": snap.suporte_consolidado_1,
        "resistencia_1": snap.resistencia_consolidada_1,
        "fib_500": snap.fib_500,
        "fib_618": snap.fib_618,
        "padrao_candle": snap.padrao_vela_gatilho,
        "plano_risco": asdict(plano),
        "estatistica_10_anos": (
            {
                "padrao": q_ctx.nome_padrao,
                "ocorrencias": q_ctx.ocorrencias_similares,
                "win_rate_pct": q_ctx.win_rate_pct,
                "ev_liquido_r": q_ctx.esperanca_matematica_r,
                "teoria_dos_jogos": q_ctx.estrategia_teoria_jogos,
                "regime_monetario": q_ctx.regime_monetario_atual,
                "wr_mesmo_regime_pct": q_ctx.wr_mesmo_regime_pct,
            }
            if q_ctx
            else {}
        ),
        "macro_atual": q_ctx.contexto_macro_dict if q_ctx else {},
        "memoria_historica_10a": (q_ctx.episodios_10a_lista[:2] if q_ctx else []),
    }
    prompt = (
        f"Audite com rigor institucional (técnico + price action + quantitativo 10 anos + macroeconômico) este setup:\n"
        f"{json.dumps(payload_ind, ensure_ascii=False)}\n"
        "REGRAS ESTRITAS:\n"
        "1. Verifique alinhamento técnico (EMAs, SMA200, RSI, ADX, S/R, Fibonacci, Price Action), Esperança Matemática líquida e coerência com o regime de juros/liquidez em `macro_atual`.\n"
        "2. Em VENDA/SHORT, os alvos ficam ABAIXO da entrada e o stop ACIMA da entrada; jamais inverta essa geometria.\n"
        "3. Se citar precedente histórico ou taxa macroeconômica, use EXCLUSIVAMENTE os números presentes em `macro_atual` e `memoria_historica_10a` (proibido inventar manchetes ou dados externos).\n"
        "4. Se `alerta_risco_evento` for true (<24h para COPOM/FOMC) ou EV líquido < 0.08R, exija cautela ou vete entrada esticada.\n"
        "Retorne APENAS JSON válido com: aprovado (bool), nota_confluencia (0-100), regime_mercado, "
        "racional_tecnico (2 frases curtas sem citar IA/XGBoost), alerta_risco (1 frase objetiva), motivo_veto."
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 800, "responseMimeType": "application/json"},
    }
    for modelo in modelos:
        try:
            resp = requests.post(
                f"{GEMINI_API_BASE}/{modelo}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=payload,
                timeout=14,
            )
            if resp.status_code == 200:
                cand0 = ((resp.json() or {}).get("candidates") or [{}])[0]
                partes = cand0.get("content", {}).get("parts", [])
                texto = "".join(p.get("text", "") for p in partes if isinstance(p, dict) and not p.get("thought"))
                dados = _extrair_json_resposta(texto)
                if dados and "aprovado" in dados:
                    _MODELO_VENCEDOR_SESSAO = modelo
                    nota = int(_num(dados.get("nota_confluencia"), 0))
                    aprov = bool(dados.get("aprovado")) and nota >= NOTA_MINIMA_IA
                    return AuditoriaIA(
                        aprovado=aprov,
                        nota_confluencia=nota,
                        regime_mercado=str(dados.get("regime_mercado") or "INDEFINIDO"),
                        racional_tecnico=str(dados.get("racional_tecnico") or ""),
                        alerta_risco=str(dados.get("alerta_risco") or ""),
                        motivo_veto=str(dados.get("motivo_veto") or ""),
                        modelo_utilizado=modelo,
                    )
            elif resp.status_code in (404, 429):
                _MODELOS_BLOQUEADOS_SESSAO.add(modelo)
            else:
                _MODELOS_DEGRADADOS_SESSAO.add(modelo)
        except Exception:
            _MODELOS_DEGRADADOS_SESSAO.add(modelo)
    return None


# ==============================================================================
# 6. COMANDOS OFICIAIS (/sugestao e /analise) + FORMATAÇÃO TÉCNICA CONFIÁVEL
# ==============================================================================
def detectar_modalidade_na_mensagem(texto: str) -> str:
    t = (texto or "").lower()
    if re.search(
        r"(?:/position\b|\bposition\s*trade\b|\bpositiontrade\b|\bposition\b|\blongo\s+prazo\b|\bacumular\b|\b1\s*w\b|\bsemanal\b|\bpouca\s+grana\b|\bfracion[áa]rio\b)",
        t,
    ):
        return "POSITION TRADE"
    if re.search(r"\b(?:4\s*h|h4|1\s*d|d1|di[áa]rio|swing\s*trade|swingtrade|\bswing\b)\b", t):
        return "SWING TRADE"
    if re.search(
        r"\b(?:day\s*trade|daytrade|intradi[áa]rio|scalp\w*|mini\s*[íi]ndice|mini\s*d[óo]lar|winfut|wdofut|\bwin\b|\bwdo\b|contrato\w*|5\s*m|5\s*min|m5|15\s*m|15\s*min|m15|30\s*m|30\s*min|m30|1\s*h|60\s*m|h1)\b",
        t,
    ):
        return "DAY TRADE"
    return "SWING TRADE"


def _extrair_timeframe_explicito(texto: str) -> Optional[str]:
    """Retorna o timeframe SOMENTE se o usuário citou explicitamente na mensagem (sem inferir por modalidade)."""
    t = (texto or "").lower()
    for padrao, tf in (
        (r"\b(?:5\s*m(?:in(?:utos?)?)?|m5)\b", "5m"),
        (r"\b(?:15\s*m(?:in(?:utos?)?)?|m15)\b", "15m"),
        (r"\b(?:30\s*m(?:in(?:utos?)?)?|m30)\b", "30m"),
        (r"\b(?:1\s*h(?:ora)?|60\s*m(?:in(?:utos?)?)?|h1)\b", "1h"),
        (r"\b(?:4\s*h(?:oras?)?|h4)\b", "4h"),
        (r"\b(?:1\s*d|di[áa]ri[oa]|d1)\b", "1d"),
        (r"\b(?:1\s*w|semanal|w1)\b", "1w"),
    ):
        if re.search(padrao, t):
            return tf
    return None


def extrair_intervalo_da_mensagem(texto: str) -> str:
    tf_exp = _extrair_timeframe_explicito(texto)
    if tf_exp:
        return tf_exp
    if detectar_modalidade_na_mensagem(texto) == "DAY TRADE":
        return "15m"
    return "1d"


def _avaliar_limitacao_consulta_historica(
    texto: str,
    periodo: Any,
    ativo: Optional[AtivoMonitorado],
    tf_explicito: Optional[str] = None,
    tem_velas_intraday: bool = False,
    fonte_intraday: str = "",
    agora_ts: Optional[float] = None,
) -> str:
    """Detecta pedidos históricos fora da granularidade gratuita disponível e informa com total transparência."""
    t_low = (texto or "").lower()
    now_ts = agora_ts if agora_ts is not None else dt.datetime.now(dt.timezone.utc).timestamp()
    dias_atras = (now_ts - float(periodo.ts_fim)) / 86400.0
    avisos: List[str] = []

    tf_det = tf_explicito or _extrair_timeframe_explicito(t_low)
    pediu_candle_intra = tf_det in ("5m", "15m", "30m", "1h", "4h") or bool(
        re.search(r"\b(?:barra|vela|candle)\s+de\s+\d+\s*(?:m|min|h)\b", t_low)
    )
    if pediu_candle_intra and not tem_velas_intraday:
        tf_lbl = (tf_det or "intradiário").upper()
        limite_dias = 60.0 if tf_det in ("5m", "15m", "30m", None) else 730.0
        if dias_atras > limite_dias:
            avisos.append(
                f"As APIs gratuitas (Yahoo Finance) só mantêm candles de {tf_lbl} da B3/FX dos últimos {int(limite_dias)} dias "
                f"(para datas anteriores a esse limite, a base gratuita é diária 1D — para liberar {tf_lbl} antigo da B3, basta colocar um CSV do Profit/MT5 em data/intraday/)."
            )
        else:
            avisos.append(f"Não houve retorno de velas de {tf_lbl} para a data exata; exibindo o candle diário (1D) do pregão.")

    fonte_eh_csv_futuro = bool(fonte_intraday and "CSV Local" in fonte_intraday)
    pediu_win = bool(re.search(r"\b(?:win|winfut|mini[\s-]*[íi]ndice|[íi]ndice\s+futuro)\b", t_low))
    pediu_wdo = bool(re.search(r"\b(?:wdo|wdofut|mini[\s-]*d[óo]lar|d[óo]lar\s+futuro)\b", t_low))
    if pediu_win and ativo is not None and ativo.simbolo == "IBOV" and not fonte_eh_csv_futuro:
        avisos.append(
            "Para o Mini-Índice (WIN), o bot usa o IBOV à vista (^BVSP) como referência — "
            "não há série histórica gratuita de contratos futuros vencidos (ex.: WING21)."
        )
    elif pediu_wdo and ativo is not None and ativo.simbolo == "USDBRL" and not fonte_eh_csv_futuro:
        avisos.append(
            "Para o Mini-Dólar (WDO), o bot usa o câmbio USDBRL spot como referência — "
            "não há série histórica gratuita de contratos futuros vencidos."
        )

    return " ".join(avisos)


def _formatar_linha_candle_atual(snap: SnapshotIndicadores) -> Tuple[str, str]:
    """Retorna (linha_html, resumo_texto_llm) da análise de Price Action do último candle fechado."""
    if snap.velas_reais and len(snap.velas_reais) >= 2:
        velas_fech, _ = separar_velas_fechadas(snap.velas_reais, intervalo=snap.intervalo)
        base = velas_fech if len(velas_fech) >= 2 else snap.velas_reais
        v_atual = base[-1]
        v_prev = base[-2] if len(base) >= 2 else None
    else:
        v_atual = (0.0, snap.abertura, snap.maxima, snap.minima, snap.preco_atual, snap.volume)
        v_prev = None

    pa = analisar_candle_price_action(v_atual, v_prev)
    var_s = f"{pa.variacao_pct:+.2f}%".replace(".", ",")
    icone = "🟢" if pa.eh_positiva else ("🔴" if pa.eh_negativa else "⚪")
    m, c = snap.moeda, snap.casas_decimais

    linha_html = (
        f"🕯️ <b>Candle ({html.escape(snap.intervalo.upper())}):</b> {icone} <b>{pa.sentido}</b> ({var_s}) · "
        f"<b>{html.escape(pa.padrao_candle)}</b> <i>(Corpo {pa.corpo_pct:.0f}% · Sup {pa.pavio_sup_pct:.0f}% · Inf {pa.pavio_inf_pct:.0f}%)</i>"
    )
    resumo_llm = (
        f"Candle Fechado ({snap.intervalo.upper()}): {pa.sentido} ({pa.variacao_pct:+.2f}%) | "
        f"OHLC Ab {_fmt_preco(pa.abertura, m, c)} / Máx {_fmt_preco(pa.maxima, m, c)} / "
        f"Mín {_fmt_preco(pa.minima, m, c)} / Fech {_fmt_preco(pa.fechamento, m, c)} | "
        f"Geometria: Corpo {pa.corpo_pct:.0f}%, Pavio Sup {pa.pavio_sup_pct:.0f}%, Pavio Inf {pa.pavio_inf_pct:.0f}% | "
        f"Padrão Price Action: {pa.padrao_candle} — {pa.leitura_price_action}"
    )
    return linha_html, resumo_llm


def eh_comando_analise_sem_ativo(texto: str, bot_username: str = "") -> bool:
    if not texto or not REGEX_COMANDO_CHAT.search(texto.strip()):
        return False
    ativo = identificar_ativo_na_pergunta(texto, bot_username=bot_username, eh_resposta_ao_bot=True)
    return ativo is None


def identificar_pedido_recomendacao_ranking(texto: str, bot_username: str = "") -> Optional[Tuple[str, str]]:
    if not texto:
        return None
    t_low = texto.lower().strip()

    eh_cmd_rank = bool(REGEX_COMANDO_RANKING.search(t_low))
    tem_pedido_rec = bool(REGEX_PEDIDO_RECOMENDACAO.search(t_low))
    if not eh_cmd_rank and not tem_pedido_rec:
        return None

    modalidade = detectar_modalidade_na_mensagem(t_low)

    if re.search(r"\b(?:tudo|todos|geral|multi|qualquer\s+mercado)\b", t_low):
        segmento = "TODOS"
    elif re.search(r"\b(?:a[çc][ãa]o|a[çc][õo]es|b3|bolsa|ibov|mini\s*[íi]ndice|\bwin\b|papel|pap[ée]is|barat[oa]s?|fracion[áa]rio)\b", t_low):
        segmento = "B3"
    elif re.search(r"\b(?:cripto|criptomoeda|criptos|moeda|altcoin|binance|long|short|futuros)\b", t_low):
        segmento = "CRIPTO"
    elif re.search(r"\b(?:global|bdr\w*|commodit\w*|forex|c[âa]mbio|mini\s*d[óo]lar|\bwdo\b|big\s*tech\w*|exterior|internacional)\b", t_low):
        segmento = "GLOBAL"
    else:
        segmento = "TODOS"

    return modalidade, segmento


_STOPWORDS_TICKER_PT: Set[str] = {
    "5M", "15M", "30M", "1H", "4H", "1D", "1W", "M5", "M15", "M30", "H1", "H4", "D1", "W1",
    "SWING", "DAY", "DAYTRADE", "POSITION", "TRADE", "ANALISE", "ANALISAR", "SUGESTAO",
    "QUAL", "QUAIS", "COMO", "ONDE", "QUANDO", "PORQUE", "QUEM", "ALGO", "ALGUMA", "ALGUM",
    "MELHOR", "MELHORES", "ACAO", "ACOES", "ATIVO", "ATIVOS", "CRIPTO", "MOEDA", "PAPEL",
    "HOJE", "AGORA", "MAIS", "OUTRO", "OUTRA", "OUTROS", "OUTRAS", "TUDO", "TODOS", "TODAS",
    "BOM", "BOA", "BONS", "BOAS", "OI", "OLA", "OPA", "FALA", "DIZ", "MANDA", "MOSTRA",
    "TENHO", "BANCA", "REAIS", "CONTO", "PILA", "PILAS", "MIL", "COMPRA", "COMPRAR",
    "VENDA", "VENDER", "LONG", "SHORT", "ALTA", "BAIXA", "VALE", "STOP", "ALVO", "RISCO",
    "GRANA", "POUCA", "LOTE", "SIMULAR", "AJUDA", "MENU", "START", "ROBO", "MAGNATA",
    "BARRA", "VELA", "CANDLE", "CANDLES", "POSITIVA", "NEGATIVA",
}


def identificar_ativo_na_pergunta(
    texto: str,
    bot_username: str = "",
    eh_resposta_ao_bot: bool = False,
) -> Optional[AtivoMonitorado]:
    if not texto:
        return None

    texto_sem_bot = re.sub(r"@[A-Za-z0-9_]+", " ", texto)
    if bot_username:
        texto_sem_bot = re.sub(re.escape(bot_username), " ", texto_sem_bot, flags=re.IGNORECASE)

    t_up = texto_sem_bot.upper()
    t_low = texto_sem_bot.lower()
    palavras = t_low.split()
    qtd_palavras = len(palavras)

    eh_comando = bool(REGEX_COMANDO_CHAT.search(texto.lower()))
    mencionou_bot = bool(bot_username and f"@{bot_username.lower()}" in texto.lower()) or bool(REGEX_CHAMADO_ROBO.search(texto.lower()))
    tem_intencao = (
        eh_comando
        or mencionou_bot
        or eh_resposta_ao_bot
        or "?" in texto
        or qtd_palavras <= 8
        or bool(REGEX_INTENCAO_PERGUNTA.search(t_low))
    )

    m_cripto = REGEX_PAR_CRIPTO.search(t_up)
    if m_cripto and tem_intencao:
        simb = m_cripto.group(1)
        for a in (*WATCHLIST_PADRAO, *CARTEIRA_SWING_CRIPTO):
            if a.simbolo == simb:
                return a
        return AtivoMonitorado(simb, "BINANCE", "crypto", "US$", 2, False)

    m_b3 = REGEX_TICKER_B3.search(t_up)
    if m_b3 and tem_intencao:
        simb = m_b3.group(1)
        for a in (*WATCHLIST_PADRAO, *CARTEIRA_SWING_B3, *CARTEIRA_SWING_GLOBAL_MACRO):
            if a.simbolo == simb:
                return a
        return AtivoMonitorado(simb, "BMFBOVESPA", "brazil", "R$", 2, True)

    if tem_intencao:
        for apelido in sorted(ALIASES_ATIVOS_CHAT.keys(), key=len, reverse=True):
            if re.search(r"(?<!\w)" + re.escape(apelido) + r"(?!\w)", t_low):
                return ALIASES_ATIVOS_CHAT[apelido]

    limpo_cmd = REGEX_COMANDO_CHAT.sub("", t_up).strip()
    palavras_limpas = limpo_cmd.split()
    if (eh_comando or (eh_resposta_ao_bot and len(palavras_limpas) <= 2)) and not REGEX_PEDIDO_RECOMENDACAO.search(t_low):
        tokens = [
            tok
            for tok in re.findall(r"[A-Z0-9]{2,10}", limpo_cmd)
            if tok not in _STOPWORDS_TICKER_PT
        ]
        if tokens and len(tokens) <= 2:
            tk = tokens[0]
            if tk.lower() in ALIASES_ATIVOS_CHAT:
                return ALIASES_ATIVOS_CHAT[tk.lower()]
            if not tk.endswith("USDT") and 2 <= len(tk) <= 5 and tk.isalpha() and tk not in _STOPWORDS_TICKER_PT:
                return AtivoMonitorado(f"{tk}USDT", "BINANCE", "crypto", "US$", 2, False)

    return None


def _fmt_preco(valor: float, moeda: str, casas: int) -> str:
    s = f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if (moeda or "").strip().lower() == "pts":
        return f"{s} pts"
    return f"{moeda} {s}"


def _sanitizar_html_telegram(texto: str) -> str:
    if not texto:
        return ""
    s = texto.strip()
    s = re.sub(r"\s*(?:pelo|no|com|via|segundo)?\s*(?:o\s+)?(?:nosso\s+)?(?:motor\s+)?xgboost\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:a\s+intelig[êe]ncia\s+artificial|nosso\s+algoritmo\s+de\s+ia|a\s+nossa\s+ia)\b", "a leitura técnica", s, flags=re.IGNORECASE)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"__(.+?)__", r"<b>\1</b>", s)
    s = re.sub(r"</?code>", "", s, flags=re.IGNORECASE)
    s = re.sub(r"`([^`]+)`", r"<b>\1</b>", s)
    marcadores = {
        "<b>": "[[[B_OPEN]]]",
        "</b>": "[[[B_CLOSE]]]",
        "<i>": "[[[I_OPEN]]]",
        "</i>": "[[[I_CLOSE]]]",
    }
    for tag, mk in marcadores.items():
        s = re.sub(re.escape(tag), mk, s, flags=re.IGNORECASE)
    s = html.escape(s)
    for tag, mk in marcadores.items():
        s = s.replace(mk, tag)
    for tag_name in ("b", "i"):
        abertas = s.count(f"<{tag_name}>")
        fechadas = s.count(f"</{tag_name}>")
        if abertas > fechadas:
            s += f"</{tag_name}>" * (abertas - fechadas)
        elif fechadas > abertas:
            s = f"<{tag_name}>" * (fechadas - abertas) + s
    return s


def escanear_melhores_oportunidades(
    modalidade: str = "SWING TRADE",
    segmento: str = "TODOS",
    top_n: int = 3,
    apenas_compra: bool = False,
    excluir_simbolos: Optional[Set[str]] = None,
) -> List[Tuple[SnapshotIndicadores, PlanoRisco, bool, str]]:
    mod_up = modalidade.upper()
    eh_position = "POSITION" in mod_up
    eh_swing = "SWING" in mod_up or eh_position
    tf = "1d" if eh_swing else "15m"
    mult_atr = ATR_MULTIPLIER_POSITION if eh_position else (ATR_MULTIPLIER_SWING if eh_swing else ATR_MULTIPLIER)
    mod_label = "POSITION TRADE" if eh_position else ("SWING TRADE" if eh_swing else "DAY TRADE")
    ignorados = {s.upper() for s in (excluir_simbolos or set()) if s}

    if segmento == "B3":
        universo: Tuple[AtivoMonitorado, ...] = CARTEIRA_SWING_B3[:12]
    elif segmento == "CRIPTO":
        universo = CARTEIRA_SWING_CRIPTO[:10]
    elif segmento == "GLOBAL":
        universo = CARTEIRA_SWING_GLOBAL_MACRO[:10]
    else:
        universo = (
            *CARTEIRA_SWING_B3[:8],
            *CARTEIRA_SWING_CRIPTO[:6],
            *CARTEIRA_SWING_GLOBAL_MACRO[:5],
        )

    pre_carregar_lote_tradingview(universo, tf)

    simbolos_global_macro = {a.simbolo for a in CARTEIRA_SWING_GLOBAL_MACRO}
    candidatos: List[Tuple[float, float, str, SnapshotIndicadores, PlanoRisco, bool, str]] = []
    vistos_scan: Set[str] = set()
    agora_m = time.monotonic()

    if tf == "1d":
        for simb_r, reg_r in list(_RADAR_PADROES_10A.items()):
            ts_r, _, classe_r, snap_r_orig, plano_r_orig, aprov_r, st_r = reg_r
            if (agora_m - ts_r) > 900.0:
                continue
            if segmento != "TODOS" and classe_r != segmento:
                continue
            if simb_r in ignorados:
                continue
            vistos_scan.add(simb_r)
            snap_r = replace(snap_r_orig, velas_reais=list(snap_r_orig.velas_reais))
            if apenas_compra and plano_r_orig.direcao != "COMPRA":
                continue

            if plano_r_orig.modalidade != mod_label:
                plano_base_r = calcular_gestao_risco(
                    preco_entrada=snap_r.preco_atual,
                    atr=snap_r.atr,
                    direcao=plano_r_orig.direcao,
                    multiplicador_atr=mult_atr,
                    casas_decimais=snap_r.casas_decimais,
                    modalidade=mod_label,
                    moeda=snap_r.moeda,
                    suporte_ref=snap_r.suporte_consolidado_1,
                    resistencia_ref=snap_r.resistencia_consolidada_1,
                )
                est_gt_r = snap_r.quant_10a.estrategia_teoria_jogos if snap_r.quant_10a else ""
                plano_r = resolver_plano_operacional_coerente(snap_r, plano_base_r, est_gt_r, mult_atr, mod_label)
            else:
                plano_r = replace(plano_r_orig)

            ok_op, _ = validar_sanidade_sinal(snap_r, plano_r, q10=snap_r.quant_10a, exigir_vantagem_operacional=True)
            if not ok_op:
                continue
            nota_recalc = _pontuar_setup_quant_10a(snap_r, plano_r, aprov_r)
            ev_val = snap_r.quant_10a.esperanca_matematica_r if snap_r.quant_10a else 0.0
            candidatos.append((nota_recalc, ev_val, classe_r, snap_r, plano_r, aprov_r, st_r))

    for ativo in universo:
        simb_up = ativo.simbolo.upper()
        if simb_up in vistos_scan or simb_up in ignorados:
            continue
        snap = extrair_dados_tradingview(ativo, tf, enriquecer_mtf=False)
        if not snap:
            continue
        aprovado_pre, _ = pre_filtrar_confluencia_quant(snap)
        direcao, status_vies = diagnosticar_direcao_sob_demanda(snap)
        if apenas_compra and direcao != "COMPRA":
            continue

        plano_base = calcular_gestao_risco(
            preco_entrada=snap.preco_atual,
            atr=snap.atr,
            direcao=direcao,
            multiplicador_atr=mult_atr,
            casas_decimais=snap.casas_decimais,
            modalidade=mod_label,
            moeda=snap.moeda,
            suporte_ref=snap.suporte_consolidado_1,
            resistencia_ref=snap.resistencia_consolidada_1,
        )
        q10 = analisar_padrao_10_anos(ativo, snap, plano_base)
        plano = resolver_plano_operacional_coerente(
            snap=snap,
            plano_base=plano_base,
            estrategia_gt=q10.estrategia_teoria_jogos,
            multiplicador_atr=mult_atr,
            modalidade=mod_label,
        )

        if ativo.simbolo in simbolos_global_macro:
            classe_ativo = "GLOBAL"
        elif ativo.screener == "crypto":
            classe_ativo = "CRIPTO"
        else:
            classe_ativo = "B3"

        status_final = "GATILHO CONFIRMADO" if aprovado_pre else status_vies
        nota_rank = _pontuar_setup_quant_10a(snap, plano, aprovado_pre)

        if tf == "1d" and mod_label == "SWING TRADE":
            ok_base, _ = validar_sanidade_sinal(snap, plano, q10=q10, exigir_vantagem_operacional=False)
            if ok_base:
                _RADAR_PADROES_10A[simb_up] = (
                    agora_m,
                    nota_rank,
                    classe_ativo,
                    replace(snap, velas_reais=list(snap.velas_reais)),
                    replace(plano),
                    aprovado_pre,
                    status_final,
                )

        ok_operacional, _ = validar_sanidade_sinal(snap, plano, q10=q10, exigir_vantagem_operacional=True)
        if not ok_operacional:
            continue

        candidatos.append(
            (nota_rank, q10.esperanca_matematica_r, classe_ativo, snap, plano, aprovado_pre, status_final)
        )

    candidatos.sort(key=lambda x: (x[0], x[1]), reverse=True)

    finais = candidatos[: max(top_n, 3)]
    if segmento == "TODOS" and top_n >= 3 and len(candidatos) >= 3:
        selecionados: List[Tuple[float, float, str, SnapshotIndicadores, PlanoRisco, bool, str]] = []
        simbolos_ja: Set[str] = set()
        for classe_alvo in ("B3", "CRIPTO", "GLOBAL"):
            for cand in candidatos:
                if cand[2] == classe_alvo and cand[3].simbolo not in simbolos_ja:
                    selecionados.append(cand)
                    simbolos_ja.add(cand[3].simbolo)
                    break
        for cand in candidatos:
            if len(selecionados) >= top_n:
                break
            if cand[3].simbolo not in simbolos_ja:
                selecionados.append(cand)
                simbolos_ja.add(cand[3].simbolo)
        selecionados.sort(key=lambda x: (x[0], x[1]), reverse=True)
        finais = selecionados[:top_n]

    return [(s, p, ap, st) for _, _, _, s, p, ap, st in finais[:top_n]]


def _resposta_conversa_completa(texto: str, finish_reason: str = "") -> bool:
    if not texto or len(texto.strip()) < 75:
        return False
    if (finish_reason or "").upper() == "MAX_TOKENS":
        return False
    sem_tags = re.sub(r"<[^>]+>", "", texto).strip()
    if not sem_tags:
        return False
    return sem_tags[-1] in (".", "?", "!", ")", '"', "'")


def formatar_painel_recomendacoes_html(
    modalidade: str,
    segmento: str,
    oportunidades: List[Tuple[SnapshotIndicadores, PlanoRisco, bool, str]],
    nome_usuario: str = "",
) -> str:
    if not oportunidades:
        return (
            "🛡️ <b>Filtro Quantitativo de Proteção Ativo</b>\n"
            "Nenhum ativo do segmento apresenta <b>Esperança Matemática líquida positiva (EV &gt; 0)</b> "
            "e geometria Risco/Retorno limpa neste momento.\n"
            "Preservar capital fora de setups sem vantagem estatística é posição. Use <b>/analise TICKER</b> para inspecionar um ativo específico."
        )

    snap1, plano1, _, _ = oportunidades[0]
    m, c = snap1.moeda, snap1.casas_decimais
    q1 = snap1.quant_10a or ResultadoQuant10Anos(payoff_risco_retorno=plano1.rr_alvo_1)
    eh_compra1 = plano1.direcao == "COMPRA"

    f618 = _fmt_preco(snap1.fib_618, m, c)
    alvo_1_str = _fmt_preco(plano1.alvo_1, m, c)
    alvo_2_str = _fmt_preco(plano1.alvo_2, m, c)
    ev_str = f"{q1.esperanca_matematica_r:+.2f}R".replace(".", ",")
    rr_str = f"1 : {plano1.rr_alvo_1:.1f}".replace(".", ",")
    wr_str = f"{q1.win_rate_pct:.1f}%".replace(".", ",")
    kelly_txt = f" · Banca ótima: {q1.kelly_seguro_pct:.1f}%".replace(".", ",") if q1.kelly_seguro_pct > 0 else ""
    unid_curta = "a" if q1.unidade_tempo_backtest == "anos" else "d"
    op_tag = "COMPRA" if eh_compra1 else "VENDA/SHORT"

    if "Estratégia Dominante" in q1.estrategia_teoria_jogos:
        entrada_txt = f"<b>{_fmt_preco(plano1.entrada, m, c)}</b> ({op_tag} · Fib 61.8%: {f618})"
    elif eh_compra1:
        entrada_txt = f"Pullback Comprador em <b>{_fmt_preco(plano1.entrada, m, c)}</b> (Sup: <b>{_fmt_preco(snap1.suporte_consolidado_1, m, c)}</b>)"
    else:
        entrada_txt = f"Pullback Vendedor em <b>{_fmt_preco(plano1.entrada, m, c)}</b> (Res: <b>{_fmt_preco(snap1.resistencia_consolidada_1, m, c)}</b>)"

    eh_intra1 = (snap1.intervalo or "1d").strip().lower() in ("5m", "15m", "30m", "1h")
    rotulo_macro1 = "Fluxo Intraday" if eh_intra1 else "Macro"
    bloco_macro1 = f"\n🌐 <b>{rotulo_macro1}:</b> {html.escape(q1.linha_macro_atual)}" if q1.linha_macro_atual else ""
    ic_txt1 = (
        f" <i>(±{q1.margem_erro_wr_95_pct:.0f}%)</i>"
        if (0 < q1.ocorrencias_similares < 120 and q1.margem_erro_wr_95_pct > 0)
        else ""
    )
    decisao_limpa1 = html.escape(q1.estrategia_teoria_jogos.replace("Estratégia Dominante", "Vantagem Estatística"))
    bloco = (
        f"🏆 <b>Melhor Padrão · {html.escape(plano1.modalidade)} ({op_tag})</b>\n"
        f"📊 <b>{html.escape(snap1.simbolo)} ({html.escape(snap1.intervalo.upper())})</b> — <b>{_fmt_preco(snap1.preco_atual, m, c)}</b> ({snap1.variacao_pct:+.2f}%)\n"
        f"🎯 <b>Decisão Quant:</b> {decisao_limpa1}{bloco_macro1}\n\n"
        f"🧬 <b>Padrão ({q1.anos_analisados:.1f}{unid_curta}):</b> {html.escape(q1.nome_padrao)} ({q1.ocorrencias_similares}x · Acerto <b>{wr_str}</b>{ic_txt1})\n"
        f"📈 <b>Esperança Mat.:</b> <b>{ev_str}/trade</b> · <b>Risco/Retorno:</b> <b>{rr_str}</b>{kelly_txt}\n\n"
        f"🎯 <b>Entrada:</b> {entrada_txt}\n"
        f"🛑 <b>Stop:</b> <b>{_fmt_preco(plano1.stop_loss, m, c)}</b> <i>(-{plano1.risco_percentual:.1f}%)</i> · 🚀 <b>Alvos:</b> <b>{alvo_1_str}</b> / <b>{alvo_2_str}</b>"
    )

    extras: List[str] = []
    for s_ex, p_ex, _, _ in oportunidades[1:3]:
        q_ex = s_ex.quant_10a
        ev_ex = f"{q_ex.esperanca_matematica_r:+.2f}R".replace(".", ",") if q_ex else ""
        ic = "🟢" if (q_ex and "Estratégia Dominante" in q_ex.estrategia_teoria_jogos) else "🟡"
        extras.append(f"{ic} <b>{html.escape(s_ex.simbolo)}</b> (EV {ev_ex} · RR 1:{p_ex.rr_alvo_1:.1f})")

    if extras:
        bloco += "\n\n🔎 <b>Radar 10a:</b> " + " | ".join(extras)
    return bloco


def formatar_resposta_analise_chat_html(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    auditoria: AuditoriaIA,
    status_vies: str,
    nome_usuario: str = "",
) -> str:
    """Formata /analise ATIVO de forma curta, direta e institucional com Leitura de Candle (Price Action),
    Backtest de 10 Anos, Esperança Matemática (EV), Decisão Quant e Risco/Retorno 100% fiéis ao gráfico PNG.
    """
    m, c = snap.moeda, snap.casas_decimais
    q = snap.quant_10a or ResultadoQuant10Anos(payoff_risco_retorno=plano.rr_alvo_1)
    eh_compra = plano.direcao == "COMPRA"

    sup_1 = _fmt_preco(snap.suporte_consolidado_1, m, c)
    res_1 = _fmt_preco(snap.resistencia_consolidada_1, m, c)
    f618 = _fmt_preco(snap.fib_618, m, c)
    alvo_1_str = _fmt_preco(plano.alvo_1, m, c)
    alvo_2_str = _fmt_preco(plano.alvo_2, m, c)
    extra_wdo = f" <i>({snap.preco_atual * 1000:,.0f} pts WDO)</i>".replace(",", ".") if snap.simbolo == "USDBRL" else ""

    ev_str = f"{q.esperanca_matematica_r:+.2f}R".replace(".", ",")
    rr_str = f"1 : {plano.rr_alvo_1:.1f}".replace(".", ",")
    wr_str = f"{q.win_rate_pct:.1f}%".replace(".", ",")
    kelly_txt = f" (Risco ótimo: {q.kelly_seguro_pct:.1f}%)" if q.kelly_seguro_pct > 0 else ""
    op_label = "COMPRA" if eh_compra else "VENDA/SHORT"
    periodo_lbl = f"{q.anos_analisados:.0f} dias" if q.unidade_tempo_backtest == "dias" else f"{q.anos_analisados:.1f} anos"

    eh_intra_card = (snap.intervalo or "1d").strip().lower() in ("5m", "15m", "30m", "1h")
    rotulo_macro_card = "Fluxo Intraday" if eh_intra_card else "Macro"
    linhas_macro_mem = ""
    if q.linha_macro_atual:
        linhas_macro_mem += f"🌐 <b>{rotulo_macro_card}:</b> {html.escape(q.linha_macro_atual)}\n"
    if q.linha_memoria_10a:
        rotulo_mem = "Regime" if q.unidade_tempo_backtest == "dias" else "Memória 10a"
        linhas_macro_mem += f"🕰️ <b>{rotulo_mem}:</b> {html.escape(q.linha_memoria_10a)}\n"

    linha_candle_html, _ = _formatar_linha_candle_atual(snap)

    ic_txt = (
        f" <i>(±{q.margem_erro_wr_95_pct:.0f}%)</i>"
        if (0 < q.ocorrencias_similares < 120 and q.margem_erro_wr_95_pct > 0)
        else ""
    )
    decisao_limpa = html.escape(q.estrategia_teoria_jogos.replace("Estratégia Dominante", "Vantagem Estatística"))

    if "FICAR DE FORA" in q.estrategia_teoria_jogos:
        estreito_sr, _, pct_sr = _canal_sr_estreito_demais(snap)
        if estreito_sr:
            pct_sr_str = f"{pct_sr:.2f}%".replace(".", ",")
            instrucao_espera = (
                f"Sem entrada operacional agora — canal estreito (<b>{sup_1}</b> a <b>{res_1}</b>, {pct_sr_str}) "
                f"sem amplitude líquida p/ stop e custos; aguardar rompimento fora da congestão."
            )
        else:
            zona_espera = f"Suporte <b>{sup_1}</b>" if eh_compra else f"Resistência <b>{res_1}</b>"
            instrucao_espera = f"Sem entrada operacional agora — aguardar gatilho com vantagem estatística em {zona_espera}."

        return (
            f"📊 <b>{html.escape(snap.simbolo)} ({html.escape(snap.intervalo.upper())})</b> — <b>{_fmt_preco(snap.preco_atual, m, c)}</b>{extra_wdo} ({snap.variacao_pct:+.2f}%)\n"
            f"🎯 <b>Decisão Quant:</b> {decisao_limpa}\n"
            f"{linha_candle_html}\n\n"
            f"🧬 <b>Padrão ({periodo_lbl}):</b> {html.escape(q.nome_padrao)} ({q.ocorrencias_similares}x · Acerto <b>{wr_str}</b>{ic_txt})\n"
            f"📈 <b>Esperança Matemática:</b> <b>{ev_str}/trade</b> (líquida de custos)\n"
            f"{linhas_macro_mem}"
            f"⚖️ <b>Estrutura S/R:</b> Sup <b>{sup_1}</b> · Fib 61.8% <b>{f618}</b> · Res <b>{res_1}</b>\n\n"
            f"🛡️ <b>Decisão:</b> {instrucao_espera}"
        )

    if "Estratégia Dominante" in q.estrategia_teoria_jogos:
        entrada_linha = f"<b>{_fmt_preco(plano.entrada, m, c)}</b> ({op_label} · Fib 61.8%: <b>{f618}</b>)"
    elif eh_compra:
        entrada_linha = f"Pullback Comprador em <b>{_fmt_preco(plano.entrada, m, c)}</b> (Defesa Sup: <b>{sup_1}</b>)"
    else:
        entrada_linha = f"Pullback Vendedor em <b>{_fmt_preco(plano.entrada, m, c)}</b> (Teto Res: <b>{res_1}</b>)"

    return (
        f"📊 <b>{html.escape(snap.simbolo)} ({html.escape(snap.intervalo.upper())})</b> — <b>{_fmt_preco(snap.preco_atual, m, c)}</b>{extra_wdo} ({snap.variacao_pct:+.2f}%)\n"
        f"🎯 <b>Decisão Quant:</b> {decisao_limpa}\n"
        f"{linha_candle_html}\n\n"
        f"🧬 <b>Padrão ({periodo_lbl}):</b> {html.escape(q.nome_padrao)} ({q.ocorrencias_similares}x · Acerto <b>{wr_str}</b>{ic_txt})\n"
        f"📈 <b>Esperança Matemática:</b> <b>{ev_str}/trade</b>\n"
        f"⚖️ <b>Risco/Retorno:</b> <b>{rr_str}</b>{kelly_txt}\n"
        f"{linhas_macro_mem}\n"
        f"🎯 <b>Entrada ({op_label}):</b> {entrada_linha}\n"
        f"🛑 <b>Stop:</b> <b>{_fmt_preco(plano.stop_loss, m, c)}</b> <i>(-{plano.risco_percentual:.1f}%)</i>\n"
        f"🚀 <b>Alvo 1:</b> <b>{alvo_1_str}</b> · <b>Alvo 2:</b> <b>{alvo_2_str}</b>"
    )


def conversar_como_trader_humano_gemini(
    pergunta_usuario: str,
    nome_usuario: str,
    contexto_dados_mercado: str,
    historico_mensagens_recentes: List[Dict[str, str]],
    api_key: str = GEMINI_API_KEY,
) -> Optional[str]:
    global _MODELO_VENCEDOR_SESSAO
    if not api_key:
        return None
    modelos = descobrir_modelos_gemini_gratuitos(api_key)
    if not modelos:
        return None

    system_instruction = (
        "Você é o Estrategista-Chefe Quantitativo e Macroeconômico do grupo 'Os Magnatas da B3', especialista em Price Action "
        "(análise de candles: corpo, pavios, engolfo, martelo, doji, barra de força), Fibonacci, Suportes/Resistências, Ciclos Monetários "
        "(Selic/IPCA, Fed/Treasuries, VIX) e Gestão de Risco para Ações B3, Mini-Índice (WIN), Mini-Dólar (WDO), Cripto (Long/Short) e Ouro.\n"
        "REGRAS OBRIGATÓRIAS E INVIOLÁVEIS:\n"
        "1. FIDELIDADE NUMÉRICA E GEOMÉTRICA 100%: Use EXATAMENTE os preços de Cotação, Candle Fechado (OHLC), Entrada Oficial, Stop Técnico, Alvo 1 Oficial, Alvo 2 Oficial, Suporte, Resistência e Fibonacci do contexto. Em COMPRA/LONG: Stop < Entrada < Alvos. Em VENDA/SHORT: Alvos < Entrada < Stop (jamais chame Resistência de Alvo em operação Short!).\n"
        "2. SUBORDINAÇÃO À TEORIA DOS JOGOS E EV: Se a Decisão Teoria dos Jogos for 'FICAR DE FORA', diga explicitamente 'SEM ENTRADA AGORA — PROTEGER CAPITAL' e cite o nível exato de Suporte/Resistência para aguardar. Nunca recomende entrada contra EV <= 0.\n"
        "3. GROUNDING MACROECONÔMICO E PRICE ACTION (ZERO ALUCINAÇÃO): Quando o usuário perguntar sobre candles/barras/velas, destaque o sentido (positiva/negativa), corpo/pavios e o padrão de Price Action fornecido. É PROIBIDO inventar taxas, notícias, datas ou valores ausentes no bloco de dados.\n"
        "4. ZERO TEXTÃO (MÁXIMO 450 A 780 CARACTERES): Direto, denso e profissional. Use apenas tags HTML <b> e <i> (sem <code> ou Markdown). Proibido mencionar IA, XGBoost, Gemini ou robô. Termine com 1 pergunta objetiva."
    )

    bloco_hist = ""
    if historico_mensagens_recentes:
        linhas_h = [f"- {m.get('autor', 'Trader')}: {m.get('texto', '')}" for m in historico_mensagens_recentes[-4:]]
        bloco_hist = "HISTÓRICO RECENTE:\n" + "\n".join(linhas_h) + "\n\n"

    user_prompt = (
        f"{bloco_hist}"
        f"DADOS REAIS DO GRÁFICO ANEXO:\n{contexto_dados_mercado}\n\n"
        f"PEDIDO DE {nome_usuario or 'Trader'}: \"{pergunta_usuario}\"\n\n"
        "Responda em português com no máximo 750 caracteres, citando exatamente os candles e níveis do gráfico anexo:"
    )

    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200},
    }

    for modelo in modelos:
        try:
            resp = requests.post(
                f"{GEMINI_API_BASE}/{modelo}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=payload,
                timeout=15,
            )
            if resp.status_code == 200:
                cand0 = ((resp.json() or {}).get("candidates") or [{}])[0]
                finish_reason = str(cand0.get("finishReason") or "")
                partes = cand0.get("content", {}).get("parts", [])
                texto = "".join(p.get("text", "") for p in partes if isinstance(p, dict) and not p.get("thought"))
                texto_limpo = _sanitizar_html_telegram(texto)
                if _resposta_conversa_completa(texto_limpo, finish_reason):
                    _MODELO_VENCEDOR_SESSAO = modelo
                    return texto_limpo
                _MODELOS_DEGRADADOS_SESSAO.add(modelo)
            elif resp.status_code in (404, 429):
                _MODELOS_BLOQUEADOS_SESSAO.add(modelo)
            else:
                _MODELOS_DEGRADADOS_SESSAO.add(modelo)
        except Exception:
            _MODELOS_DEGRADADOS_SESSAO.add(modelo)
    return None


def _coletar_drivers_cross_asset_resumo(simbolo: str = "", screener: str = "", permitir_rede: bool = True) -> str:
    if not permitir_rede:
        return ""
    pares_consulta: List[Tuple[str, str, str, int]] = [
        ("Dólar", "BRL=X", "R$", 2),
        ("DXY", "DX-Y.NYB", "", 1),
        ("Brent", "BZ=F", "US$", 2),
        ("S&P Fut", "ES=F", "", 0),
        ("Ibovespa", "^BVSP", "", 0),
        ("Ouro", "GC=F", "US$", 0),
    ]
    sim_up = (simbolo or "").upper().strip()
    if sim_up in _MAPA_ADR_B3:
        adr_s = _MAPA_ADR_B3[sim_up]
        pares_consulta.insert(0, (f"ADR {adr_s}", adr_s, "US$", 2))
    elif (screener or "").lower() == "crypto" and sim_up != "BTCUSDT":
        pares_consulta.insert(0, ("Bitcoin", "BTC-USD", "US$", 0))

    itens: List[str] = []
    for nome_d, yf_s, pref_m, dec_d in pares_consulta:
        cot = _obter_cotacao_driver_rapida(yf_s)
        if not cot:
            continue
        preco_d, var_d = cot
        if pref_m:
            txt_p = f"{pref_m} {preco_d:.{dec_d}f}"
        else:
            txt_p = f"{preco_d:.{dec_d}f}"
        itens.append(f"{nome_d} {txt_p} ({var_d:+.1f}%)".replace(".", ","))
        if len(itens) >= 5:
            break
    return " · ".join(itens)


def gerar_explicacao_causal_deterministica(snap: SnapshotIndicadores, plano: PlanoRisco) -> str:
    verbo = "sobe" if snap.variacao_pct >= 0.15 else ("cai" if snap.variacao_pct <= -0.15 else "opera estável")
    pos_sma = "acima da SMA200" if snap.preco_atual >= snap.sma_200 else "abaixo da SMA200"
    drivers = _coletar_drivers_cross_asset_resumo(snap.simbolo, snap.screener)
    base = (
        f"<b>Drivers do Movimento:</b> {html.escape(snap.simbolo)} {verbo} (<b>{snap.variacao_pct:+.2f}%</b>), "
        f"{pos_sma} com RSI {snap.rsi:.0f} e ADX {snap.adx:.0f}."
    ).replace(".", ",")
    if drivers:
        base += f" Fluxo correlato: {html.escape(drivers)}."
    return base


def montar_panorama_macro_mercado_ao_vivo(permitir_rede: bool = True) -> Tuple[str, str]:
    try:
        painel = carregar_painel_macro_10_anos(forcar_atualizacao=False)
        est = obter_estado_macro_asof(painel)
    except Exception:
        painel = None
        est = None

    drivers = _coletar_drivers_cross_asset_resumo(permitir_rede=permitir_rede)
    if est is None:
        txt_fb = f"🌐 <b>Fluxo de Mercado Hoje:</b> {html.escape(drivers or 'Dados macro temporariamente indisponíveis.')}"
        return txt_fb, txt_fb

    alerta_cal = (
        f"\n⚠️ <b>Calendário Monetário:</b> {html.escape(est.proximo_evento_monetario)} em {est.horas_ate_evento:.0f}h"
        if est.alerta_risco_evento
        else ""
    )
    ctx_llm = (
        f"PANORAMA MACRO ATUAL: Brasil -> Selic {est.selic_meta_aa:.2f}% a.a. ({est.ciclo_monetario_br}), "
        f"IPCA 12m {est.ipca_12m_aa:.2f}%, Juro Real Fisher {est.juro_real_br_aa:+.2f}% | "
        f"EUA/Global -> Fed Funds {est.fed_funds_aa:.2f}%, US10Y {est.us10y_aa:.2f}%, US2Y {est.us2y_aa:.2f}% "
        f"(Curva 10Y-2Y {est.curva_us_10y2y:+.2f}pp), Diferencial Brasil-EUA {est.diff_juros_br_us:+.2f}pp, "
        f"VIX {est.vix_nivel:.1f} ({est.regime_liquidez_global}). "
        f"COTAÇÕES CROSS-ASSET DO DIA: {drivers or 'N/D'}."
    )
    card_html = (
        f"🌐 <b>Panorama Macro &amp; Fluxo de Mercado</b>\n\n"
        f"🇧🇷 <b>Brasil:</b> Selic <b>{est.selic_meta_aa:.2f}%</b> · IPCA 12m <b>{est.ipca_12m_aa:.1f}%</b> · "
        f"Juro Real Fisher <b>{est.juro_real_br_aa:+.2f}%</b> ({html.escape(est.ciclo_monetario_br)})\n"
        f"🇺🇸 <b>EUA &amp; Liquidez:</b> Fed <b>{est.fed_funds_aa:.2f}%</b> · US10Y <b>{est.us10y_aa:.2f}%</b> "
        f"(Curva {est.curva_us_10y2y:+.2f}pp) · VIX <b>{est.vix_nivel:.1f}</b> ({html.escape(est.regime_liquidez_global.split()[0])})"
    ).replace(".", ",")
    if drivers:
        card_html += f"\n📊 <b>Drivers Hoje:</b> {html.escape(drivers)}"
    card_html += alerta_cal
    return ctx_llm, card_html


def responder_consulta_historica_ou_macro_gemini(
    pergunta_usuario: str,
    nome_usuario: str,
    contexto_factual: str,
    historico_mensagens_recentes: List[Dict[str, str]],
    api_key: str = GEMINI_API_KEY,
) -> Optional[str]:
    """Responde dúvidas explicativas, consultas de candles passados e dados macro com 100% de grounding factual."""
    global _MODELO_VENCEDOR_SESSAO
    if not api_key or not contexto_factual:
        return None
    modelos = descobrir_modelos_gemini_gratuitos(api_key)
    if not modelos:
        return None

    system_instruction = (
        "Você é o Estrategista-Chefe Quantitativo, Analista de Price Action e Macroeconomista do grupo 'Os Magnatas da B3'.\n"
        "REGRAS INVIOLÁVEIS:\n"
        "1. GROUNDING 100% ESTRITO: Responda usando EXCLUSIVAMENTE os candles (OHLC, corpo, pavios, padrão de Price Action), "
        "cotações históricas (de tela e ajustadas por proventos), variações percentuais, taxas (Selic, IPCA, Juro Real Fisher, Fed Funds, US10Y, VIX, DXY, Brent, ADRs) e eventos presentes "
        "no bloco FATOS VERIFICADOS. É PROIBIDO inventar números, datas ou manchetes externas.\n"
        "2. TRANSPARÊNCIA SOBRE LIMITAÇÕES: Se houver o campo LIMITACAO_DADOS nos fatos verificados, informe essa limitação logo na primeira frase "
        "(jamais responda com um dado diário ou mensal fingindo ser uma barra de 15 minutos) e, logo em seguida, entregue a análise completa do candle disponível.\n"
        "3. ANÁLISE DE CANDLE DIRETA: Se o usuário perguntou se uma barra/vela foi positiva ou negativa, responda objetivamente POSITIVA ou NEGATIVA com Abertura, Fechamento, Máxima, Mínima e o padrão de Price Action.\n"
        "4. FORMATO CURTO (280 A 820 CARACTERES): Direto, denso e institucional. Use apenas tags HTML <b> e <i> (sem Markdown ou <code>). "
        "Nunca cite IA, Gemini ou algoritmo."
    )
    bloco_hist = ""
    if historico_mensagens_recentes:
        linhas_h = [f"- {m.get('autor', 'Trader')}: {m.get('texto', '')}" for m in historico_mensagens_recentes[-3:]]
        bloco_hist = "CONTEXTO DA CONVERSA:\n" + "\n".join(linhas_h) + "\n\n"

    user_prompt = (
        f"{bloco_hist}"
        f"FATOS VERIFICADOS (CANDLES REAIS & SÉRIES OFICIAIS 10 ANOS):\n{contexto_factual}\n\n"
        f"PERGUNTA DE {nome_usuario or 'Trader'}: \"{pergunta_usuario}\"\n\n"
        "Responda diretamente à pergunta em português (máximo 800 caracteres) com base nos fatos acima:"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 1000},
    }

    for modelo in modelos:
        try:
            resp = requests.post(
                f"{GEMINI_API_BASE}/{modelo}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=payload,
                timeout=15,
            )
            if resp.status_code == 200:
                cand0 = ((resp.json() or {}).get("candidates") or [{}])[0]
                finish_reason = str(cand0.get("finishReason") or "")
                partes = cand0.get("content", {}).get("parts", [])
                texto = "".join(p.get("text", "") for p in partes if isinstance(p, dict) and not p.get("thought"))
                texto_limpo = _sanitizar_html_telegram(texto)
                sem_tags = re.sub(r"<[^>]+>", "", texto_limpo).strip()
                if len(sem_tags) >= 50 and finish_reason.upper() != "MAX_TOKENS" and sem_tags[-1] in (".", "?", "!", ")", "%"):
                    _MODELO_VENCEDOR_SESSAO = modelo
                    return texto_limpo
                _MODELOS_DEGRADADOS_SESSAO.add(modelo)
            elif resp.status_code in (404, 429):
                _MODELOS_BLOQUEADOS_SESSAO.add(modelo)
            else:
                _MODELOS_DEGRADADOS_SESSAO.add(modelo)
        except Exception:
            _MODELOS_DEGRADADOS_SESSAO.add(modelo)
    return None


# ==============================================================================
# 7. HISTÓRICO COM AUTO-SYNC DE BOT_ID (EVITA TRAVAR AO TROCAR TOKEN DO BOT!)
# ==============================================================================
def formatar_mensagem_sinal_html(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    auditoria: AuditoriaIA,
) -> str:
    eh_compra = plano.direcao == "COMPRA"
    m, c = snap.moeda, snap.casas_decimais
    ref_sr_lbl = "Suporte" if eh_compra else "Resistência"
    ref_sr_val = _fmt_preco(snap.suporte_consolidado_1 if eh_compra else snap.resistencia_consolidada_1, m, c)
    alvo_1_str = _fmt_preco(plano.alvo_1, m, c)
    alvo_2_str = _fmt_preco(plano.alvo_2, m, c)
    f618 = _fmt_preco(snap.fib_618, m, c)
    op_label = "COMPRA / LONG" if eh_compra else "VENDA / SHORT"
    icone = "🟢" if eh_compra else "🔴"
    racional_limpo = html.escape(re.sub(r"[*_`#]+", "", auditoria.racional_tecnico))

    return (
        f"{icone} <b>{html.escape(snap.simbolo)} ({html.escape(snap.intervalo.upper())}) · {op_label}</b>\n\n"
        f"{racional_limpo}\n\n"
        f"📐 <b>Fibonacci 61.8%:</b> <b>{f618}</b> · <b>{ref_sr_lbl}:</b> <b>{ref_sr_val}</b>\n"
        f"🎯 <b>Entrada:</b> <b>{_fmt_preco(plano.entrada, m, c)}</b> · <b>Stop:</b> <b>{_fmt_preco(plano.stop_loss, m, c)}</b> <i>(-{plano.risco_percentual:.1f}%)</i>\n"
        f"🚀 <b>Alvo 1 (Break-Even 0x0):</b> <b>{alvo_1_str}</b> · <b>Alvo 2:</b> <b>{alvo_2_str}</b>\n\n"
        f"<i>Use /analise {html.escape(snap.simbolo)} para atualizar ou simular lote.</i>"
    )


def _extrair_bot_id_do_token(token: str = TELEGRAM_BOT_TOKEN) -> str:
    if not token or ":" not in token:
        return ""
    return token.split(":", 1)[0].strip()


def carregar_historico(caminho: Path = HISTORICO_PATH, token: str = TELEGRAM_BOT_TOKEN) -> Dict[str, Any]:
    bot_id_atual = _extrair_bot_id_do_token(token)
    if caminho.exists():
        try:
            dados = json.loads(caminho.read_text(encoding="utf-8"))
            if isinstance(dados, dict):
                dados.setdefault("sinais", [])
                dados.setdefault("ultimo_update_id", 0)
                dados.setdefault("conversas_chat", {})
                bot_id_salvo = str(dados.get("bot_id") or "").strip()
                if bot_id_atual and bot_id_salvo != bot_id_atual:
                    logger.info(
                        "🔄 Troca de Bot detectada (bot_id salvo='%s' -> novo='%s'). Resetando ultimo_update_id (%s -> 0)!",
                        bot_id_salvo or "nenhum",
                        bot_id_atual,
                        dados.get("ultimo_update_id"),
                    )
                    dados["bot_id"] = bot_id_atual
                    dados["ultimo_update_id"] = 0
                    dados["conversas_chat"] = {}
                return dados
        except Exception as exc:
            logger.warning("Erro ao ler %s: %s", caminho, exc)
    return {"bot_id": bot_id_atual, "sinais": [], "ultimo_update_id": 0, "conversas_chat": {}}


def salvar_historico(dados: Dict[str, Any], caminho: Path = HISTORICO_PATH, token: str = TELEGRAM_BOT_TOKEN) -> None:
    agora_ts = dt.datetime.now(dt.timezone.utc).timestamp()
    bot_id_atual = _extrair_bot_id_do_token(token) or str(dados.get("bot_id") or "")
    sinais_limpos = [
        s for s in dados.get("sinais", [])
        if isinstance(s, dict) and (agora_ts - float(s.get("ts", 0))) <= 72 * 3600
    ][-400:]
    conversas_raw = dados.get("conversas_chat")
    conversas_limpas: Dict[str, Any] = {}
    if isinstance(conversas_raw, dict):
        for cid, info_c in list(conversas_raw.items())[-30:]:
            if isinstance(info_c, dict) and (agora_ts - float(info_c.get("ultimo_ts", 0))) <= 24 * 3600:
                conversas_limpas[str(cid)] = {
                    "ultimo_ts": float(info_c.get("ultimo_ts", 0)),
                    "ultimo_simbolo": str(info_c.get("ultimo_simbolo") or ""),
                    "aguardando_ativo_usuarios": dict(info_c.get("aguardando_ativo_usuarios") or {}),
                    "mensagens": list(info_c.get("mensagens") or [])[-8:],
                }
    payload = {
        "atualizado_em": dt.datetime.now(TZ_BRT).isoformat(),
        "bot_id": bot_id_atual,
        "ultimo_update_id": int(dados.get("ultimo_update_id") or 0),
        "sinais": sinais_limpos,
        "conversas_chat": conversas_limpas,
    }
    tmp = caminho.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, caminho)


def sinal_em_cooldown(
    simbolo: str,
    direcao: str,
    intervalo: str,
    historico: Dict[str, Any],
    agora_ts: Optional[float] = None,
) -> bool:
    ts_atual = agora_ts if agora_ts is not None else dt.datetime.now(dt.timezone.utc).timestamp()
    chave = f"{simbolo.upper()}::{direcao.upper()}::{intervalo.lower()}"
    for reg in reversed(historico.get("sinais", [])):
        if reg.get("chave") == chave:
            decorrido_min = (ts_atual - float(reg.get("ts", 0))) / 60.0
            if 0 <= decorrido_min < COOLDOWN_SINAL_MINUTOS:
                return True
    return False


def registrar_sinal_historico(
    historico: Dict[str, Any],
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    auditoria: AuditoriaIA,
) -> None:
    chave = f"{snap.simbolo.upper()}::{plano.direcao.upper()}::{snap.intervalo.lower()}"
    historico.setdefault("sinais", []).append(
        {
            "chave": chave,
            "simbolo": snap.simbolo,
            "direcao": plano.direcao,
            "intervalo": snap.intervalo,
            "modalidade": plano.modalidade,
            "entrada": plano.entrada,
            "stop_loss": plano.stop_loss,
            "alvo_1": plano.alvo_1,
            "alvo_2": plano.alvo_2,
            "alvo_3": plano.alvo_3,
            "gatilho_breakeven": plano.gatilho_breakeven,
            "score_quant": snap.score_quant_local,
            "nota_ia": auditoria.nota_confluencia,
            "ts": dt.datetime.now(dt.timezone.utc).timestamp(),
        }
    )


def enviar_telegram_html(
    texto_html: str,
    token: str = TELEGRAM_BOT_TOKEN,
    chat_id: str = TELEGRAM_CHAT_ID,
    reply_to_message_id: Optional[int] = None,
    reply_markup: Optional[Dict[str, Any]] = None,
) -> bool:
    global TELEGRAM_CHAT_ID
    cid_efetivo = chat_id or TELEGRAM_CHAT_ID
    if not token or not cid_efetivo:
        logger.error("TELEGRAM_BOT_TOKEN ou TELEGRAM_CHAT_ID ausente.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload: Dict[str, Any] = {
        "chat_id": cid_efetivo,
        "text": texto_html,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_to_message_id:
        payload["reply_to_message_id"] = reply_to_message_id
        payload["allow_sending_without_reply"] = True
    if reply_markup:
        payload["reply_markup"] = reply_markup

    try:
        resp = requests.post(url, json=payload, timeout=20)
        if resp.status_code == 200:
            return True
        if resp.status_code == 400:
            try:
                novo_cid = ((resp.json() or {}).get("parameters") or {}).get("migrate_to_chat_id")
                if novo_cid:
                    TELEGRAM_CHAT_ID = str(novo_cid)
                    payload["chat_id"] = TELEGRAM_CHAT_ID
                    resp2 = requests.post(url, json=payload, timeout=20)
                    if resp2.status_code == 200:
                        return True
            except Exception:
                pass
        logger.error("Erro Telegram HTTP %s: %s", resp.status_code, _mascarar_segredos(resp.text[:200]))
    except Exception as exc:
        logger.error("Falha de rede ao enviar para Telegram: %s", _mascarar_segredos(exc))
    return False


# ==============================================================================
# 8. GERADOR DE GRÁFICO CANDLESTICK HD 100% REAL (MATPLOTLIB HD + FALLBACK STDLIB)
# ==============================================================================
_FONTE_5X7: Dict[str, Tuple[int, ...]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 14),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 18, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 6, 8, 16, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 16, 30, 1, 1, 30),
    "6": (14, 16, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 1, 14),
    ".": (0, 0, 0, 0, 0, 12, 12),
    ",": (0, 0, 0, 0, 4, 4, 8),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "-": (0, 0, 0, 31, 0, 0, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    "/": (1, 2, 2, 4, 8, 8, 16),
    "$": (4, 15, 16, 14, 1, 30, 4),
    "%": (25, 25, 2, 4, 8, 19, 19),
    "(": (2, 4, 8, 8, 8, 4, 2),
    ")": (8, 4, 2, 2, 2, 4, 8),
    "&": (12, 18, 20, 8, 21, 18, 13),
}


def _formatar_data_eixo_vela(ts_unix: float, intervalo: str) -> str:
    if ts_unix <= 0:
        return ""
    d = dt.datetime.fromtimestamp(ts_unix, tz=TZ_BRT)
    if (intervalo or "1d").lower() in ("5m", "15m", "30m", "1h"):
        return d.strftime("%d/%m %H:%M")
    return d.strftime("%d/%m")


def _obter_velas_para_plotagem(snap: SnapshotIndicadores, qtd: int = 55) -> List[Tuple[float, float, float, float, float, float]]:
    if snap.velas_reais and len(snap.velas_reais) >= 15:
        return list(snap.velas_reais)
    ativo_tmp = AtivoMonitorado(snap.simbolo, snap.exchange, snap.screener, snap.moeda, snap.casas_decimais, False)
    velas, fonte = obter_velas_reais_mercado(ativo_tmp, snap.intervalo, qtd=max(qtd, 260))
    if len(velas) >= 15:
        snap.velas_reais = list(velas[-260:])
        snap.fonte_velas_reais = fonte
        return list(velas)
    return []


def _renderizar_grafico_matplotlib_hd(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    velas_completas: List[Tuple[float, float, float, float, float, float]],
) -> bytes:
    closes_all = [v[4] for v in velas_completas]
    ema9_all = _calc_ema_serie(closes_all, 9)
    ema21_all = _calc_ema_serie(closes_all, 21)
    rsi_all = _calc_rsi_wilder_serie(closes_all, 14)

    velas = velas_completas[-55:]
    n = len(velas)
    ts_list = [v[0] for v in velas]
    opens = [v[1] for v in velas]
    highs = [v[2] for v in velas]
    lows = [v[3] for v in velas]
    closes = [v[4] for v in velas]

    ema9_s = ema9_all[-n:]
    ema21_s = ema21_all[-n:]
    rsi_s = rsi_all[-n:]

    fig = plt.figure(figsize=(11.5, 6.8), dpi=115, facecolor="#131722")
    try:
        gs = fig.add_gridspec(2, 1, height_ratios=[3.3, 1.0], hspace=0.06, left=0.05, right=0.84, top=0.90, bottom=0.09)
        ax = fig.add_subplot(gs[0], facecolor="#131722")
        ax_rsi = fig.add_subplot(gs[1], facecolor="#131722", sharex=ax)

        for a in (ax, ax_rsi):
            a.grid(True, color="#1e222d", linestyle="-", linewidth=0.8, alpha=0.9)
            a.tick_params(colors="#9ca3af", labelsize=8.5)
            a.yaxis.tick_right()
            for sp in a.spines.values():
                sp.set_color("#2a2e39")

        plt.setp(ax.get_xticklabels(), visible=False)

        c_min, c_max = min(lows), max(highs)
        amp_c = max(c_max - c_min, snap.atr * 2.0, snap.preco_atual * 0.01)
        niveis_extras = [
            p
            for p in (
                snap.suporte_consolidado_1,
                snap.resistencia_consolidada_1,
                snap.fib_618,
                snap.fib_500,
                plano.entrada,
                plano.stop_loss,
                plano.alvo_1,
            )
            if p > 0 and (c_min - 1.25 * amp_c) <= p <= (c_max + 1.25 * amp_c)
        ]
        y_min = min([c_min, *niveis_extras]) - 0.08 * amp_c
        y_max = max([c_max, *niveis_extras]) + 0.08 * amp_c
        ax.set_ylim(y_min, y_max)
        ax.set_xlim(-1.0, n + 0.8)

        banda_h = max(amp_c * 0.018, snap.atr * 0.15)
        if snap.suporte_consolidado_1 > 0 and y_min <= snap.suporte_consolidado_1 <= y_max:
            ax.axhspan(snap.suporte_consolidado_1 - banda_h, snap.suporte_consolidado_1 + banda_h, color="#10b981", alpha=0.14)
            ax.axhline(snap.suporte_consolidado_1, color="#10b981", linewidth=1.4, linestyle="-", alpha=0.9)

        if snap.resistencia_consolidada_1 > 0 and y_min <= snap.resistencia_consolidada_1 <= y_max:
            ax.axhspan(snap.resistencia_consolidada_1 - banda_h, snap.resistencia_consolidada_1 + banda_h, color="#38bdf8", alpha=0.13)
            ax.axhline(snap.resistencia_consolidada_1, color="#38bdf8", linewidth=1.4, linestyle="--", alpha=0.9)

        if snap.fib_500 > 0 and snap.fib_618 > 0 and y_min <= snap.fib_618 <= y_max:
            f_lo, f_hi = min(snap.fib_500, snap.fib_618), max(snap.fib_500, snap.fib_618)
            ax.axhspan(f_lo, f_hi, color="#a855f7", alpha=0.10)
            ax.axhline(snap.fib_618, color="#c084fc", linewidth=1.1, linestyle=":", alpha=0.95)
            ax.axhline(snap.fib_500, color="#a855f7", linewidth=0.9, linestyle=":", alpha=0.7)

        tem_ordem_ativa = not (snap.quant_10a and "FICAR DE FORA" in snap.quant_10a.estrategia_teoria_jogos)
        if tem_ordem_ativa and y_min <= plano.stop_loss <= y_max:
            ax.axhline(plano.stop_loss, color="#f43f5e", linewidth=1.2, linestyle="--", alpha=0.85)
        if tem_ordem_ativa and abs(plano.entrada - snap.preco_atual) > (snap.atr * 0.1) and y_min <= plano.entrada <= y_max:
            ax.axhline(plano.entrada, color="#eab308", linewidth=1.1, linestyle="-.", alpha=0.9)

        ax.axhline(snap.preco_atual, color="#e2e8f0", linewidth=0.9, linestyle=":", alpha=0.8)

        larg = 0.62
        for i in range(n):
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]
            cor = "#089981" if c >= o else "#f23645"
            ax.plot([i, i], [l, h], color=cor, linewidth=1.15, zorder=3)
            topo_c, base_c = max(o, c), min(o, c)
            alt_c = max(topo_c - base_c, amp_c * 0.004)
            ax.add_patch(Rectangle((i - larg / 2.0, base_c), larg, alt_c, facecolor=cor, edgecolor=cor, linewidth=0.8, zorder=4))

        xs = list(range(n))
        ax.plot(xs, ema9_s, color="#f59e0b", linewidth=1.5, label=f"EMA 9 ({snap.ema_9:.{snap.casas_decimais}f})", zorder=5)
        ax.plot(xs, ema21_s, color="#2962ff", linewidth=1.5, label=f"EMA 21 ({snap.ema_21:.{snap.casas_decimais}f})", zorder=5)
        ax.legend(loc="upper left", facecolor="#1e222d", edgecolor="#2a2e39", labelcolor="#e2e8f0", fontsize=8.5)

        etiquetas_raw = [
            (snap.resistencia_consolidada_1, f"RES 1: {snap.resistencia_consolidada_1:.{snap.casas_decimais}f}", "#0284c7"),
            (snap.preco_atual, f"ATUAL: {snap.preco_atual:.{snap.casas_decimais}f}", "#2563eb"),
            (snap.fib_618, f"FIB 61.8: {snap.fib_618:.{snap.casas_decimais}f}", "#7e22ce"),
            (snap.suporte_consolidado_1, f"SUP 1: {snap.suporte_consolidado_1:.{snap.casas_decimais}f}", "#059669"),
        ]
        if tem_ordem_ativa:
            etiquetas_raw.append((plano.stop_loss, f"STOP: {plano.stop_loss:.{snap.casas_decimais}f}", "#be123c"))
            if abs(plano.entrada - snap.preco_atual) > (snap.atr * 0.1):
                etiquetas_raw.append((plano.entrada, f"ENTRADA: {plano.entrada:.{snap.casas_decimais}f}", "#ca8a04"))

        visiveis = sorted([e for e in etiquetas_raw if e[0] > 0 and y_min <= e[0] <= y_max], key=lambda x: x[0])
        min_sep = (y_max - y_min) * 0.055
        pos_ajustadas: List[Tuple[float, str, str]] = []
        for val_y, txt_l, cor_bg in visiveis:
            y_aj = val_y
            if pos_ajustadas and (y_aj - pos_ajustadas[-1][0]) < min_sep:
                y_aj = min(y_max - 0.02 * amp_c, pos_ajustadas[-1][0] + min_sep)
            pos_ajustadas.append((y_aj, txt_l, cor_bg))

        for y_aj, txt_l, cor_bg in pos_ajustadas:
            ax.annotate(
                txt_l,
                xy=(1.004, (y_aj - y_min) / max(y_max - y_min, 1e-9)),
                xycoords="axes fraction",
                fontsize=8.0,
                fontweight="bold",
                color="white",
                va="center",
                bbox=dict(boxstyle="round,pad=0.28", facecolor=cor_bg, edgecolor="none", alpha=0.95),
            )

        ax_rsi.set_ylim(10, 90)
        ax_rsi.axhspan(30, 70, color="#1e293b", alpha=0.35)
        ax_rsi.axhline(70, color="#f43f5e", linestyle="--", linewidth=0.8, alpha=0.7)
        ax_rsi.axhline(50, color="#64748b", linestyle=":", linewidth=0.7, alpha=0.6)
        ax_rsi.axhline(30, color="#10b981", linestyle="--", linewidth=0.8, alpha=0.7)
        ax_rsi.plot(xs, rsi_s, color="#c084fc", linewidth=1.4)
        ax_rsi.set_yticks([30, 50, 70])
        ax_rsi.text(
            0.01,
            0.80,
            f"RSI(14): {snap.rsi:.1f} | ADX(14): {snap.adx:.1f} | SMA200: {snap.sma_200:.{snap.casas_decimais}f}",
            transform=ax_rsi.transAxes,
            color="#cbd5e1",
            fontsize=8.2,
            fontweight="bold",
        )

        passo_ticks = max(1, n // 7)
        idxs_ticks = list(range(0, n, passo_ticks))
        if (n - 1) not in idxs_ticks and (n - 1 - idxs_ticks[-1]) >= 3:
            idxs_ticks.append(n - 1)
        ax_rsi.set_xticks(idxs_ticks)
        ax_rsi.set_xticklabels([_formatar_data_eixo_vela(ts_list[i], snap.intervalo) for i in idxs_ticks], fontsize=8.0, color="#9ca3af")

        hora_brt = dt.datetime.now(TZ_BRT).strftime("%d/%m/%Y %H:%M BRT")
        sinal_var = f"{snap.variacao_pct:+.2f}%"
        cor_titulo_var = "#10b981" if snap.variacao_pct >= 0 else "#f43f5e"
        fig.text(0.05, 0.945, f"{snap.simbolo} · {snap.intervalo.upper()} · {plano.modalidade}", color="#f8fafc", fontsize=13, fontweight="bold")
        fig.text(
            0.43,
            0.945,
            f"Cotação: {_fmt_preco(snap.preco_atual, snap.moeda, snap.casas_decimais)} ({sinal_var})",
            color=cor_titulo_var,
            fontsize=11.5,
            fontweight="bold",
        )
        fig.text(0.73, 0.947, hora_brt, color="#94a3b8", fontsize=9.0)

        bio = io.BytesIO()
        fig.savefig(bio, format="png", facecolor="#131722")
        return bio.getvalue()
    finally:
        plt.close(fig)


def _renderizar_grafico_stdlib_real(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    velas: List[Tuple[float, float, float, float, float, float]],
) -> bytes:
    W, H = 960, 540
    buf = bytearray([19, 23, 34] * (W * H))

    def _fill_rect(x0: int, y0: int, x1: int, y1: int, r: int, g: int, b: int) -> None:
        xa, xb = max(0, min(x0, x1)), min(W - 1, max(x0, x1))
        ya, yb = max(0, min(y0, y1)), min(H - 1, max(y0, y1))
        if xa > xb or ya > yb:
            return
        span = xb - xa + 1
        row_bytes = bytes([r, g, b]) * span
        for y in range(ya, yb + 1):
            idx = (y * W + xa) * 3
            buf[idx : idx + span * 3] = row_bytes

    def _draw_hline(y: int, x0: int, x1: int, r: int, g: int, b: int, dashed: bool = False, thickness: int = 1) -> None:
        if not (0 <= y < H):
            return
        xa, xb = max(0, min(x0, x1)), min(W - 1, max(x0, x1))
        for ty in range(max(0, y - thickness // 2), min(H, y + thickness // 2 + 1)):
            if not dashed:
                _fill_rect(xa, ty, xb, ty, r, g, b)
            else:
                for x in range(xa, xb + 1):
                    if (x // 6) % 2 == 0:
                        idx = (ty * W + x) * 3
                        buf[idx], buf[idx + 1], buf[idx + 2] = r, g, b

    def _draw_line(x0: int, y0: int, x1: int, y1: int, r: int, g: int, b: int, thickness: int = 2) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for s in range(steps + 1):
            x = int(round(x0 + (x1 - x0) * (s / steps)))
            y = int(round(y0 + (y1 - y0) * (s / steps)))
            _fill_rect(x - thickness // 2, y - thickness // 2, x + thickness // 2, y + thickness // 2, r, g, b)

    def _draw_text(texto: str, x: int, y: int, r: int, g: int, b: int, scale: int = 2) -> None:
        cx = x
        for ch in texto.upper():
            padrao = _FONTE_5X7.get(ch, _FONTE_5X7[" "])
            for row_idx, bits in enumerate(padrao):
                for col_idx in range(5):
                    if bits & (1 << (4 - col_idx)):
                        px = cx + col_idx * scale
                        py = y + row_idx * scale
                        _fill_rect(px, py, px + scale - 1, py + scale - 1, r, g, b)
            cx += 6 * scale

    closes = [v[4] for v in velas]
    highs = [v[2] for v in velas]
    lows = [v[3] for v in velas]
    ema9_s = _calc_ema_serie(closes, 9)
    ema21_s = _calc_ema_serie(closes, 21)
    ema9_s[-1] = snap.ema_9
    ema21_s[-1] = snap.ema_21
    rsi_s = _calc_rsi_wilder_serie(closes, 14)
    rsi_s[-1] = snap.rsi

    PLOT_X0, PLOT_X1 = 22, 775
    PLOT_Y0, PLOT_Y1 = 52, 385
    RSI_Y0, RSI_Y1 = 410, 495

    c_min, c_max = min(lows), max(highs)
    amp_c = max(c_max - c_min, snap.atr * 2.0, snap.preco_atual * 0.01)
    extras = [
        p
        for p in (snap.suporte_consolidado_1, snap.resistencia_consolidada_1, snap.fib_618, plano.stop_loss)
        if p > 0 and (c_min - 1.1 * amp_c) <= p <= (c_max + 1.1 * amp_c)
    ]
    p_min = min([c_min, *extras]) - 0.08 * amp_c
    p_max = max([c_max, *extras]) + 0.08 * amp_c

    def _py(p: float) -> int:
        frac = (p - p_min) / max(p_max - p_min, 1e-9)
        return int(round(PLOT_Y1 - frac * (PLOT_Y1 - PLOT_Y0)))

    def _ry(val_rsi: float) -> int:
        frac = (max(10.0, min(90.0, val_rsi)) - 10.0) / 80.0
        return int(round(RSI_Y1 - frac * (RSI_Y1 - RSI_Y0)))

    _fill_rect(0, 0, W - 1, 42, 26, 31, 45)
    _draw_hline(43, 0, W - 1, 42, 46, 57)
    for i in range(6):
        gy = PLOT_Y0 + int(round(i * (PLOT_Y1 - PLOT_Y0) / 5.0))
        _draw_hline(gy, PLOT_X0, PLOT_X1, 30, 34, 45)
        gp = p_max - (i / 5.0) * (p_max - p_min)
        _draw_text(f"{gp:.{snap.casas_decimais}f}", PLOT_X1 + 8, gy - 4, 130, 138, 155, scale=1)

    _fill_rect(PLOT_X1 + 2, 44, PLOT_X1 + 2, H - 1, 42, 46, 57)
    _draw_hline(RSI_Y0 - 8, 0, PLOT_X1, 42, 46, 57)

    if snap.suporte_consolidado_1 > 0 and p_min <= snap.suporte_consolidado_1 <= p_max:
        ys = _py(snap.suporte_consolidado_1)
        _fill_rect(PLOT_X0, max(PLOT_Y0, ys - 6), PLOT_X1, min(PLOT_Y1, ys + 6), 18, 52, 46)
    if snap.resistencia_consolidada_1 > 0 and p_min <= snap.resistencia_consolidada_1 <= p_max:
        yr1 = _py(snap.resistencia_consolidada_1)
        _fill_rect(PLOT_X0, max(PLOT_Y0, yr1 - 6), PLOT_X1, min(PLOT_Y1, yr1 + 6), 24, 50, 74)

    n_velas = len(velas)
    passo_x = (PLOT_X1 - PLOT_X0 - 20) / float(max(n_velas, 1))
    larg_corpo = max(4, int(passo_x * 0.62))
    xs_c: List[int] = []

    for idx, (ts_v, o, h, l, c, _) in enumerate(velas):
        cx = int(round(PLOT_X0 + 14 + idx * passo_x))
        xs_c.append(cx)
        alta = c >= o
        cr, cg, cb = (8, 153, 129) if alta else (242, 54, 69)
        yh = max(PLOT_Y0, min(PLOT_Y1, _py(h)))
        yl = max(PLOT_Y0, min(PLOT_Y1, _py(l)))
        _fill_rect(cx, yh, cx, yl, cr, cg, cb)
        yo = max(PLOT_Y0, min(PLOT_Y1, _py(o)))
        yc = max(PLOT_Y0, min(PLOT_Y1, _py(c)))
        yt, yb = min(yo, yc), max(yo, yc)
        if yb - yt < 2:
            yb = min(PLOT_Y1, yt + 2)
        _fill_rect(cx - larg_corpo // 2, yt, cx + larg_corpo // 2, yb, cr, cg, cb)

        if idx % max(1, n_velas // 6) == 0:
            lbl_dt = _formatar_data_eixo_vela(ts_v, snap.intervalo)
            _draw_text(lbl_dt[:11], max(8, cx - 18), H - 18, 130, 138, 155, scale=1)

    for i in range(1, len(xs_c)):
        _draw_line(xs_c[i - 1], max(PLOT_Y0, min(PLOT_Y1, _py(ema21_s[i - 1]))), xs_c[i], max(PLOT_Y0, min(PLOT_Y1, _py(ema21_s[i]))), 41, 98, 255, 2)
        _draw_line(xs_c[i - 1], max(PLOT_Y0, min(PLOT_Y1, _py(ema9_s[i - 1]))), xs_c[i], max(PLOT_Y0, min(PLOT_Y1, _py(ema9_s[i]))), 245, 158, 11, 2)
        _draw_line(xs_c[i - 1], _ry(rsi_s[i - 1]), xs_c[i], _ry(rsi_s[i]), 192, 132, 252, 2)

    _draw_hline(_ry(70.0), PLOT_X0, PLOT_X1, 180, 50, 70, dashed=True, thickness=1)
    _draw_hline(_ry(30.0), PLOT_X0, PLOT_X1, 16, 150, 105, dashed=True, thickness=1)
    _draw_text(f"RSI(14): {snap.rsi:.1f} ADX: {snap.adx:.1f}", PLOT_X0 + 6, RSI_Y0 + 2, 203, 213, 225, scale=1)

    etiquetas: List[Tuple[int, str, Tuple[int, int, int]]] = []
    if snap.resistencia_consolidada_1 > 0 and p_min <= snap.resistencia_consolidada_1 <= p_max:
        yr = _py(snap.resistencia_consolidada_1)
        _draw_hline(yr, PLOT_X0, PLOT_X1, 56, 189, 248, dashed=True, thickness=2)
        etiquetas.append((yr, f"RES 1: {snap.resistencia_consolidada_1:.{snap.casas_decimais}f}", (14, 116, 144)))
    if snap.fib_618 > 0 and p_min <= snap.fib_618 <= p_max:
        yf = _py(snap.fib_618)
        _draw_hline(yf, PLOT_X0, PLOT_X1, 168, 85, 247, dashed=True, thickness=1)
        etiquetas.append((yf, f"FIB61: {snap.fib_618:.{snap.casas_decimais}f}", (126, 34, 206)))
    ya = _py(snap.preco_atual)
    _draw_hline(ya, PLOT_X0, PLOT_X1, 226, 232, 240, dashed=True, thickness=1)
    etiquetas.append((ya, f"ATUAL: {snap.preco_atual:.{snap.casas_decimais}f}", (37, 99, 235)))
    if snap.suporte_consolidado_1 > 0 and p_min <= snap.suporte_consolidado_1 <= p_max:
        ys = _py(snap.suporte_consolidado_1)
        _draw_hline(ys, PLOT_X0, PLOT_X1, 16, 185, 129, dashed=False, thickness=2)
        etiquetas.append((ys, f"SUP 1: {snap.suporte_consolidado_1:.{snap.casas_decimais}f}", (5, 150, 105)))
    if p_min <= plano.stop_loss <= p_max:
        yst = _py(plano.stop_loss)
        _draw_hline(yst, PLOT_X0, PLOT_X1, 244, 63, 94, dashed=True, thickness=2)
        etiquetas.append((yst, f"STOP: {plano.stop_loss:.{snap.casas_decimais}f}", (190, 18, 60)))

    etiquetas.sort(key=lambda item: item[0])
    ultimo_y = -100
    for y_o, txt_l, (pr, pg, pb) in etiquetas:
        yp = max(50, min(PLOT_Y1 - 10, y_o))
        if yp - ultimo_y < 20:
            yp = min(PLOT_Y1 - 6, ultimo_y + 20)
        ultimo_y = yp
        _fill_rect(PLOT_X1 + 5, yp - 9, W - 4, yp + 8, pr, pg, pb)
        _draw_text(txt_l[:20], PLOT_X1 + 9, yp - 4, 255, 255, 255, scale=1)

    _draw_text(f"{snap.simbolo} ({snap.intervalo.upper()}) - {plano.modalidade}", 14, 14, 241, 245, 249, scale=2)
    _draw_text(f"EMA9:{snap.ema_9:.{snap.casas_decimais}f}", 610, 16, 245, 158, 11, scale=1)
    _draw_text(f"EMA21:{snap.ema_21:.{snap.casas_decimais}f}", 740, 16, 41, 98, 255, scale=1)
    _draw_text(f"RSI:{snap.rsi:.0f}", 880, 16, 192, 132, 252, scale=1)

    raw_rows = bytearray()
    row_len = W * 3
    for y in range(H):
        raw_rows.append(0)
        start = y * row_len
        raw_rows.extend(buf[start : start + row_len])

    def _png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", W, H, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def gerar_grafico_candlestick_png(snap: SnapshotIndicadores, plano: PlanoRisco) -> bytes:
    velas = _obter_velas_para_plotagem(snap, qtd=55)
    if len(velas) < 15:
        logger.warning("[%s] Sem velas históricas reais disponíveis no momento; omitindo PNG para evitar gráfico genérico.", snap.simbolo)
        return b""

    if _TEM_MATPLOTLIB and plt is not None:
        try:
            return _renderizar_grafico_matplotlib_hd(snap, plano, velas)
        except Exception as exc:
            logger.warning("Aviso ao gerar gráfico via Matplotlib (%s); usando renderizador real stdlib.", str(exc)[:100])

    return _renderizar_grafico_stdlib_real(snap, plano, velas[-55:])


def enviar_telegram_com_grafico(
    texto_html: str,
    snap: Optional[SnapshotIndicadores] = None,
    plano: Optional[PlanoRisco] = None,
    token: str = TELEGRAM_BOT_TOKEN,
    chat_id: str = TELEGRAM_CHAT_ID,
    reply_to_message_id: Optional[int] = None,
) -> bool:
    global TELEGRAM_CHAT_ID
    cid_efetivo = chat_id or TELEGRAM_CHAT_ID
    if not snap or not plano:
        return enviar_telegram_html(texto_html, token=token, chat_id=cid_efetivo, reply_to_message_id=reply_to_message_id)

    png_bytes = b""
    try:
        png_bytes = gerar_grafico_candlestick_png(snap, plano)
    except Exception as exc:
        logger.warning("Aviso ao renderizar PNG do gráfico (%s); enviando texto.", str(exc)[:100])

    if not png_bytes or not token or not cid_efetivo or not hasattr(requests, "post"):
        return enviar_telegram_html(texto_html, token=token, chat_id=cid_efetivo, reply_to_message_id=reply_to_message_id)

    url_photo = f"https://api.telegram.org/bot{token}/sendPhoto"
    try:
        if len(texto_html) <= 1020:
            data_payload: Dict[str, Any] = {
                "chat_id": cid_efetivo,
                "caption": texto_html,
                "parse_mode": "HTML",
            }
            if reply_to_message_id:
                data_payload["reply_to_message_id"] = reply_to_message_id
                data_payload["allow_sending_without_reply"] = True
            resp = requests.post(
                url_photo,
                data=data_payload,
                files={"photo": (f"{snap.simbolo}_{snap.intervalo}.png", png_bytes, "image/png")},
                timeout=25,
            )
            if getattr(resp, "status_code", 0) == 200:
                return True
            if getattr(resp, "status_code", 0) == 400:
                novo_cid = ((resp.json() or {}).get("parameters") or {}).get("migrate_to_chat_id")
                if novo_cid:
                    TELEGRAM_CHAT_ID = str(novo_cid)
                    data_payload["chat_id"] = TELEGRAM_CHAT_ID
                    resp2 = requests.post(
                        url_photo,
                        data=data_payload,
                        files={"photo": (f"{snap.simbolo}_{snap.intervalo}.png", png_bytes, "image/png")},
                        timeout=25,
                    )
                    if getattr(resp2, "status_code", 0) == 200:
                        return True
        else:
            legenda_curta = (
                f"📊 <b>{html.escape(snap.simbolo)} ({html.escape(snap.intervalo.upper())}) · Cotação: {_fmt_preco(snap.preco_atual, snap.moeda, snap.casas_decimais)}</b>\n"
                f"Suporte: <b>{_fmt_preco(snap.suporte_consolidado_1, snap.moeda, snap.casas_decimais)}</b> · "
                f"Fib 61.8%: <b>{_fmt_preco(snap.fib_618, snap.moeda, snap.casas_decimais)}</b> · "
                f"Resistência: <b>{_fmt_preco(snap.resistencia_consolidada_1, snap.moeda, snap.casas_decimais)}</b>"
            )
            data_curta: Dict[str, Any] = {"chat_id": cid_efetivo, "caption": legenda_curta, "parse_mode": "HTML"}
            if reply_to_message_id:
                data_curta["reply_to_message_id"] = reply_to_message_id
                data_curta["allow_sending_without_reply"] = True
            requests.post(
                url_photo,
                data=data_curta,
                files={"photo": (f"{snap.simbolo}_{snap.intervalo}.png", png_bytes, "image/png")},
                timeout=25,
            )
            return enviar_telegram_html(texto_html, token=token, chat_id=cid_efetivo, reply_to_message_id=reply_to_message_id)
    except Exception as exc:
        logger.warning("Aviso ao enviar foto Telegram (%s); usando texto.", _mascarar_segredos(exc)[:120])

    return enviar_telegram_html(texto_html, token=token, chat_id=cid_efetivo, reply_to_message_id=reply_to_message_id)


def extrair_valor_banca_da_mensagem(texto: str) -> Optional[float]:
    if not texto:
        return None
    t = texto.lower().strip()
    m_mil = re.search(r"\b(\d+(?:[.,]\d+)?)\s*(?:mil|k)\b", t)
    if m_mil:
        return float(m_mil.group(1).replace(",", ".")) * 1000.0
    m_moeda = re.search(
        r"(?:r\$|us\$|\$|reais|d[óo]lares|conto|pilas?|banca\s+de|capital\s+de|entrar\s+com|colocar|tenho|alocar|aportar)\s*(\d{2,3}(?:\.\d{3})+|\d{2,7})(?:,\d{1,2})?\b",
        t,
    )
    if m_moeda:
        return float(m_moeda.group(1).replace(".", ""))
    m_pos = re.search(r"\b(\d{2,3}(?:\.\d{3})+|\d{2,7})\s*(?:reais|d[óo]lares|conto|pilas?)\b", t)
    if m_pos:
        return float(m_pos.group(1).replace(".", ""))
    return None


def obter_username_bot(token: str = TELEGRAM_BOT_TOKEN) -> str:
    if not token:
        return ""
    try:
        requests.get(
            f"https://api.telegram.org/bot{token}/deleteWebhook",
            params={"drop_pending_updates": "false"},
            timeout=10,
        )
    except Exception:
        pass
    try:
        resp = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=10)
        if resp.status_code == 200:
            info = resp.json().get("result", {}) or {}
            username = str(info.get("username") or "").strip()
            le_tudo_grupo = bool(info.get("can_read_all_group_messages"))
            logger.info(
                "🤖 Robô conectado: @%s (id=%s) | Lê mensagens sem '/' no grupo (Admin/Privacy OFF): %s",
                username or "desconhecido",
                info.get("id"),
                "SIM" if le_tudo_grupo else "APENAS COMANDOS '/' E REPLIES (promova a ADMIN se quiser que leia @menções soltas)",
            )
            return username
    except Exception as exc:
        logger.warning("Aviso ao consultar getMe do Telegram: %s", _mascarar_segredos(exc)[:120])
    return ""


def _registrar_turno_conversa(
    historico: Dict[str, Any],
    chat_id: str,
    nome_usuario: str,
    texto_usuario: str,
    resposta_bot: str,
    simbolo_foco: str = "",
) -> None:
    convs = historico.setdefault("conversas_chat", {})
    sessao = convs.setdefault(
        str(chat_id),
        {"ultimo_ts": 0.0, "ultimo_simbolo": "", "aguardando_ativo_usuarios": {}, "mensagens": []},
    )
    sessao["ultimo_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
    if simbolo_foco:
        sessao["ultimo_simbolo"] = simbolo_foco
    msgs = sessao.setdefault("mensagens", [])
    msgs.append({"autor": nome_usuario or "Trader", "texto": texto_usuario[:300]})
    texto_bot_limpo = re.sub(r"<[^>]+>", "", resposta_bot)
    msgs.append({"autor": "Robô Magnata", "texto": texto_bot_limpo[:400]})
    sessao["mensagens"] = msgs[-8:]


def _calcular_simulacao_banca_usuario(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    valor_banca: float,
) -> str:
    m, c = snap.moeda, snap.casas_decimais
    preco_ref = max(plano.entrada, snap.preco_atual, 1e-9)
    risco_1pct_fin = max(10.0, valor_banca * 0.01)
    dist_stop = max(abs(plano.entrada - plano.stop_loss), 1e-9)
    dist_a1 = abs(plano.alvo_1 - plano.entrada)
    dist_a2 = abs(plano.alvo_2 - plano.entrada)

    if snap.simbolo.upper() == "IBOV":
        risco_por_contrato = max(dist_stop * 0.20, 1.0)
        contratos = max(1, int(risco_1pct_fin // risco_por_contrato))
        perda_fin = contratos * risco_por_contrato
        lucro_a1 = contratos * dist_a1 * 0.20
        lucro_a2 = contratos * dist_a2 * 0.20
        return (
            f"GESTÃO P/ BANCA DE R$ {valor_banca:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
            + f" (Mini-Índice WIN · R$ 0,20/pt): Lote sugerido de {contratos} minicontrato(s) "
            f"(Entrada {_fmt_preco(plano.entrada, m, c)}). "
            f"Alvo 1: +{_fmt_preco(lucro_a1, 'R$', 2)} | Alvo 2: +{_fmt_preco(lucro_a2, 'R$', 2)} | "
            f"Risco no Stop ({_fmt_preco(plano.stop_loss, m, c)}): -{_fmt_preco(perda_fin, 'R$', 2)}."
        )

    if snap.simbolo.upper() == "USDBRL" and "DAY" in (plano.modalidade or "").upper():
        pts_stop_wdo = dist_stop * 1000.0
        risco_por_wdo = max(pts_stop_wdo * 10.0, 1.0)
        contratos_wdo = max(1, int(risco_1pct_fin // risco_por_wdo))
        perda_wdo = contratos_wdo * risco_por_wdo
        lucro_wdo_1 = contratos_wdo * (dist_a1 * 1000.0) * 10.0
        lucro_wdo_2 = contratos_wdo * (dist_a2 * 1000.0) * 10.0
        return (
            f"GESTÃO P/ BANCA DE R$ {valor_banca:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
            + f" (Mini-Dólar WDO · R$ 10,00/pt): Lote sugerido de {contratos_wdo} minicontrato(s) "
            f"(Stop {pts_stop_wdo:.1f} pts). "
            f"Alvo 1: +{_fmt_preco(lucro_wdo_1, 'R$', 2)} | Alvo 2: +{_fmt_preco(lucro_wdo_2, 'R$', 2)} | "
            f"Risco no Stop: -{_fmt_preco(perda_wdo, 'R$', 2)}."
        )

    qtd_por_risco = risco_1pct_fin / dist_stop
    qtd_teto_avista = valor_banca / preco_ref
    qtd_ideal = min(qtd_por_risco, qtd_teto_avista)

    if snap.screener == "brazil" and preco_ref >= 1.0:
        qtd_int = max(1, int(qtd_ideal))
        sufixo_frac = f" ({snap.simbolo}F fracionário)" if (qtd_int < 100 and not snap.simbolo.endswith("11")) else ""
        qtd_str = f"{qtd_int} papéis{sufixo_frac}"
        qtd_num = float(qtd_int)
    else:
        qtd_num = max(1e-6, qtd_ideal)
        qtd_str = f"{qtd_num:.4f} unid."

    perda_stop_fin = qtd_num * dist_stop
    lucro_r1_fin = qtd_num * dist_a1
    lucro_r2_fin = qtd_num * dist_a2

    return (
        f"SIMULAÇÃO P/ BANCA DE {_fmt_preco(valor_banca, m, 2)} (Risco máx ~1%): "
        f"Posição de {qtd_str} a {_fmt_preco(plano.entrada, m, c)}. "
        f"Alvo 1: +{_fmt_preco(lucro_r1_fin, m, 2)} | "
        f"Alvo 2: +{_fmt_preco(lucro_r2_fin, m, 2)} | "
        f"Risco no Stop ({_fmt_preco(plano.stop_loss, m, c)}): -{_fmt_preco(perda_stop_fin, m, 2)}."
    )


def _converter_numero_br_ou_us(txt: str) -> Optional[float]:
    s = (txt or "").strip().rstrip(".,;:!?)")
    if not s:
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        partes = s.split(",")
        if len(partes) == 2 and len(partes[1]) == 3 and len(partes[0]) <= 3:
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _validar_fidelidade_resposta_llm(
    texto_html: str,
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    q10: Optional[ResultadoQuant10Anos] = None,
) -> Tuple[bool, str]:
    if not texto_html or len(texto_html.strip()) < 60:
        return False, "Resposta LLM vazia ou truncada."

    sem_tags = re.sub(r"<[^>]+>", " ", texto_html).lower()
    sem_tags = re.sub(r"\s+", " ", sem_tags).strip()

    if q10 is not None and "FICAR DE FORA" in (q10.estrategia_teoria_jogos or "").upper():
        for m_ent in re.finditer(
            r"\b(?:compre\s+agora|comprar\s+agora|entre\s+comprando|venda\s+agora|vender\s+agora|entrar\s+a\s+mercado|entrada\s+imediata)\b",
            sem_tags,
        ):
            prefixo = sem_tags[max(0, m_ent.start() - 28) : m_ent.start()]
            if not re.search(r"\b(?:n[ãa]o|sem|evite|evitar|jamais|nunca|proibido)\b", prefixo):
                return False, "LLM sugeriu entrada imediata contra decisão FICAR DE FORA."

    if plano.direcao == "VENDA":
        if re.search(r"\balvo\s*(?:1|2|final)?\s*(?:em|na|no|:)?\s*resist[êe]ncia\b", sem_tags):
            return False, "LLM apontou Resistência como Alvo em operação SHORT."

    for m_st in re.finditer(r"\bstop(?:\s+loss|\s+t[ée]cnico)?[^0-9]{0,24}?(?:r\$|us\$|\$)?\s*([0-9][0-9.,]*)", sem_tags):
        val_citado = _converter_numero_br_ou_us(m_st.group(1))
        if val_citado is not None and val_citado > 0 and plano.stop_loss > 0:
            if snap.preco_atual > 25.0 and val_citado < (snap.preco_atual * 0.25):
                continue
            erro_rel = abs(val_citado - plano.stop_loss) / max(plano.stop_loss, 1e-9)
            if erro_rel > 0.025:
                return False, f"LLM distorceu Stop Técnico ({val_citado} vs oficial {plano.stop_loss})."

    return True, "OK"


def _resumir_ativo_para_conversa(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    aprovado: bool,
    status_vies: str,
    valor_banca_usuario: Optional[float] = None,
) -> str:
    m, c = snap.moeda, snap.casas_decimais
    eh_compra = plano.direcao == "COMPRA"
    vies_curto = "COMPRA / LONG" if eh_compra else "VENDA / SHORT"
    q = snap.quant_10a
    extra_wdo = f" (Equivalente Mini-Dólar WDO: {snap.preco_atual * 1000:,.0f} pts)".replace(",", ".") if snap.simbolo == "USDBRL" else ""
    decisao_gt = q.estrategia_teoria_jogos if q else ("ENTRADA CONFIRMADA" if aprovado else status_vies)
    _, resumo_candle_llm = _formatar_linha_candle_atual(snap)

    resumo = (
        f"Ativo: {snap.simbolo} ({snap.intervalo.upper()} - {plano.modalidade}) | "
        f"Cotação Real Atual: {_fmt_preco(snap.preco_atual, m, c)}{extra_wdo} ({snap.variacao_pct:+.2f}%) | "
        f"{resumo_candle_llm} | "
        f"Direção Analisada: {vies_curto} | Decisão Teoria dos Jogos: {decisao_gt} (Score Técnico {snap.score_quant_local}/100) | "
        f"Plano Operacional Oficial ({vies_curto}): Entrada Oficial = {_fmt_preco(plano.entrada, m, c)} | "
        f"Stop Técnico Oficial = {_fmt_preco(plano.stop_loss, m, c)} (-{plano.risco_percentual:.1f}%) | "
        f"Alvo 1 Oficial = {_fmt_preco(plano.alvo_1, m, c)} | Alvo 2 Oficial = {_fmt_preco(plano.alvo_2, m, c)} (Risco/Retorno 1:{plano.rr_alvo_1:.2f}) | "
        f"Estrutura S/R do Gráfico: Suporte 1 = {_fmt_preco(snap.suporte_consolidado_1, m, c)} ({snap.toques_suporte}x testado) | "
        f"Suporte 2 = {_fmt_preco(snap.suporte_consolidado_2, m, c)} | "
        f"Resistência 1 = {_fmt_preco(snap.resistencia_consolidada_1, m, c)} | "
        f"Resistência 2 = {_fmt_preco(snap.resistencia_consolidada_2, m, c)} | "
        f"Fibonacci Perna Real ({snap.perna_fib_direcao} de {_fmt_preco(snap.fib_fundo, m, c)} a {_fmt_preco(snap.fib_topo, m, c)}): "
        f"Fib 38.2% = {_fmt_preco(snap.fib_382, m, c)} | Fib 50.0% = {_fmt_preco(snap.fib_500, m, c)} | Fib 61.8% = {_fmt_preco(snap.fib_618, m, c)} | "
        f"EMA 9: {_fmt_preco(snap.ema_9, m, c)} | EMA 21: {_fmt_preco(snap.ema_21, m, c)} | VWMA: {_fmt_preco(snap.vwma, m, c)} | SMA 200: {_fmt_preco(snap.sma_200, m, c)} | "
        f"RSI(14): {snap.rsi:.1f} | ADX(14): {snap.adx:.1f}"
    )

    if q is not None:
        resumo += (
            f" | Backtest Histórico: Padrão '{q.nome_padrao}' ({q.ocorrencias_similares}x · Acerto {q.win_rate_pct:.1f}% ±{q.margem_erro_wr_95_pct:.1f}% · "
            f"EV Líquido {q.esperanca_matematica_r:+.2f}R/trade · t-stat {q.t_stat_ev:.2f} · Kelly Seguro {q.kelly_seguro_pct:.1f}%)"
        )
        if q.linha_macro_atual:
            resumo += f" | Cenário Macro Atual: {q.linha_macro_atual}"
        if q.ocorrencias_mesmo_regime >= 5 and q.ocorrencias_mesmo_regime < int(q.ocorrencias_similares * 0.92):
            resumo += (
                f" | Histórico no Mesmo Regime de Juros ({q.regime_monetario_atual}): "
                f"{q.ocorrencias_mesmo_regime}x com Acerto {q.wr_mesmo_regime_pct:.1f}% e EV {q.ev_mesmo_regime_r:+.2f}R"
            )
        if q.episodios_10a_lista:
            eps_txt = "; ".join(
                f"{ep.get('periodo_ym')} ({float(ep.get('variacao_pct', 0)):+.1f}%): {ep.get('titulo_evento')} — {ep.get('motivo_verificado')}"
                for ep in q.episodios_10a_lista[:2]
            )
            resumo += f" | Memória Histórica Verificada (10 Anos): {eps_txt}"

    if valor_banca_usuario and valor_banca_usuario > 0:
        resumo += " | " + _calcular_simulacao_banca_usuario(snap, plano, valor_banca_usuario)
    drivers_dia = _coletar_drivers_cross_asset_resumo(snap.simbolo, snap.screener)
    if drivers_dia:
        resumo += f" | Drivers Correlatos Hoje: {drivers_dia}"
    return resumo


def mensagem_mencionou_bot(
    msg: Dict[str, Any],
    texto: str,
    bot_username: str = "",
    usuario_aguardando_ativo: bool = False,
) -> Tuple[bool, bool]:
    t_low = (texto or "").lower().strip()
    chat_obj = msg.get("chat") or {}
    chat_type = str(chat_obj.get("type") or "").lower()

    reply_msg = msg.get("reply_to_message") or {}
    reply_from = reply_msg.get("from") or {}
    eh_reply_ao_bot = bool(reply_from.get("is_bot")) and (
        not bot_username or str(reply_from.get("username") or "").lower() == bot_username.lower()
    )

    if chat_type == "private":
        return True, eh_reply_ao_bot

    eh_comando_direto = bool(
        REGEX_COMANDO_START.search(t_low)
        or REGEX_COMANDO_CHAT.search(t_low)
        or REGEX_COMANDO_RANKING.search(t_low)
    )

    mencionou_arroba = bool(bot_username and f"@{bot_username.lower()}" in t_low)
    if not mencionou_arroba and bot_username:
        for ent in (*(msg.get("entities") or []), *(msg.get("caption_entities") or [])):
            if isinstance(ent, dict) and ent.get("type") in ("mention", "bot_command"):
                off = int(ent.get("offset") or 0)
                length = int(ent.get("length") or 0)
                if bot_username.lower() in t_low[off : off + length]:
                    mencionou_arroba = True
                    break

    if SOMENTE_COMANDOS:
        foi_acionado = eh_comando_direto or mencionou_arroba or eh_reply_ao_bot or usuario_aguardando_ativo
        return foi_acionado, eh_reply_ao_bot

    chamou_pelo_nome = bool(REGEX_CHAMADO_ROBO.search(t_low))
    foi_acionado = eh_comando_direto or mencionou_arroba or eh_reply_ao_bot or chamou_pelo_nome or usuario_aguardando_ativo
    return foi_acionado, eh_reply_ao_bot


def responder_perguntas_chat(
    historico: Dict[str, Any],
    bot_username: str = "",
    timeout_long_polling: int = 15,
) -> int:
    global _PRIMEIRO_POLL_SESSAO
    if not TELEGRAM_BOT_TOKEN:
        return 0

    ultimo_id = int(historico.get("ultimo_update_id") or 0)
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    params: Dict[str, Any] = {
        "timeout": max(1, timeout_long_polling),
        "allowed_updates": json.dumps(["message", "edited_message"]),
    }
    if ultimo_id > 0:
        params["offset"] = ultimo_id + 1

    try:
        resp = requests.get(url, params=params, timeout=max(12, timeout_long_polling + 10))
        if resp.status_code != 200:
            logger.warning("getUpdates retornou HTTP %s: %s", resp.status_code, _mascarar_segredos(resp.text[:150]))
            return 0
        updates = resp.json().get("result") or []
    except Exception as exc:
        logger.warning("Aviso ao buscar getUpdates: %s", _mascarar_segredos(exc)[:120])
        return 0

    if _PRIMEIRO_POLL_SESSAO:
        _PRIMEIRO_POLL_SESSAO = False
        if not updates and ultimo_id > 0:
            try:
                r_probe = requests.get(url, params={"timeout": 0, "limit": 5}, timeout=8)
                if r_probe.status_code == 200:
                    up_probe = r_probe.json().get("result") or []
                    if up_probe:
                        max_probe = max(int(u.get("update_id") or 0) for u in up_probe if isinstance(u, dict))
                        if 0 < max_probe < ultimo_id:
                            logger.info("🔄 Auto-cura de offset Telegram (%d -> %d).", ultimo_id, max_probe - 1)
                            ultimo_id = 0
                            historico["ultimo_update_id"] = 0
                            updates = up_probe
            except Exception:
                pass

    if not updates:
        return 0

    respondidas = 0
    mudou_estado = False
    agora_ts = dt.datetime.now(dt.timezone.utc).timestamp()

    for upd in updates:
        if not isinstance(upd, dict):
            continue
        upd_id = int(upd.get("update_id") or 0)
        if upd_id > ultimo_id:
            ultimo_id = upd_id
            historico["ultimo_update_id"] = ultimo_id
            mudou_estado = True

        msg = upd.get("message") or upd.get("edited_message")
        if not isinstance(msg, dict):
            continue
        remetente = msg.get("from") or {}
        if remetente.get("is_bot"):
            continue

        msg_ts = float(msg.get("date") or 0)
        if msg_ts > 0 and (agora_ts - msg_ts) > 3600:
            continue

        texto = str(msg.get("text") or msg.get("caption") or "").strip()
        if not texto:
            continue

        chat_obj = msg.get("chat") or {}
        chat_id_msg = str(chat_obj.get("id") or "")
        msg_id = int(msg.get("message_id") or 0)
        user_id_str = str(remetente.get("id") or "")
        if not chat_id_msg:
            continue

        nome_user = str(remetente.get("first_name") or remetente.get("username") or "Trader").strip()

        convs = historico.setdefault("conversas_chat", {})
        sessao_chat = convs.setdefault(
            chat_id_msg,
            {"ultimo_ts": 0.0, "ultimo_simbolo": "", "aguardando_ativo_usuarios": {}, "mensagens": []},
        )
        mapa_aguardando: Dict[str, float] = sessao_chat.setdefault("aguardando_ativo_usuarios", {})
        ts_aguardando = float(mapa_aguardando.get(user_id_str) or 0.0)
        usuario_aguardando_ativo = (agora_ts - ts_aguardando) <= 180.0

        acionado, eh_reply_ao_bot = mensagem_mencionou_bot(
            msg,
            texto,
            bot_username=bot_username,
            usuario_aguardando_ativo=usuario_aguardando_ativo,
        )
        if APENAS_QUANDO_MENCIONADO and not acionado:
            continue

        hist_msgs = list(sessao_chat.get("mensagens") or [])
        valor_banca_user = extrair_valor_banca_da_mensagem(texto)

        logger.info("📩 Comando/Mensagem recebida [%s | user=%s]: '%s'", chat_id_msg, nome_user, texto[:100])

        # 1. Comando /start, /ajuda ou /menu
        if REGEX_COMANDO_START.search(texto):
            boas_vindas = (
                "📊 <b>Robô Magnata</b> ativo (Price Action + dados de 10 anos).\n"
                "Use <b>/sugestao</b>, <b>/analise TICKER</b> (ex: <b>/analise PETR4 15m</b>) ou pergunte marcando meu @."
            )
            if enviar_telegram_html(boas_vindas, chat_id=chat_id_msg, reply_to_message_id=msg_id):
                _registrar_turno_conversa(historico, chat_id_msg, nome_user, texto, boas_vindas)
                mudou_estado = True
                respondidas += 1
            continue

        # 2. Clicou em /analise sem ticker -> ForceReply automático
        if eh_comando_analise_sem_ativo(texto, bot_username=bot_username):
            mapa_aguardando[user_id_str] = agora_ts
            mudou_estado = True
            prompt_ativo = "Digite o ticker do ativo (ex: <b>PETR4</b>, <b>BTC</b>, <b>WIN</b>):"
            markup_reply = {
                "force_reply": True,
                "selective": True,
                "input_field_placeholder": "Ex: PETR4, BTC, WIN...",
            }
            enviar_telegram_html(
                prompt_ativo,
                chat_id=chat_id_msg,
                reply_to_message_id=msg_id,
                reply_markup=markup_reply,
            )
            respondidas += 1
            continue

        # 3. Verifica se o usuário pediu /sugestao ANTES de caçar ticker genérico
        eh_cmd_sugestao_explicito = bool(REGEX_COMANDO_RANKING.search(texto.lower()))
        ativo_pedido = (
            None
            if eh_cmd_sugestao_explicito
            else identificar_ativo_na_pergunta(
                texto,
                bot_username=bot_username,
                eh_resposta_ao_bot=eh_reply_ao_bot or usuario_aguardando_ativo,
            )
        )

        if usuario_aguardando_ativo and user_id_str in mapa_aguardando:
            mapa_aguardando.pop(user_id_str, None)
            mudou_estado = True

        eh_cmd_analise_explicito = bool(REGEX_COMANDO_CHAT.search(texto.lower()))
        eh_duvida_causal_ou_macro = bool(REGEX_PERGUNTA_CAUSAL_OU_MACRO.search(texto)) and not eh_cmd_sugestao_explicito
        periodo_hist = None if eh_cmd_sugestao_explicito else extrair_periodo_historico_da_pergunta(texto)

        # 3B. Consulta a Dados Passados / Candles Históricos (Intradiário quando disponível + Diário 10a + Macro)
        if periodo_hist is not None and not eh_cmd_analise_explicito:
            ativo_hist = ativo_pedido
            ultimo_simb_h = str(sessao_chat.get("ultimo_simbolo") or "")
            pergunta_so_macro = bool(
                re.search(r"\b(?:selic|ipca|infla[çc][ãa]o|copom|fomc|fed|treasur\w*|vix)\b", texto.lower())
            )
            if ativo_hist is None and eh_reply_ao_bot and ultimo_simb_h and not pergunta_so_macro:
                ativo_hist = identificar_ativo_na_pergunta(ultimo_simb_h, eh_resposta_ao_bot=True)

            try:
                painel_h = carregar_painel_macro_10_anos(forcar_atualizacao=False)
            except Exception:
                painel_h = None

            velas_nom_h: List[Tuple[float, float, float, float, float, float]] = []
            velas_adj_h: List[Tuple[float, float, float, float, float, float]] = []
            velas_intra_h: List[Tuple[float, float, float, float, float, float]] = []
            fonte_intra_h = ""
            tf_explicito_h = _extrair_timeframe_explicito(texto)
            p_hoje_h = 0.0

            if ativo_hist is not None:
                velas_adj_h, _ = obter_historico_10_anos(ativo_hist, ajustar_proventos=True)
                velas_nom_h, _ = obter_historico_10_anos(ativo_hist, ajustar_proventos=False)
                if velas_nom_h:
                    p_hoje_h = float(velas_nom_h[-1][4])

                if tf_explicito_h in ("5m", "15m", "30m", "1h", "4h"):
                    # Se o usuário pediu 1º ou último pregão de um mês e temos a data exata no diário,
                    # estreita a busca intradiária para aquele dia exato (evita baixar o mês inteiro!).
                    ts_i_intra, ts_f_intra = periodo_hist.ts_inicio, periodo_hist.ts_fim
                    if periodo_hist.eh_data_pontual and velas_nom_h:
                        rec_d = [v for v in velas_nom_h if periodo_hist.ts_inicio <= float(v[0]) <= periodo_hist.ts_fim]
                        if rec_d:
                            v_dia_ref = rec_d[0] if periodo_hist.selecao_pontual == "primeiro" else rec_d[-1]
                            d_ref = dt.datetime.fromtimestamp(float(v_dia_ref[0]), tz=dt.timezone.utc).date()
                            ts_i_intra = dt.datetime(d_ref.year, d_ref.month, d_ref.day, 0, 0, 0, tzinfo=TZ_BRT).timestamp()
                            ts_f_intra = dt.datetime(d_ref.year, d_ref.month, d_ref.day, 23, 59, 59, tzinfo=TZ_BRT).timestamp()

                    velas_intra_h, fonte_intra_h = obter_velas_historicas_periodo(
                        ativo=ativo_hist,
                        intervalo_str=tf_explicito_h,
                        ts_inicio=ts_i_intra,
                        ts_fim=ts_f_intra,
                        texto_original=texto,
                    )

            aviso_lim_h = _avaliar_limitacao_consulta_historica(
                texto=texto,
                periodo=periodo_hist,
                ativo=ativo_hist,
                tf_explicito=tf_explicito_h,
                tem_velas_intraday=bool(velas_intra_h),
                fonte_intraday=fonte_intra_h,
                agora_ts=agora_ts,
            )

            res_hist = consultar_dados_historicos_10a(
                periodo=periodo_hist,
                painel_macro=painel_h,
                simbolo=("WIN" if (fonte_intra_h and "WIN" in fonte_intra_h.upper()) else ("WDO" if (fonte_intra_h and "WDO" in fonte_intra_h.upper()) else (ativo_hist.simbolo if ativo_hist else ""))),
                screener=ativo_hist.screener if ativo_hist else "",
                moeda=ativo_hist.moeda if ativo_hist else "R$",
                casas_decimais=ativo_hist.casas_decimais if ativo_hist else 2,
                velas_nominais_10a=velas_nom_h,
                velas_ajustadas_10a=velas_adj_h,
                preco_atual_hoje=p_hoje_h,
                velas_intraday_periodo=velas_intra_h,
                intervalo_intraday=tf_explicito_h or "",
                fonte_intraday=fonte_intra_h,
                aviso_limitacao=aviso_lim_h,
            )
            if res_hist.encontrou_dados:
                resp_hist_html: Optional[str] = None
                if USAR_GEMINI_HIBRIDO_PERGUNTAS:
                    resp_hist_html = responder_consulta_historica_ou_macro_gemini(
                        pergunta_usuario=texto,
                        nome_usuario=nome_user,
                        contexto_factual=res_hist.contexto_factual_llm,
                        historico_mensagens_recentes=hist_msgs,
                    )
                if not resp_hist_html:
                    resp_hist_html = res_hist.card_html_deterministico

                if enviar_telegram_html(resp_hist_html, chat_id=chat_id_msg, reply_to_message_id=msg_id):
                    _registrar_turno_conversa(
                        historico,
                        chat_id_msg,
                        nome_user,
                        texto,
                        resp_hist_html,
                        ativo_hist.simbolo if ativo_hist else ultimo_simb_h,
                    )
                    mudou_estado = True
                    respondidas += 1
                    logger.info(
                        "🕰️ Consulta histórica/candle (%s | ativo=%s | intra=%d) respondida.",
                        periodo_hist.rotulo_periodo,
                        ativo_hist.simbolo if ativo_hist else "MACRO",
                        len(velas_intra_h),
                    )
                continue

        # 4. Comando /sugestao (ou pedido de sugestão de mercado)
        if not ativo_pedido:
            pedido_rec = (
                None
                if (eh_duvida_causal_ou_macro and not eh_cmd_sugestao_explicito and not REGEX_PEDIDO_RECOMENDACAO.search(texto.lower()))
                else identificar_pedido_recomendacao_ranking(texto, bot_username=bot_username)
            )
            if pedido_rec and eh_duvida_causal_ou_macro and not eh_cmd_sugestao_explicito and re.search(
                r"\b(?:por\s*qu[êe]|porque|pq|explica|caiu|caindo|subiu|subindo|selic|ipca|juros|fed|vix|candle|vela|barra)\b",
                texto.lower(),
            ):
                pedido_rec = None
            if pedido_rec:
                modalidade_rec, segmento_rec = pedido_rec
                quer_venda = bool(re.search(r"\b(?:venda|vendido|short|queda)\b", texto.lower()))
                pediu_outro = bool(re.search(r"\b(?:outr[oa]s?|mais|diferente|al[ée]m)\b", texto.lower()))
                ultimo_simb_mem = str(sessao_chat.get("ultimo_simbolo") or "").upper()
                excluir_set = {ultimo_simb_mem} if (pediu_outro and ultimo_simb_mem) else None

                logger.info("🏆 Executando /sugestao (%s - %s) para %s...", modalidade_rec, segmento_rec, nome_user)
                top_oportunidades = escanear_melhores_oportunidades(
                    modalidade=modalidade_rec,
                    segmento=segmento_rec,
                    top_n=3,
                    apenas_compra=not quer_venda,
                    excluir_simbolos=excluir_set,
                )
                resposta_html = formatar_painel_recomendacoes_html(
                    modalidade=modalidade_rec,
                    segmento=segmento_rec,
                    oportunidades=top_oportunidades,
                    nome_usuario=nome_user,
                )
                simb_foco = top_oportunidades[0][0].simbolo if top_oportunidades else ""
                snap_top1 = top_oportunidades[0][0] if top_oportunidades else None
                plano_top1 = top_oportunidades[0][1] if top_oportunidades else None
                if enviar_telegram_com_grafico(
                    resposta_html,
                    snap=snap_top1,
                    plano=plano_top1,
                    chat_id=chat_id_msg,
                    reply_to_message_id=msg_id,
                ):
                    _registrar_turno_conversa(historico, chat_id_msg, nome_user, texto, resposta_html, simb_foco)
                    mudou_estado = True
                    respondidas += 1
                    logger.info("✅ /sugestao enviada com gráfico real de %s.", simb_foco)
                continue

            ultimo_simb = str(sessao_chat.get("ultimo_simbolo") or "")
            pergunta_macro_geral = bool(
                re.search(r"\b(?:selic|ipca|infla[çc][ãa]o|copom|fomc|fed|treasur\w*|cen[áa]rio\s+macro)\b", texto.lower())
            )
            if eh_reply_ao_bot and ultimo_simb and not pergunta_macro_geral:
                ativo_pedido = identificar_ativo_na_pergunta(ultimo_simb, eh_resposta_ao_bot=True)

        # 4B. Dúvida Macro / Mercado Geral sem ticker específico
        if not ativo_pedido and eh_duvida_causal_ou_macro:
            ctx_macro_live, card_macro_live = montar_panorama_macro_mercado_ao_vivo()
            resp_macro_html: Optional[str] = None
            if USAR_GEMINI_HIBRIDO_PERGUNTAS:
                resp_macro_html = responder_consulta_historica_ou_macro_gemini(
                    pergunta_usuario=texto,
                    nome_usuario=nome_user,
                    contexto_factual=ctx_macro_live,
                    historico_mensagens_recentes=hist_msgs,
                )
            if not resp_macro_html:
                resp_macro_html = card_macro_live
            if enviar_telegram_html(resp_macro_html, chat_id=chat_id_msg, reply_to_message_id=msg_id):
                _registrar_turno_conversa(historico, chat_id_msg, nome_user, texto, resp_macro_html)
                mudou_estado = True
                respondidas += 1
                logger.info("🌐 Dúvida macro/mercado respondida para %s.", nome_user)
            continue

        if not ativo_pedido:
            ajuda_curta = "Envie <b>/sugestao</b>, <b>/analise TICKER</b> ou pergunte marcando meu @ (ex: <i>analise o candle de 15m de PETR4</i> ou <i>primeira barra de 15m do BTC em 01/02/2021</i>)."
            if enviar_telegram_html(ajuda_curta, chat_id=chat_id_msg, reply_to_message_id=msg_id):
                mudou_estado = True
                respondidas += 1
            continue

        # 5. Comando /analise ATIVO (Candles + Velas Reais + Backtest Causal + XGBoost Real OOS + Risco/Retorno)
        intervalo_pedido = extrair_intervalo_da_mensagem(texto)
        modalidade_pedido = detectar_modalidade_na_mensagem(texto)
        eh_pos_ativo = modalidade_pedido == "POSITION TRADE" or intervalo_pedido == "1w"
        eh_swing_ativo = (not eh_pos_ativo) and intervalo_pedido in ("4h", "1d")
        mult_atr_pedido = ATR_MULTIPLIER_POSITION if eh_pos_ativo else (ATR_MULTIPLIER_SWING if eh_swing_ativo else ATR_MULTIPLIER)
        mod_final = "POSITION TRADE" if eh_pos_ativo else ("SWING TRADE" if eh_swing_ativo else "DAY TRADE")

        logger.info("📈 Executando /analise %s (%s - %s) para %s...", ativo_pedido.simbolo, intervalo_pedido, mod_final, nome_user)
        snap = extrair_dados_tradingview(ativo_pedido, intervalo_pedido, enriquecer_mtf=True)
        if not snap:
            aviso_erro = f"Ticker <b>{html.escape(ativo_pedido.simbolo)}</b> não encontrado. Ex: <b>PETR4</b>, <b>BTC</b>, <b>WIN</b>, <b>WDO</b>."
            enviar_telegram_html(aviso_erro, chat_id=chat_id_msg, reply_to_message_id=msg_id)
            continue

        aprovado_pre, _ = pre_filtrar_confluencia_quant(snap)
        direcao_vies, status_vies = diagnosticar_direcao_sob_demanda(snap)
        plano_base = calcular_gestao_risco(
            preco_entrada=snap.preco_atual,
            atr=snap.atr,
            direcao=direcao_vies,
            multiplicador_atr=mult_atr_pedido,
            casas_decimais=snap.casas_decimais,
            modalidade=mod_final,
            moeda=snap.moeda,
            suporte_ref=snap.suporte_consolidado_1,
            resistencia_ref=snap.resistencia_consolidada_1,
        )
        q10 = analisar_padrao_10_anos(ativo_pedido, snap, plano_base)
        plano = resolver_plano_operacional_coerente(
            snap=snap,
            plano_base=plano_base,
            estrategia_gt=q10.estrategia_teoria_jogos,
            multiplicador_atr=mult_atr_pedido,
            modalidade=mod_final,
        )
        ok_geometria, motivo_san = validar_sanidade_sinal(snap, plano, q10=q10, exigir_vantagem_operacional=False)
        if not ok_geometria:
            logger.warning("[%s] Sanity check vetou plano operacional (%s); forçando modo neutro.", snap.simbolo, motivo_san)
            q10.estrategia_teoria_jogos = "⚪ FICAR DE FORA (Proteção Anti-Inversão)"
            q10.vantagem_estatistica = False
            q10.kelly_seguro_pct = 0.0

        deve_explicar_duvida = (not eh_cmd_analise_explicito or "?" in texto) and bool(
            eh_duvida_causal_ou_macro or eh_reply_ao_bot or valor_banca_user or REGEX_PEDIDO_CANDLE.search(texto)
        )
        usar_ia_nesta_msg = USAR_GEMINI_NO_CHAT or (USAR_GEMINI_HIBRIDO_PERGUNTAS and deve_explicar_duvida)
        resposta_html: Optional[str] = None
        if usar_ia_nesta_msg and deve_explicar_duvida:
            contexto_ativo = _resumir_ativo_para_conversa(snap, plano, aprovado_pre, status_vies, valor_banca_usuario=valor_banca_user)
            resposta_cand = conversar_como_trader_humano_gemini(
                pergunta_usuario=texto,
                nome_usuario=nome_user,
                contexto_dados_mercado=contexto_ativo,
                historico_mensagens_recentes=hist_msgs,
            )
            if resposta_cand:
                ok_llm, motivo_llm = _validar_fidelidade_resposta_llm(resposta_cand, snap, plano, q10=q10)
                if ok_llm:
                    resposta_html = resposta_cand
                else:
                    logger.warning("[%s] Resposta LLM rejeitada pelo validador pós-LLM (%s); usando card quant.", snap.simbolo, motivo_llm)

        if not resposta_html or len(resposta_html) > 950:
            auditoria_fb = gerar_auditoria_quant_fallback(snap, plano)
            resposta_html = formatar_resposta_analise_chat_html(snap, plano, auditoria_fb, status_vies, nome_usuario=nome_user)
            if eh_duvida_causal_ou_macro:
                nota_causal = "\n\n💡 " + gerar_explicacao_causal_deterministica(snap, plano)
                if len(resposta_html) + len(nota_causal) <= 980:
                    resposta_html += nota_causal
            if valor_banca_user and valor_banca_user > 0:
                resposta_html += "\n\n💰 " + html.escape(_calcular_simulacao_banca_usuario(snap, plano, valor_banca_user))

        if enviar_telegram_com_grafico(
            resposta_html,
            snap=snap,
            plano=plano,
            chat_id=chat_id_msg,
            reply_to_message_id=msg_id,
        ):
            _registrar_turno_conversa(historico, chat_id_msg, nome_user, texto, resposta_html, snap.simbolo)
            mudou_estado = True
            respondidas += 1
            logger.info("✅ /analise %s (%s | fonte=%s) enviada com gráfico real!", snap.simbolo, intervalo_pedido, snap.fonte_velas_reais or "TV")

    if mudou_estado:
        salvar_historico(historico)

    return respondidas


def executar_varredura_sinais(historico: Dict[str, Any], bot_username: str = "") -> int:
    b3_aberta = pregao_b3_aberto()
    enviados = 0
    eh_swing_padrao = TIMEFRAME_PADRAO in ("4h", "1d", "1w")
    mult_padrao = ATR_MULTIPLIER_SWING if eh_swing_padrao else ATR_MULTIPLIER
    mod_padrao = "SWING TRADE" if eh_swing_padrao else "DAY TRADE"

    ativos_ativos = tuple(a for a in WATCHLIST_PADRAO if not (a.apenas_pregao_b3 and not b3_aberta))
    pre_carregar_lote_tradingview(ativos_ativos, TIMEFRAME_PADRAO)

    for idx_ativo, ativo in enumerate(WATCHLIST_PADRAO):
        if idx_ativo > 0 and idx_ativo % 3 == 0:
            responder_perguntas_chat(historico, bot_username=bot_username, timeout_long_polling=1)
        if enviados >= MAX_SINAIS_POR_CICLO:
            break
        if ativo.apenas_pregao_b3 and not b3_aberta:
            continue

        snap = extrair_dados_tradingview(ativo, TIMEFRAME_PADRAO, enriquecer_mtf=True)
        if not snap:
            continue
        aprovado_pre, _ = pre_filtrar_confluencia_quant(snap)
        if not aprovado_pre:
            continue
        if sinal_em_cooldown(snap.simbolo, snap.direcao_preliminar, snap.intervalo, historico):
            continue

        plano_base_auto = calcular_gestao_risco(
            preco_entrada=snap.preco_atual,
            atr=snap.atr,
            direcao=snap.direcao_preliminar,
            multiplicador_atr=mult_padrao,
            casas_decimais=snap.casas_decimais,
            modalidade=mod_padrao,
            moeda=snap.moeda,
            suporte_ref=snap.suporte_consolidado_1,
            resistencia_ref=snap.resistencia_consolidada_1,
        )
        q10_auto = analisar_padrao_10_anos(ativo, snap, plano_base_auto)
        plano = resolver_plano_operacional_coerente(
            snap=snap,
            plano_base=plano_base_auto,
            estrategia_gt=q10_auto.estrategia_teoria_jogos,
            multiplicador_atr=mult_padrao,
            modalidade=mod_padrao,
        )
        ok_alerta, motivo_veto_san = validar_sanidade_sinal(
            snap, plano, q10=q10_auto, exigir_vantagem_operacional=True
        )
        if not ok_alerta:
            logger.info("[%s] Sinal automático bloqueado pela trava de sanidade: %s", snap.simbolo, motivo_veto_san)
            continue

        auditoria = auditar_sinal_com_gemini(snap, plano) or (
            gerar_auditoria_quant_fallback(snap, plano) if snap.score_quant_local >= 85 else None
        )
        if not auditoria or not auditoria.aprovado:
            continue

        msg_html = formatar_mensagem_sinal_html(snap, plano, auditoria)
        if enviar_telegram_com_grafico(msg_html, snap=snap, plano=plano):
            registrar_sinal_historico(historico, snap, plano, auditoria)
            salvar_historico(historico)
            enviados += 1

    return enviados


def executar_ciclo_daytrade() -> int:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.critical("Configure TELEGRAM_BOT_TOKEN e TELEGRAM_CHAT_ID nos Secrets do GitHub.")
        sys.exit(1)

    historico = carregar_historico()
    salvar_historico(historico)
    bot_username = obter_username_bot()

    responder_perguntas_chat(historico, bot_username=bot_username, timeout_long_polling=2)

    enviados = 0
    if VARREDURA_AUTOMATICA_ATIVA:
        enviados = executar_varredura_sinais(historico, bot_username=bot_username)
    else:
        logger.info(
            "⚡ Robô Magnata (@%s) pronto! Respondendo imediatamente aos comandos /sugestao e /analise.",
            bot_username or "OsMagnatasdaB3bot",
        )

    default_listen = "3000" if os.environ.get("GITHUB_ACTIONS") == "true" else "0"
    segundos_escuta = int(os.environ.get("CHAT_LISTEN_SECONDS", default_listen) or default_listen)
    if segundos_escuta > 0:
        logger.info(
            "🧬 Motor 24/7 ativo por %ds: minerando padrões de 10 anos em background (0 tokens) e escutando comandos...",
            segundos_escuta,
        )
        fim_ts = time.time() + segundos_escuta
        ultima_mineracao_ts = 0.0
        while time.time() < fim_ts:
            restante = int(fim_ts - time.time())
            if restante <= 2:
                break
            if (time.time() - ultima_mineracao_ts) >= 25.0:
                ultima_mineracao_ts = time.time()
                try:
                    minerar_lote_radar_10_anos(qtd_ativos=1)
                except Exception as exc:
                    logger.warning("Aviso no radar 10 anos background: %s", str(exc)[:100])
            restante = int(fim_ts - time.time())
            if restante <= 1:
                break
            responder_perguntas_chat(
                historico,
                bot_username=bot_username,
                timeout_long_polling=min(15, max(1, restante - 1)),
            )

    salvar_historico(historico)
    return enviados


if __name__ == "__main__":
    executar_ciclo_daytrade()
