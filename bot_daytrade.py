import copy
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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("RoboMagnataBot")


class _FiltroMascararSegredos(logging.Filter):
    """Impede que TELEGRAM_BOT_TOKEN ou GEMINI_API_KEY vazem em mensagens/tracebacks do urllib3/requests."""

    def filter(self, record: logging.LogRecord) -> bool:
        segredos = [
            s
            for s in (
                os.environ.get("TELEGRAM_BOT_TOKEN", ""),
                os.environ.get("GEMINI_API_KEY", ""),
                globals().get("TELEGRAM_BOT_TOKEN", ""),
                globals().get("GEMINI_API_KEY", ""),
            )
            if isinstance(s, str) and len(s.strip()) >= 12
        ]
        if not segredos:
            return True
        try:
            msg_renderizada = record.getMessage()
            for seg in segredos:
                msg_renderizada = msg_renderizada.replace(seg.strip(), "***SEGREDO_OCULTO***")
            record.msg = msg_renderizada
            record.args = ()
        except Exception:
            pass
        return True


logger.addFilter(_FiltroMascararSegredos())
for _h in logging.getLogger().handlers:
    _h.addFilter(_FiltroMascararSegredos())

_HTTP_SESSION: Any = requests.Session() if hasattr(requests, "Session") else None


def _http_get(url: str, **kwargs: Any) -> Any:
    if _HTTP_SESSION is not None and getattr(requests.get, "__module__", "").startswith("requests"):
        return _HTTP_SESSION.get(url, **kwargs)
    return requests.get(url, **kwargs)


def _http_post(url: str, **kwargs: Any) -> Any:
    if _HTTP_SESSION is not None and getattr(requests.post, "__module__", "").startswith("requests"):
        return _HTTP_SESSION.post(url, **kwargs)
    return requests.post(url, **kwargs)

# ==============================================================================
# 2. CONFIGURAÇÕES GERAIS E VARIÁVEIS DE AMBIENTE (GITHUB SECRETS)
# ==============================================================================
TELEGRAM_BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
TELEGRAM_GROUP_ID = (os.environ.get("TELEGRAM_GROUP_ID") or "").strip()
GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY") or "").strip().strip('"').strip("'")

HISTORICO_PATH = Path(os.environ.get("HISTORICO_ARQUIVO", "historico.json"))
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
# Por padrão NÃO gasta tokens de IA no chat (100% matemática local: 10 anos + Esperança Matemática + Teoria dos Jogos)
USAR_GEMINI_NO_CHAT = (os.environ.get("USE_GEMINI_CHAT") or "false").strip().lower() in (
    "1",
    "true",
    "sim",
    "yes",
)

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
_CACHE_TTL_SEGUNDOS = 60.0
_CACHE_10A_TTL_SEGUNDOS = 1800.0
_RADAR_PADROES_10A: Dict[str, Tuple[float, float, str, Any, Any, bool, str]] = {}
_IDX_CURSOR_RADAR_10A: int = 0
_ULTIMA_REQ_TV_TS: float = 0.0
_PRIMEIRO_POLL_SESSAO: bool = True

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
    AtivoMonitorado("META34", "BMFBOVESPA", "brazil", "R$", 2, False),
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
    "meta": AtivoMonitorado("META34", "BMFBOVESPA", "brazil", "R$", 2, False),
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
REGEX_INTENCAO_PERGUNTA = re.compile(
    r"(?:\?|o\s*que\s+(?:vc\s+|voc[êe]\s+)?acha|oque\s+acha|analis\w*|an[áa]lis\w*|avali\w*|"
    r"como\s+(?:est[áa]|t[áa]|ta)\b|gr[áa]fic\w*|setup|vale\s+a\s+pena|compensa|"
    r"compr\w*|vend\w*|subi\w*|sobe|cai\w*|alta|baixa|long|short|"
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
    rotulo_janela: str = "10.0 anos"
    total_velas_10a: int = 0
    ocorrencias_similares: int = 0
    amostra_suficiente: bool = True
    win_rate_pct: float = 50.0
    ganho_medio_r: float = 1.5
    perda_media_r: float = 1.0
    custo_operacional_r: float = 0.06
    esperanca_matematica_r: float = 0.0
    payoff_risco_retorno: float = 1.5
    win_rate_minimo_empate: float = 40.0
    prob_violinada_pct: float = 25.0
    estrategia_teoria_jogos: str = "⚪ FICAR DE FORA"
    modo_execucao: str = "FORA"
    utilidade_entrar_r: float = 0.0
    utilidade_pullback_r: float = 0.0
    kelly_seguro_pct: float = 0.0
    vantagem_estatistica: bool = False
    motivo_bloqueio: str = ""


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
    prob_alta_xgboost: float = 65.0
    sinal_xgboost: str = "ACUMULAÇÃO NO SUPORTE"
    fator_chave_xgboost: str = "Suporte Consolidado + Fibonacci 61.8%"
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
    tipo_entrada: str = "MERCADO"
    sinal_valido: bool = True
    motivo_invalidez: str = ""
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
    if s == "EURUSD":
        return "EURUSD=X"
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


def _agregar_velas_bloco(
    velas: List[Tuple[float, float, float, float, float, float]],
    fator: int,
    segundos_bloco: int = 14400,
) -> List[Tuple[float, float, float, float, float, float]]:
    """Agrupa velas alinhadas às fronteiras fixas do relógio UTC (ex.: 4h = 00h, 04h, 08h, 12h, 16h, 20h UTC)
    para eliminar 100% o efeito de repainting histórico quando novas velas de 1h entram.
    """
    if fator <= 1 or len(velas) < fator:
        return velas

    blocos: List[List[Tuple[float, float, float, float, float, float]]] = []
    if velas[0][0] >= 946684800.0 and segundos_bloco > 0:
        bucket_atual: Optional[int] = None
        bloco_corrente: List[Tuple[float, float, float, float, float, float]] = []
        for v in velas:
            b_id = int(v[0] // segundos_bloco)
            if bucket_atual is None or b_id == bucket_atual:
                bucket_atual = b_id
                bloco_corrente.append(v)
            else:
                blocos.append(bloco_corrente)
                bucket_atual = b_id
                bloco_corrente = [v]
        if bloco_corrente:
            blocos.append(bloco_corrente)
    else:
        for idx in range(0, len(velas), fator):
            blocos.append(velas[idx : idx + fator])

    agregadas: List[Tuple[float, float, float, float, float, float]] = []
    for b in blocos:
        if not b:
            continue
        ts0 = (int(b[0][0] // segundos_bloco) * float(segundos_bloco)) if (b[0][0] >= 946684800.0 and segundos_bloco > 0) else b[0][0]
        ab = b[0][1]
        ma = max(x[2] for x in b)
        mi = min(x[3] for x in b)
        fe = b[-1][4]
        vo = sum(x[5] for x in b)
        agregadas.append((ts0, ab, ma, mi, fe, vo))
    return agregadas


def _agregar_diario_em_semanal_utc(
    velas_1d: List[Tuple[float, float, float, float, float, float]],
) -> List[Tuple[float, float, float, float, float, float]]:
    """Agrupa 10 anos de velas diárias em semanas ISO reais (~520 barras semanais) sem misturar timeframes."""
    if len(velas_1d) < 10:
        return []
    semanas: List[Tuple[float, float, float, float, float, float]] = []
    chave_sem: Optional[Tuple[int, int]] = None
    bloco: List[Tuple[float, float, float, float, float, float]] = []
    for v in velas_1d:
        if v[0] >= 946684800.0:
            iso = dt.datetime.fromtimestamp(v[0], tz=dt.timezone.utc).isocalendar()
            k_iso = (int(iso[0]), int(iso[1]))
        else:
            k_iso = (0, len(semanas))
        if chave_sem is None or k_iso == chave_sem:
            chave_sem = k_iso
            bloco.append(v)
        else:
            semanas.append((bloco[0][0], bloco[0][1], max(x[2] for x in bloco), min(x[3] for x in bloco), bloco[-1][4], sum(x[5] for x in bloco)))
            chave_sem = k_iso
            bloco = [v]
    if bloco:
        semanas.append((bloco[0][0], bloco[0][1], max(x[2] for x in bloco), min(x[3] for x in bloco), bloco[-1][4], sum(x[5] for x in bloco)))
    return semanas


def _velas_estao_atualizadas(
    velas: List[Tuple[float, float, float, float, float, float]],
    intervalo_str: str = "1d",
) -> bool:
    """Rejeita feeds congelados/ativos deslistados verificando a idade da última vela."""
    if not velas:
        return False
    ult_ts = velas[-1][0]
    if ult_ts < 946684800.0:
        return True
    idade_seg = time.time() - ult_ts
    tf = (intervalo_str or "1d").lower().strip()
    max_idade = (14 * 86400) if tf in ("1d", "1w") else (6 * 86400)
    return idade_seg <= max_idade


def obter_velas_reais_mercado(
    ativo: AtivoMonitorado,
    intervalo_str: str = "1d",
    qtd: int = 250,
) -> Tuple[List[Tuple[float, float, float, float, float, float]], str]:
    """Busca >= 250 velas OHLCV 100% REAIS para convergência real da SMA 200, EMA 21, RSI(14) e ADX(14).
    JAMAIS gera velas falsas ou curvas senoidais genéricas.
    """
    tf = (intervalo_str or "1d").lower().strip()
    chave = f"{ativo.exchange}:{ativo.simbolo}:{tf}"
    agora_m = time.monotonic()
    if chave in _CACHE_VELAS_REAIS:
        ts_c, velas_c = _CACHE_VELAS_REAIS[chave]
        if (agora_m - ts_c) <= _CACHE_TTL_SEGUNDOS and len(velas_c) >= 15:
            return list(velas_c[-qtd:]), "CACHE_REAL"

    chave_10a = f"{ativo.exchange}:{ativo.simbolo}:10Y"
    if tf == "1d" and chave_10a in _CACHE_HISTORICO_10A:
        ts_10a, velas_10a_c, fonte_10a_c = _CACHE_HISTORICO_10A[chave_10a]
        if (agora_m - ts_10a) <= _CACHE_TTL_SEGUNDOS and len(velas_10a_c) >= 200:
            return list(velas_10a_c[-qtd:]), fonte_10a_c

    if not hasattr(requests, "get"):
        return [], ""

    velas: List[Tuple[float, float, float, float, float, float]] = []
    fonte = ""
    limite_busca = max(qtd, 250)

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
                    params={"symbol": ativo.simbolo.upper(), "interval": int_bin, "limit": min(1000, limite_busca)},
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
                    if len(velas) >= 20 and _velas_estao_atualizadas(velas, tf):
                        fonte = nome_f
                        break
                    velas.clear()
                elif resp.status_code in (418, 429):
                    logger.warning("Rate-limit HTTP %s em %s para %s", resp.status_code, nome_f, ativo.simbolo)
            except Exception as exc:
                logger.debug("Falha %s (%s): %s", nome_f, ativo.simbolo, str(exc)[:80])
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
                    params={"fsym": moeda_base, "tsym": "USDT", "limit": min(2000, limite_busca), "aggregate": agg_cc},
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
                    if len(velas) >= 20 and _velas_estao_atualizadas(velas, tf):
                        fonte = "CryptoCompare"
                    else:
                        velas.clear()
            except Exception as exc:
                logger.debug("Falha CryptoCompare (%s): %s", ativo.simbolo, str(exc)[:80])
                velas.clear()

    # 2. B3, MINI-ÍNDICE, DÓLAR, OURO, BDRs (e Fallback Cripto 3): Yahoo Finance v8 com janelas >= 250 velas
    if len(velas) < 20:
        yf_sym = _mapear_simbolo_yahoo(ativo)
        simbolos_yf = [yf_sym]
        if ativo.simbolo.upper() == "XAUUSD":
            simbolos_yf.append("XAUUSD=X")
        elif ativo.simbolo.upper() == "XAGUSD":
            simbolos_yf.append("XAGUSD=X")

        mapa_yf = {
            "5m": ("5m", "5d", 1),
            "15m": ("15m", "1mo", 1),
            "30m": ("30m", "1mo", 1),
            "1h": ("60m", "3mo", 1),
            "4h": ("60m", "6mo", 4),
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
                        params={"interval": yf_int, "range": yf_rng, "includePrePost": "false"},
                        headers=_HEADERS_NAVEGADOR,
                        timeout=8,
                    )
                    if resp_yf.status_code in (429, 403):
                        logger.warning("Aviso HTTP %s em %s (%s)", resp_yf.status_code, host_yf, sym_try)
                        continue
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

                    meta_yf = res0.get("meta") or {}
                    preco_live_yf = _num(meta_yf.get("regularMarketPrice"))
                    ts_live_yf = _num(meta_yf.get("regularMarketTime"))
                    if brutas and preco_live_yf > 0:
                        ult = brutas[-1]
                        mesmo_dia_ou_recente = (ts_live_yf <= 0) or (abs(ts_live_yf - ult[0]) <= 86400)
                        if mesmo_dia_ou_recente and abs(preco_live_yf - ult[4]) / max(ult[4], 1e-9) <= 0.12:
                            brutas[-1] = (
                                ult[0],
                                ult[1],
                                max(ult[2], preco_live_yf),
                                min(ult[3], preco_live_yf),
                                preco_live_yf,
                                ult[5],
                            )

                    processadas = _agregar_velas_bloco(brutas, fator_agg, segundos_bloco=14400) if fator_agg > 1 else brutas
                    if len(processadas) >= 15 and _velas_estao_atualizadas(processadas, tf):
                        velas = processadas
                        fonte = "Yahoo Finance"
                        break
                except Exception as exc:
                    logger.debug("Falha Yahoo (%s): %s", sym_try, str(exc)[:80])
                    velas.clear()

    # 3. Fallback Diário/Semanal Stooq CSV (250+ barras)
    if len(velas) < 15 and tf in ("1d", "1w"):
        s_up = ativo.simbolo.upper()
        stooq_sym = "^bvp" if s_up == "IBOV" else (f"{s_up.lower()}.br" if ativo.screener == "brazil" else s_up.lower())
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
                for ln in linhas_csv[-limite_busca:]:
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
                if len(velas) >= 15 and _velas_estao_atualizadas(velas, tf):
                    fonte = "Stooq Market Data"
                else:
                    velas.clear()
        except Exception as exc:
            logger.debug("Falha Stooq (%s): %s", stooq_sym, str(exc)[:80])
            velas.clear()

    if len(velas) >= 15:
        recorte = velas[-limite_busca:]
        _CACHE_VELAS_REAIS[chave] = (time.monotonic(), recorte)
        return list(recorte[-qtd:]), fonte

    return [], ""


def _calc_ema_serie(valores: List[float], periodo: int) -> List[float]:
    """Calcula EMA padrão (semente SMA(periodo) na posição periodo-1 e suavização exponencial dali em diante;
    se a série for menor que `periodo`, aplica recursão exponencial desde o índice 0 sem degenerar em SMA pura).
    """
    n = len(valores)
    if n == 0:
        return []
    if periodo <= 1 or n == 1:
        return list(valores)
    k = 2.0 / (periodo + 1.0)
    if n < periodo:
        ema = [valores[0]]
        for i in range(1, n):
            ema.append(valores[i] * k + ema[-1] * (1.0 - k))
        return ema

    ema = [0.0] * n
    soma = 0.0
    for i in range(periodo):
        soma += valores[i]
        ema[i] = soma / float(i + 1)
    for i in range(periodo, n):
        ema[i] = valores[i] * k + ema[i - 1] * (1.0 - k)
    return ema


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
) -> Tuple[List[Tuple[float, float, float, float, float, float]], str]:
    """Busca 10 ANOS completos de dados históricos reais ( ~2.520 a 3.650 velas diárias OHLCV )
    com cache de 30 minutos para alimentar o motor de padrões, Esperança Matemática e Teoria dos Jogos.
    """
    chave = f"{ativo.exchange}:{ativo.simbolo}:10Y"
    agora_m = time.monotonic()
    if chave in _CACHE_HISTORICO_10A:
        ts_c, velas_c, fonte_c = _CACHE_HISTORICO_10A[chave]
        if (agora_m - ts_c) <= _CACHE_10A_TTL_SEGUNDOS and len(velas_c) >= 40:
            return velas_c, fonte_c

    if not hasattr(requests, "get"):
        return [], ""

    velas: List[Tuple[float, float, float, float, float, float]] = []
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
                if resp_yf.status_code in (429, 403):
                    logger.warning("Aviso HTTP %s em %s (10Y %s)", resp_yf.status_code, host_yf, sym_try)
                    continue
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
                coletadas: List[Tuple[float, float, float, float, float, float]] = []
                for i in range(n_pts):
                    c = _num(closes[i])
                    if c <= 0:
                        continue
                    ts_i = _num(timestamps[i] if i < len(timestamps) else 0.0)
                    o = _num(opens[i], c)
                    h = max(_num(highs[i], c), o, c)
                    l = min(_num(lows[i], c), o, c)
                    v = _num(vols[i] if i < len(vols) else 0.0)
                    coletadas.append((ts_i, o, h, l, c, max(v, 0.0)))
                if len(coletadas) >= 40:
                    velas = coletadas
                    fonte = "Yahoo Finance 10Y"
                    break
            except Exception:
                velas.clear()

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
        _CACHE_HISTORICO_10A[chave] = (time.monotonic(), velas, fonte)
        return velas, fonte

    return [], ""


def obter_historico_backtest_coerente(
    ativo: AtivoMonitorado,
    intervalo_str: str,
    velas_atuais: Optional[List[Tuple[float, float, float, float, float, float]]] = None,
) -> Tuple[List[Tuple[float, float, float, float, float, float]], float, str]:
    """Garante coerência estrita de timeframe no backtest (JAMAIS mistura indicadores de 15m com velas de 1d!):
      - 1d: 10 anos de velas diárias reais (~2.520 a 3.650 barras)
      - 1w: 10 anos agregados em semanas ISO reais (~520 barras)
      - Intradiário (5m, 15m, 30m, 1h, 4h): histórico profundo no MESMO timeframe operacional
    Retorna (velas, anos_analisados, rotulo_janela).
    """
    tf = (intervalo_str or "1d").lower().strip()
    dias_ano = 365.25 if ativo.screener == "crypto" else 252.0

    if tf in ("1d", "1w"):
        velas_10a, _ = obter_historico_10_anos(ativo)
        if len(velas_10a) < 40 and velas_atuais and len(velas_atuais) >= 40:
            velas_10a = list(velas_atuais)
        if tf == "1w" and len(velas_10a) >= 50:
            velas_sem = _agregar_diario_em_semanal_utc(velas_10a)
            anos_w = round(min(10.0, max(0.2, len(velas_10a) / dias_ano)), 1)
            return velas_sem, anos_w, f"{anos_w:.1f} anos · 1W"
        anos_d = round(min(10.0, max(0.2, len(velas_10a) / dias_ano)), 1) if velas_10a else 0.0
        return velas_10a, anos_d, f"{anos_d:.1f} anos"

    # Timeframe intradiário: busca o máximo de barras reais no MESMO timeframe (até 1000 barras)
    velas_intra, _ = obter_velas_reais_mercado(ativo, tf, qtd=1000)
    if len(velas_intra) < 40 and velas_atuais and len(velas_atuais) >= 40:
        velas_intra = list(velas_atuais)
    if not velas_intra:
        return [], 0.0, f"0 barras ({tf.upper()})"

    if velas_intra[-1][0] > velas_intra[0][0] >= 946684800.0:
        dias_cobertos = max(1.0, (velas_intra[-1][0] - velas_intra[0][0]) / 86400.0)
    else:
        mapa_seg = {"5m": 300.0, "15m": 900.0, "30m": 1800.0, "1h": 3600.0, "4h": 14400.0}
        dias_cobertos = max(1.0, (len(velas_intra) * mapa_seg.get(tf, 900.0)) / 86400.0)

    anos_eq = round(min(10.0, dias_cobertos / 365.25), 2)
    if dias_cobertos >= 365.0:
        rotulo = f"{anos_eq:.1f} anos · {tf.upper()}"
    else:
        rotulo = f"{int(round(dias_cobertos))}d ({len(velas_intra)} velas {tf.upper()})"
    return velas_intra, anos_eq, rotulo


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

    # Perna estrutural ativa recente (prioriza as últimas 24 velas para evitar Fib distante fora do swing atual;
    # expande p/ 45 velas apenas se a janela curta estiver comprimida < 1.8 ATR)
    perna_curta = janela[-24:] if len(janela) >= 24 else janela
    amp_curta = max(v[2] for v in perna_curta) - min(v[3] for v in perna_curta)
    perna = perna_curta if amp_curta >= (1.8 * atr_s) else (janela[-45:] if len(janela) >= 45 else janela)

    idx_min = min(range(len(perna)), key=lambda k: perna[k][3])
    idx_max = max(range(len(perna)), key=lambda k: perna[k][2])
    fundo_perna = perna[idx_min][3]
    topo_perna = perna[idx_max][2]
    amp_fib = max(topo_perna - fundo_perna, atr_s * 1.5)
    piso_fib = max(10.0 ** (-max(casas, 2)), close * 0.02)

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
        f_ext_1618 = max(piso_fib, fundo_perna - 0.618 * amp_fib)

    # 2. Seleção simétrica de Suportes Reais abaixo do preço atual
    abaixo = sorted(
        [p for p in (*pivots_low, fundo_perna, f_382, f_500, f_618) if 0 < p <= close - (0.28 * atr_s)],
        reverse=True,
    )
    sup_1 = abaixo[0] if abaixo else max(piso_fib, min(fundo_perna, close - 1.2 * atr_s))
    if sup_1 >= close:
        sup_1 = max(piso_fib, close - 1.2 * atr_s)

    abaixo_2 = [p for p in (*pivots_low, fundo_perna, f_ext_1618) if 0 < p <= sup_1 - (0.5 * atr_s)]
    sup_2 = max(abaixo_2) if abaixo_2 else max(piso_fib * 0.5, sup_1 - 1.4 * atr_s)

    # 3. Seleção simétrica de Resistências Reais acima do preço atual
    acima = sorted(
        [p for p in (*pivots_high, topo_perna, f_382, f_500, f_618) if p >= close + (0.35 * atr_s)]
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

    # Se o TradingView também retornou cotação ao vivo consistente (mesma base sem split divergente), sincroniza o último tick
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

    casas = 4 if (close < 1.0 and ativo.casas_decimais == 2) else ativo.casas_decimais

    ema9_s = _calc_ema_serie(closes, 9)
    ema21_s = _calc_ema_serie(closes, 21)
    ema_9 = ema9_s[-1]
    ema_21 = ema21_s[-1]
    sma_50 = sum(closes[-min(50, len(closes)) :]) / float(min(50, len(closes)))
    if len(closes) >= 200:
        sma_200 = sum(closes[-200:]) / 200.0
    elif ind_tv and _num(ind_tv.get("SMA200")) > 0:
        sma_200 = _num(ind_tv.get("SMA200"))
    elif len(closes) >= 120:
        sma_200 = sum(closes) / float(len(closes))
    else:
        sma_200 = _calc_ema_serie(closes, 200)[-1]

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

    amp_vela = max(high - low, 1e-9)
    pavio_inf = (min(open_p, close) - low) / amp_vela
    pavio_sup = (high - max(open_p, close)) / amp_vela
    corpo_vela = abs(close - open_p) / amp_vela
    bw_pct = ((bb_up - bb_low) / close) if (bb_up > bb_low > 0) else 0.08

    if pavio_inf >= 0.42 and close >= open_p and (close - sup_1) <= 1.2 * atr_raw:
        padrao_vela = "MARTELO DE DEFESA COMPRADORA NO SUPORTE"
    elif close > open_p and corpo_vela >= 0.65 and close >= ema_9:
        padrao_vela = "BARRA DE FORÇA COMPRADORA"
    elif close < open_p and corpo_vela >= 0.65 and close <= ema_9:
        padrao_vela = "BARRA DE FORÇA VENDEDORA"
    elif 0 < bw_pct <= 0.032:
        padrao_vela = "COMPRESSÃO DE VOLATILIDADE"
    elif pavio_sup >= 0.45 and (res_1 - close) <= 1.0 * atr_raw:
        padrao_vela = "REJEIÇÃO VENDEDORA NA RESISTÊNCIA"
    else:
        padrao_vela = "NEGOCIAÇÃO NORMAL"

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
        velas_reais=list(velas[-65:]),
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
    """Constrói Snapshot tentando primeiro sincronizar com velas reais do mercado;
    se estiver em teste offline sem rede, usa os indicadores passados em `ind` (sem gerar gráfico falso).
    """
    velas_reais, fonte_v = obter_velas_reais_mercado(ativo, intervalo_str, qtd=250)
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

    casas = 4 if (close < 1.0 and ativo.casas_decimais == 2) else ativo.casas_decimais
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
            return copy.deepcopy(snap_salvo)

    # 1º Prioridade: >= 250 Velas 100% Reais (SMA 200 real!) + sincronia opcional com TradingView
    velas_reais, fonte_v = obter_velas_reais_mercado(ativo, intervalo_str, qtd=250)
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
            _CACHE_SNAPSHOT_CICLO[chave_cache] = (time.monotonic(), copy.deepcopy(snap))
            return snap

    if ind_tv:
        snap = _construir_snapshot_de_indicadores(ativo, intervalo_str, ind_tv, rec_tv)
        if snap:
            _CACHE_SNAPSHOT_CICLO[chave_cache] = (time.monotonic(), copy.deepcopy(snap))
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


def calcular_probabilidade_heuristica(snap: SnapshotIndicadores) -> Tuple[float, str, str]:
    """Score Heurístico Multi-Fator Local (avalia alinhamento S/R, Payoff, Médias, VWMA, ADX e Momentum na CPU)."""
    atr_s = max(snap.atr, snap.preco_atual * 0.01, 1e-9)
    dist_sup_atr = (snap.preco_atual - snap.suporte_consolidado_1) / atr_s if snap.suporte_consolidado_1 > 0 else 1.5
    dist_res_atr = (snap.resistencia_consolidada_1 - snap.preco_atual) / atr_s if snap.resistencia_consolidada_1 > 0 else 2.0

    contribuicoes: List[Tuple[float, str]] = []

    if 0.0 <= dist_sup_atr <= 1.25:
        w_sr = 0.85 + (0.15 if snap.toques_suporte >= 3 else 0.0)
        contribuicoes.append((w_sr, f"Defesa no Suporte ({snap.toques_suporte}x testado)"))
    elif dist_res_atr <= 0.60:
        w_sr = -0.65
        contribuicoes.append((w_sr, "Proximidade de Resistência"))
    else:
        w_sr = 0.25 if dist_res_atr > dist_sup_atr else -0.20
        contribuicoes.append((w_sr, "Meio de Canal S/R"))

    if snap.payoff_sr_real >= 2.0:
        contribuicoes.append((0.65, f"Assimetria {snap.payoff_sr_real:.1f}:1"))
    elif snap.payoff_sr_real >= 1.3:
        contribuicoes.append((0.30, f"Payoff {snap.payoff_sr_real:.1f}:1"))
    else:
        contribuicoes.append((-0.45, "Payoff Comprimido"))

    if snap.preco_atual >= snap.ema_9 >= snap.ema_21 and snap.preco_atual >= snap.sma_200:
        contribuicoes.append((0.75, "Alinhamento EMA9 > EMA21 > SMA200"))
    elif snap.preco_atual >= snap.ema_21:
        contribuicoes.append((0.35, "Acima da EMA 21"))
    elif snap.preco_atual >= snap.sma_200:
        contribuicoes.append((0.15, "Pullback acima da SMA200"))
    else:
        contribuicoes.append((-0.70, "Abaixo das Médias Estruturais"))

    if snap.vwma > 0 and snap.preco_atual >= snap.vwma:
        contribuicoes.append((0.55, "Fluxo VWMA Comprador"))
    else:
        contribuicoes.append((-0.40, "Fluxo VWMA Vendedor"))

    spread_di = snap.di_plus - snap.di_minus
    if spread_di >= 5.0 and snap.adx >= 20.0:
        contribuicoes.append((0.60, f"Dominância Compradora ADX {snap.adx:.0f}"))
    elif spread_di >= 0:
        contribuicoes.append((0.20, "DI+ Positivo"))
    else:
        contribuicoes.append((-0.55, "Dominância Vendedora DI-"))

    if 42.0 <= snap.rsi <= 66.0 and snap.macd_hist >= 0:
        contribuicoes.append((0.50, f"MACD Positivo + RSI {snap.rsi:.0f}"))
    elif snap.rsi < 36.0 and dist_sup_atr <= 1.2:
        contribuicoes.append((0.45, f"Sobrevenda no Suporte (RSI {snap.rsi:.0f})"))
    elif snap.rsi > 72.0:
        contribuicoes.append((-0.60, f"Sobrecompra Esticada (RSI {snap.rsi:.0f})"))
    else:
        contribuicoes.append((0.10 if snap.macd_hist >= 0 else -0.30, "Momentum Neutro"))

    if snap.tendencia_mtf_superior == "ALTA":
        contribuicoes.append((0.60, f"Âncora {snap.tf_superior.upper()} em Alta"))
    elif snap.tendencia_mtf_superior == "BAIXA":
        contribuicoes.append((-0.65, f"Âncora {snap.tf_superior.upper()} em Baixa"))

    logit_acumulado = 0.0
    for peso_arvore, _ in contribuicoes:
        prob_atual = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, logit_acumulado))))
        alvo_parcial = 1.0 if peso_arvore > 0 else 0.0
        grad_g = prob_atual - alvo_parcial
        hess_h = max(prob_atual * (1.0 - prob_atual), 0.05)
        passo_newton = (-grad_g / (hess_h + 1.0)) * abs(peso_arvore) * 2.2
        logit_acumulado += 0.55 * (peso_arvore + passo_newton)

    prob_final = round((1.0 / (1.0 + math.exp(-max(-4.5, min(4.5, logit_acumulado))))) * 100.0, 1)
    if prob_final >= 74.0:
        sinal_xgb = "CONFLUÊNCIA COMPRADORA FORTE"
    elif prob_final >= 60.0:
        sinal_xgb = "VIÉS COMPRADOR FAVORÁVEL"
    elif prob_final >= 45.0:
        sinal_xgb = "NEUTRO / AGUARDAR PULLBACK"
    else:
        sinal_xgb = "PRESSÃO VENDEDORA / SHORT"

    principais = sorted(contribuicoes, key=lambda x: abs(x[0]), reverse=True)[:2]
    fator_chave = " + ".join(desc for _, desc in principais) if principais else "Suporte + Fibonacci 61.8%"
    return prob_final, sinal_xgb, fator_chave


executar_ia_xgboost_grafico = calcular_probabilidade_heuristica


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
    snap.prob_alta_xgboost, snap.sinal_xgboost, snap.fator_chave_xgboost = executar_ia_xgboost_grafico(snap)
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

    spread_emas_pct = abs(snap.ema_9 - snap.ema_21) / max(snap.preco_atual, 1e-9)
    if spread_emas_pct < 0.0010 or (0 < snap.adx < 18.0):
        return vies, "LATERAL / AGUARDAR ROMPIMENTO"
    if "TESTANDO TETO" in snap.zona_sr_descricao or snap.rsi > 70.0:
        return vies, "ESTICADO NO TOPO / AGUARDAR PULLBACK"
    if snap.rsi < 30.0:
        return vies, "SOBREVENDA / AGUARDAR GATILHO"
    if vies == "COMPRA" and snap.tendencia_mtf_superior == "BAIXA":
        return "COMPRA", f"CONTRA TENDÊNCIA MACRO ({snap.tf_superior.upper()} EM BAIXA)"
    if vies == "VENDA" and snap.tendencia_mtf_superior == "ALTA":
        return "VENDA", f"CONTRA TENDÊNCIA MACRO ({snap.tf_superior.upper()} EM ALTA)"
    return vies, "AGUARDAR PULLBACK EM FIBONACCI / SUPORTE"


# ==============================================================================
# 4. GESTÃO MATEMÁTICA DE RISCO + BREAK-EVEN + DIMENSIONAMENTO DE LOTE
# ==============================================================================
def calcular_nivel_pullback_operacional(snap: SnapshotIndicadores, direcao: str) -> float:
    """Seleciona o preço exato de entrada limite no pullback/repique respeitando estritamente a direção:
      - COMPRA (Long): nível técnico ABAIXO da cotação atual (dentro de [close - 2.0*ATR, close - 0.12*ATR])
      - VENDA (Short): nível técnico ACIMA da cotação atual (dentro de [close + 0.12*ATR, close + 2.0*ATR])
    Jamais permite entrada no lado errado do preço ou nível desconectado (> 2.0 ATR).
    """
    close = snap.preco_atual
    atr = max(snap.atr, close * 0.005, 1e-9)
    casas = snap.casas_decimais
    dir_up = direcao.strip().upper()

    candidatos_brutos = [
        snap.fib_500,
        snap.fib_618,
        snap.fib_382,
        snap.ema_21,
        snap.ema_9,
        snap.suporte_consolidado_1 if dir_up == "COMPRA" else snap.resistencia_consolidada_1,
    ]

    if dir_up == "COMPRA":
        lim_min = max(10.0 ** (-max(casas, 2)), close - 2.0 * atr)
        lim_max = close - 0.12 * atr
        validos = [p for p in candidatos_brutos if lim_min <= p <= lim_max]
        alvo_ideal = close - 0.55 * atr
        escolhido = min(validos, key=lambda p: abs(p - alvo_ideal)) if validos else max(lim_min, alvo_ideal)
    else:
        lim_min = close + 0.12 * atr
        lim_max = close + 2.0 * atr
        validos = [p for p in candidatos_brutos if lim_min <= p <= lim_max]
        alvo_ideal = close + 0.55 * atr
        escolhido = min(validos, key=lambda p: abs(p - alvo_ideal)) if validos else min(lim_max, alvo_ideal)

    return round(escolhido, casas)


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
    tipo_entrada: str = "MERCADO",
) -> PlanoRisco:
    if preco_entrada <= 0 or atr <= 0 or not math.isfinite(preco_entrada) or not math.isfinite(atr):
        raise ValueError("Preço de entrada e ATR devem ser finitos e maiores que zero.")

    dir_norm = direcao.strip().upper()
    if dir_norm not in ("COMPRA", "VENDA"):
        raise ValueError(f"Direção inválida para cálculo de risco: {direcao}")

    mod_norm = modalidade.strip().upper()
    eh_position = "POSITION" in mod_norm
    eh_swing = "SWING" in mod_norm or eh_position
    piso_pct = 0.0120 if eh_position else (0.0080 if eh_swing else 0.0025)
    tick_min = 10.0 ** (-max(casas_decimais, 0))

    risco_atr = max(atr * multiplicador_atr, preco_entrada * piso_pct, tick_min * 2.0)

    if dir_norm == "COMPRA":
        if 0 < suporte_ref < preco_entrada and (preco_entrada - suporte_ref) <= (2.5 * atr):
            stop_estrutural = suporte_ref - (0.35 * atr)
            risco_r = max(preco_entrada - stop_estrutural, preco_entrada * piso_pct, tick_min * 2.0)
        else:
            risco_r = risco_atr
        risco_r = min(risco_r, preco_entrada * 0.45)
        stop_loss = max(tick_min, preco_entrada - risco_r)
        risco_r = max(preco_entrada - stop_loss, tick_min)
        alvo_1 = resistencia_ref if (resistencia_ref > preco_entrada + 0.9 * risco_r) else (preco_entrada + 1.5 * risco_r)
        alvo_2 = max(alvo_1 + 0.8 * risco_r, preco_entrada + 2.0 * risco_r, alvo_1 + tick_min)
        alvo_3 = max(alvo_2 + 1.0 * risco_r, preco_entrada + 3.0 * risco_r, alvo_2 + tick_min)
    else:
        if resistencia_ref > preco_entrada and (resistencia_ref - preco_entrada) <= (2.5 * atr):
            stop_estrutural = resistencia_ref + (0.35 * atr)
            risco_r = max(stop_estrutural - preco_entrada, preco_entrada * piso_pct, tick_min * 2.0)
        else:
            risco_r = risco_atr
        stop_loss = preco_entrada + risco_r
        piso_alvo1 = max(tick_min * 3.0, preco_entrada * 0.05)
        piso_alvo2 = max(tick_min * 2.0, preco_entrada * 0.03)
        piso_alvo3 = max(tick_min, preco_entrada * 0.015)

        if 0 < suporte_ref < (preco_entrada - 0.9 * risco_r):
            alvo_1_bruto = suporte_ref
        else:
            alvo_1_bruto = preco_entrada - 1.5 * risco_r
        alvo_1 = max(piso_alvo1, min(preco_entrada - tick_min * 3.0, alvo_1_bruto))
        alvo_2 = max(piso_alvo2, min(alvo_1 - tick_min, alvo_1 - 0.8 * risco_r, preco_entrada - 2.0 * risco_r))
        alvo_3 = max(piso_alvo3, min(alvo_2 - tick_min, alvo_2 - 1.0 * risco_r, preco_entrada - 3.0 * risco_r))

    ent_round = round(preco_entrada, casas_decimais)
    stop_round = round(stop_loss, casas_decimais)
    alvo_1_round = round(alvo_1, casas_decimais)
    alvo_2_round = round(alvo_2, casas_decimais)
    alvo_3_round = round(alvo_3, casas_decimais)

    risco_efetivo = abs(ent_round - stop_round)
    if risco_efetivo <= 0:
        risco_efetivo = max(risco_r, tick_min)
    risco_pct = (risco_efetivo / max(ent_round, 1e-9)) * 100.0

    capital_ref = 1000.0 if moeda == "US$" else 10000.0
    risco_max_1pct = capital_ref * 0.01
    qtd_bruta = risco_max_1pct / max(risco_efetivo, 1e-9)
    if moeda == "R$" and ent_round >= 2.0:
        qtd_sugerida = float(max(1, int(round(qtd_bruta))))
    else:
        qtd_sugerida = round(qtd_bruta, 3 if ent_round >= 10 else 2)
    exposicao_sugerida = round(qtd_sugerida * ent_round, 2)

    if eh_position:
        horizonte = "Semanas a Meses (Position Trade)"
        mod_label = "POSITION TRADE"
    elif eh_swing:
        horizonte = "3 a 15 dias úteis (Swing Trade)"
        mod_label = "SWING TRADE"
    else:
        horizonte = "Intradiário (Day Trade)"
        mod_label = "DAY TRADE"

    rr_1 = round(abs(alvo_1_round - ent_round) / max(risco_efetivo, 1e-9), 2)
    rr_2 = round(abs(alvo_2_round - ent_round) / max(risco_efetivo, 1e-9), 2)
    return PlanoRisco(
        direcao=dir_norm,
        entrada=ent_round,
        stop_loss=stop_round,
        risco_unitario=round(risco_efetivo, casas_decimais),
        risco_percentual=round(risco_pct, 2),
        alvo_1=alvo_1_round,
        alvo_2=alvo_2_round,
        alvo_3=alvo_3_round,
        rr_alvo_1=max(0.1, rr_1),
        rr_alvo_2=max(0.2, rr_2),
        tipo_entrada=tipo_entrada,
        gatilho_breakeven=alvo_1_round,
        modalidade=mod_label,
        horizonte_estimado=horizonte,
        capital_referencia=capital_ref,
        risco_max_1pct_capital=round(risco_max_1pct, 2),
        quantidade_sugerida_1pct=qtd_sugerida,
        exposicao_total_sugerida=exposicao_sugerida,
    )


def validar_integridade_sinal(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
) -> Tuple[bool, str]:
    """Trava obrigatória de segurança matemática e geométrica (Sanity Check Invariante) antes de qualquer disparo."""
    valores_criticos = (
        snap.preco_atual,
        snap.atr,
        plano.entrada,
        plano.stop_loss,
        plano.alvo_1,
        plano.alvo_2,
        plano.risco_unitario,
        plano.rr_alvo_1,
    )
    if any((not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0) for v in valores_criticos):
        motivo = "Valores numéricos inválidos (NaN/Inf/Zero) nos níveis do plano."
        plano.sinal_valido = False
        plano.motivo_invalidez = motivo
        return False, motivo

    if snap.velas_reais and not _velas_estao_atualizadas(snap.velas_reais, snap.intervalo):
        motivo = "Cotação histórica defasada/congelada na fonte de dados."
        plano.sinal_valido = False
        plano.motivo_invalidez = motivo
        return False, motivo

    if plano.direcao == "COMPRA":
        if not (0 < plano.stop_loss < plano.entrada < plano.alvo_1 < plano.alvo_2):
            motivo = (
                f"Incoerência geométrica LONG: exigido Stop ({plano.stop_loss}) < Entrada ({plano.entrada}) "
                f"< Alvo 1 ({plano.alvo_1}) < Alvo 2 ({plano.alvo_2})."
            )
            plano.sinal_valido = False
            plano.motivo_invalidez = motivo
            return False, motivo
        if plano.tipo_entrada == "LIMITE_PULLBACK" and plano.entrada > snap.preco_atual:
            motivo = f"Pullback de COMPRA ({plano.entrada}) acima da cotação atual ({snap.preco_atual})."
            plano.sinal_valido = False
            plano.motivo_invalidez = motivo
            return False, motivo
    elif plano.direcao == "VENDA":
        if not (plano.stop_loss > plano.entrada > plano.alvo_1 > plano.alvo_2 > 0):
            motivo = (
                f"Incoerência geométrica SHORT: exigido Stop ({plano.stop_loss}) > Entrada ({plano.entrada}) "
                f"> Alvo 1 ({plano.alvo_1}) > Alvo 2 ({plano.alvo_2})."
            )
            plano.sinal_valido = False
            plano.motivo_invalidez = motivo
            return False, motivo
        if plano.tipo_entrada == "LIMITE_PULLBACK" and plano.entrada < snap.preco_atual:
            motivo = f"Repique de VENDA/SHORT ({plano.entrada}) abaixo da cotação atual ({snap.preco_atual})."
            plano.sinal_valido = False
            plano.motivo_invalidez = motivo
            return False, motivo
    else:
        motivo = f"Direção desconhecida: {plano.direcao}"
        plano.sinal_valido = False
        plano.motivo_invalidez = motivo
        return False, motivo

    eh_day = "DAY" in plano.modalidade.upper()
    eh_cripto = snap.screener == "crypto"
    teto_risco_pct = (10.0 if eh_cripto else 6.0) if eh_day else (18.0 if eh_cripto else 15.0)
    if plano.risco_percentual > teto_risco_pct:
        motivo = f"Stop excessivamente largo ({plano.risco_percentual:.1f}% > limite seguro de {teto_risco_pct:.0f}%)."
        plano.sinal_valido = False
        plano.motivo_invalidez = motivo
        return False, motivo

    plano.sinal_valido = True
    plano.motivo_invalidez = ""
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


EV_MINIMO_OPERACIONAL_R = 0.15
RR_MINIMO_OPERACIONAL = 1.25


def _estimar_custo_operacional_em_r(snap: SnapshotIndicadores, risco_unitario: float) -> float:
    """Converte custos reais de ida+volta (taxas + spread + slippage) para fração do risco unitário R."""
    if snap.screener in ("forex", "cfd") or snap.simbolo == "IBOV":
        taxa_roundtrip = 0.0008
    elif snap.screener == "crypto":
        taxa_roundtrip = 0.0020
    else:
        taxa_roundtrip = 0.0016
    custo_fin = snap.preco_atual * taxa_roundtrip
    return round(min(0.45, max(0.04, custo_fin / max(risco_unitario, 1e-9))), 3)


def _copiar_plano_em_place(destino: PlanoRisco, origem: PlanoRisco) -> None:
    for campo in (
        "direcao",
        "entrada",
        "stop_loss",
        "risco_unitario",
        "risco_percentual",
        "alvo_1",
        "alvo_2",
        "alvo_3",
        "rr_alvo_1",
        "rr_alvo_2",
        "tipo_entrada",
        "sinal_valido",
        "motivo_invalidez",
        "gatilho_breakeven",
        "modalidade",
        "horizonte_estimado",
        "capital_referencia",
        "risco_max_1pct_capital",
        "quantidade_sugerida_1pct",
        "exposicao_total_sugerida",
    ):
        setattr(destino, campo, getattr(origem, campo))


def analisar_padrao_10_anos(
    ativo: AtivoMonitorado,
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
) -> ResultadoQuant10Anos:
    """Backtest Walk-Forward sem viés de look-ahead, sem truncamento e no mesmo timeframe operacional:
      1. Inicia somente após maturação real da SMA 200 (i >= 200 quando há histórico suficiente).
      2. Exige mesmo regime macro/EMAs (jamais preenche amostra com barras de tendência oposta).
      3. Contabiliza gaps reais de abertura além do Stop/Alvo (execução em `opens[j]`) e subtrai custos em R.
      4. Simula empiricamente no histórico tanto Entrada a Mercado (S1) quanto Ordem Limite no Pullback 0.35R (S2).
      5. Se S2 (Pullback) dominar, recalcula `plano` ancorado no preço real do pullback/repique e passa pela
         trava `validar_integridade_sinal`, impedindo qualquer inversão entre Entrada, Stop e Alvos.
    """
    nome_padrao = _classificar_nome_padrao_10a(snap, plano.direcao)
    eh_compra = plano.direcao == "COMPRA"
    mod_up = plano.modalidade.upper()
    mult_atr_padrao = (
        ATR_MULTIPLIER_POSITION
        if "POSITION" in mod_up
        else (ATR_MULTIPLIER_SWING if "SWING" in mod_up else ATR_MULTIPLIER)
    )
    piso_pct = 0.0120 if "POSITION" in mod_up else (0.0080 if "SWING" in mod_up else 0.0025)

    velas_bt, anos_reais, rotulo_janela = obter_historico_backtest_coerente(
        ativo, snap.intervalo, velas_atuais=snap.velas_reais
    )
    n = len(velas_bt)
    custo_r = _estimar_custo_operacional_em_r(snap, plano.risco_unitario)
    rr_padrao_bt = round(max(1.0, min(plano.rr_alvo_1, 3.0)), 2)

    resultados_mercado_r: List[float] = []
    resultados_pullback_r: List[float] = []
    qtd_violinadas = 0
    min_ocorrencias = 12 if n >= 260 else 6

    if n >= 55:
        opens_s = [v[1] for v in velas_bt]
        highs = [v[2] for v in velas_bt]
        lows = [v[3] for v in velas_bt]
        closes = [v[4] for v in velas_bt]

        ema9 = _calc_ema_serie(closes, 9)
        ema21 = _calc_ema_serie(closes, 21)
        rsi14 = _calc_rsi_wilder_serie(closes, 14)
        atr14 = _calc_atr_wilder_serie(highs, lows, closes, 14)

        pref = [0.0] * (n + 1)
        for i in range(n):
            pref[i + 1] = pref[i] + closes[i]
        sma200 = [
            (pref[i + 1] - pref[max(0, i + 1 - 200)]) / float(i + 1 - max(0, i + 1 - 200))
            for i in range(n)
        ]

        alvo_macro = 1 if snap.preco_atual >= snap.sma_200 else -1
        alvo_emas = 1 if snap.ema_9 >= snap.ema_21 else -1
        alvo_rsi = snap.rsi
        amp_atual = max(snap.fib_topo - snap.fib_fundo, snap.atr * 2.0, 1e-9)
        alvo_pos = (
            max(0.0, min(1.0, (snap.preco_atual - snap.fib_fundo) / amp_atual))
            if snap.fib_topo > snap.fib_fundo > 0
            else 0.5
        )
        alvo_dist_ema = (snap.preco_atual - snap.ema_21) / max(snap.atr, 1e-9)

        horizonte_fwd = 12 if snap.intervalo in ("1d", "1w") else 16
        inicio_scan = 200 if n >= 250 else max(30, n // 4)
        fim_scan = max(inicio_scan + 1, n - horizonte_fwd - 1)
        espacamento = 5 if n >= 250 else 3

        indices_escolhidos: List[int] = []
        for i in range(inicio_scan, fim_scan):
            macro_i = 1 if closes[i] >= sma200[i] else -1
            emas_i = 1 if ema9[i] >= ema21[i] else -1
            if macro_i != alvo_macro or emas_i != alvo_emas:
                continue

            j0 = max(0, i - 44)
            max_45 = max(highs[j0 : i + 1])
            min_45 = min(lows[j0 : i + 1])
            pos_i = (closes[i] - min_45) / max(max_45 - min_45, atr14[i], 1e-9)
            dist_ema_i = (closes[i] - ema21[i]) / max(atr14[i], 1e-9)

            diff_rsi = abs(rsi14[i] - alvo_rsi) / 50.0
            diff_pos = abs(pos_i - alvo_pos) * 0.90
            diff_dema = min(1.5, abs(dist_ema_i - alvo_dist_ema) / 3.0)
            dist_total = (0.45 * diff_rsi) + (0.45 * diff_pos) + (0.30 * diff_dema)

            if dist_total <= 0.46 and (not indices_escolhidos or (i - indices_escolhidos[-1]) >= espacamento):
                indices_escolhidos.append(i)

        for idx in indices_escolhidos:
            ent = closes[idx]
            r_unit = max(atr14[idx] * mult_atr_padrao, ent * piso_pct)
            stop_px = (ent - r_unit) if eh_compra else (ent + r_unit)
            alvo_px = (ent + rr_padrao_bt * r_unit) if eh_compra else max(ent * 0.02, ent - rr_padrao_bt * r_unit)

            # --- Simulação Walk-Forward S1: Entrada imediata a mercado (com execução real de Gaps!) ---
            mae_r = 0.0
            res_s1_bruto: Optional[float] = None
            for j in range(idx + 1, min(n, idx + horizonte_fwd + 1)):
                op_j, hi_j, lo_j = opens_s[j], highs[j], lows[j]
                if eh_compra:
                    if op_j <= stop_px:
                        res_s1_bruto = (op_j - ent) / r_unit
                        break
                    if op_j >= alvo_px:
                        res_s1_bruto = (op_j - ent) / r_unit
                        break
                    if lo_j <= stop_px:
                        res_s1_bruto = -1.0
                        break
                    mae_r = max(mae_r, (ent - lo_j) / r_unit)
                    if hi_j >= alvo_px:
                        res_s1_bruto = rr_padrao_bt
                        break
                else:
                    if op_j >= stop_px:
                        res_s1_bruto = (ent - op_j) / r_unit
                        break
                    if op_j <= alvo_px:
                        res_s1_bruto = (ent - op_j) / r_unit
                        break
                    if hi_j >= stop_px:
                        res_s1_bruto = -1.0
                        break
                    mae_r = max(mae_r, (hi_j - ent) / r_unit)
                    if lo_j <= alvo_px:
                        res_s1_bruto = rr_padrao_bt
                        break

            if res_s1_bruto is None:
                fim_j = min(n - 1, idx + horizonte_fwd)
                res_s1_bruto = ((closes[fim_j] - ent) if eh_compra else (ent - closes[fim_j])) / r_unit

            res_s1_liq = round(res_s1_bruto - custo_r, 4)
            resultados_mercado_r.append(res_s1_liq)
            if res_s1_liq > 0 and mae_r >= 0.35:
                qtd_violinadas += 1

            # --- Simulação Walk-Forward S2: Ordem Limite em Pullback/Repique de 0.35R (janela de 3 barras) ---
            ent_pb = (ent - 0.35 * r_unit) if eh_compra else (ent + 0.35 * r_unit)
            r_pb = max(abs(ent_pb - stop_px), r_unit * 0.5)
            bar_fill: Optional[int] = None
            for j_fill in range(idx + 1, min(n, idx + 4)):
                if eh_compra:
                    if highs[j_fill] >= alvo_px and lows[j_fill] > ent_pb:
                        break
                    if lows[j_fill] <= ent_pb:
                        bar_fill = j_fill
                        break
                else:
                    if lows[j_fill] <= alvo_px and highs[j_fill] < ent_pb:
                        break
                    if highs[j_fill] >= ent_pb:
                        bar_fill = j_fill
                        break

            if bar_fill is None:
                resultados_pullback_r.append(0.0)
            else:
                res_pb_bruto: Optional[float] = None
                if (eh_compra and lows[bar_fill] <= stop_px) or (not eh_compra and highs[bar_fill] >= stop_px):
                    res_pb_bruto = -1.0
                else:
                    for j2 in range(bar_fill + 1, min(n, idx + horizonte_fwd + 1)):
                        op2, hi2, lo2 = opens_s[j2], highs[j2], lows[j2]
                        if eh_compra:
                            if op2 <= stop_px:
                                res_pb_bruto = (op2 - ent_pb) / r_pb
                                break
                            if lo2 <= stop_px:
                                res_pb_bruto = -1.0
                                break
                            if hi2 >= alvo_px:
                                res_pb_bruto = (max(op2, alvo_px) - ent_pb) / r_pb
                                break
                        else:
                            if op2 >= stop_px:
                                res_pb_bruto = (ent_pb - op2) / r_pb
                                break
                            if hi2 >= stop_px:
                                res_pb_bruto = -1.0
                                break
                            if lo2 <= alvo_px:
                                res_pb_bruto = (ent_pb - min(op2, alvo_px)) / r_pb
                                break
                if res_pb_bruto is None:
                    fim_j2 = min(n - 1, idx + horizonte_fwd)
                    res_pb_bruto = ((closes[fim_j2] - ent_pb) if eh_compra else (ent_pb - closes[fim_j2])) / r_pb
                resultados_pullback_r.append(round(res_pb_bruto - custo_r, 4))

    ocorrencias = len(resultados_mercado_r)
    amostra_ok = ocorrencias >= min_ocorrencias

    if ocorrencias > 0:
        wins = [r for r in resultados_mercado_r if r > 0.0]
        losses = [abs(r) for r in resultados_mercado_r if r < 0.0]
        p_win = len(wins) / float(ocorrencias)
        avg_win_r = round(sum(wins) / float(len(wins)), 2) if wins else rr_padrao_bt
        avg_loss_r = round(sum(losses) / float(len(losses)), 2) if losses else 1.0
        ev_mercado_r = round(sum(resultados_mercado_r) / float(ocorrencias), 2)
        u_pullback = round(sum(resultados_pullback_r) / float(len(resultados_pullback_r)), 2)
        prob_violinada = round((qtd_violinadas / float(max(len(wins), 1))) * 100.0, 1)
    else:
        p_win = 0.0
        avg_win_r = rr_padrao_bt
        avg_loss_r = 1.0
        ev_mercado_r = 0.0
        u_pullback = 0.0
        prob_violinada = 0.0

    wr_pct = round(p_win * 100.0, 1)
    wr_min_empate = round((avg_loss_r / max(avg_win_r + avg_loss_r, 1e-9)) * 100.0, 1)

    esticado_ou_lateral = (
        (0 < snap.adx < 18.0)
        or ("TESTANDO TETO" in snap.zona_sr_descricao and eh_compra)
        or ("APOIADO EM SUPORTE" in snap.zona_sr_descricao and not eh_compra)
        or ("ESTICADO" in snap.tipo_setup)
        or ("SOBREVENDA" in snap.tipo_setup and not eh_compra)
        or (eh_compra and snap.rsi > 70.0)
        or (not eh_compra and snap.rsi < 30.0)
    )
    u_entrar = ev_mercado_r
    ok_geom_mercado, motivo_geom_mercado = validar_integridade_sinal(snap, plano)

    # Decisão por Teoria dos Jogos (Equilíbrio Dominante com piso estrito EV_líquido >= +0.15R e trava geométrica!)
    modo_exec = "FORA"
    motivo_bloq = ""
    ev_exibido = ev_mercado_r

    if not amostra_ok:
        estrategia_gt = f"⚪ FICAR DE FORA (Amostra Insuficiente: {ocorrencias} casos)"
        motivo_bloq = f"Amostra histórica insuficiente ({ocorrencias} < {min_ocorrencias})."
    elif max(u_entrar, u_pullback) < EV_MINIMO_OPERACIONAL_R:
        estrategia_gt = "⚪ FICAR DE FORA (Sem Vantagem Matemática)"
        motivo_bloq = f"Esperança matemática líquida insuficiente ({ev_mercado_r:+.2f}R < +{EV_MINIMO_OPERACIONAL_R:.2f}R)."
    elif 0 < snap.adx < 17.0 and u_entrar < 0.22:
        estrategia_gt = "⚪ FICAR DE FORA (Mercado Lateral)"
        motivo_bloq = f"ADX fraco ({snap.adx:.1f}) sem tendência."
    elif (
        ok_geom_mercado
        and plano.rr_alvo_1 >= RR_MINIMO_OPERACIONAL
        and u_entrar >= EV_MINIMO_OPERACIONAL_R
        and u_entrar >= u_pullback
        and not esticado_ou_lateral
    ):
        modo_exec = "MERCADO"
        ev_exibido = u_entrar
        estrategia_gt = (
            "🟢 COMPRA AGORA (Estratégia Dominante)"
            if eh_compra
            else "🔴 VENDA / SHORT AGORA (Estratégia Dominante)"
        )
    elif u_pullback >= EV_MINIMO_OPERACIONAL_R:
        # Recalcula TODO o PlanoRisco ancorado no preço real do pullback/repique e valida geometria!
        preco_pb = calcular_nivel_pullback_operacional(snap, plano.direcao)
        plano_pb = calcular_gestao_risco(
            preco_entrada=preco_pb,
            atr=snap.atr,
            direcao=plano.direcao,
            multiplicador_atr=mult_atr_padrao,
            casas_decimais=snap.casas_decimais,
            modalidade=plano.modalidade,
            moeda=snap.moeda,
            suporte_ref=snap.suporte_consolidado_1,
            resistencia_ref=snap.resistencia_consolidada_1,
            tipo_entrada="LIMITE_PULLBACK",
        )
        ok_pb, motivo_pb = validar_integridade_sinal(snap, plano_pb)
        if ok_pb and plano_pb.rr_alvo_1 >= RR_MINIMO_OPERACIONAL:
            _copiar_plano_em_place(plano, plano_pb)
            modo_exec = "LIMITE_PULLBACK"
            ev_exibido = u_pullback
            estrategia_gt = (
                "🟡 COMPRA LIMITE NO PULLBACK (Anti-Violinada)"
                if eh_compra
                else "🟡 VENDA LIMITE NO REPIQUE (Short Anti-Violinada)"
            )
        else:
            estrategia_gt = "⚪ FICAR DE FORA (Risco/Stop Fora do Limite)"
            motivo_bloq = motivo_pb if not ok_pb else f"Risco/Retorno comprimido ({plano_pb.rr_alvo_1:.2f} < {RR_MINIMO_OPERACIONAL})."
    else:
        estrategia_gt = "⚪ FICAR DE FORA (Risco/Retorno Desfavorável)"
        motivo_bloq = motivo_geom_mercado if not ok_geom_mercado else "Preço esticado sem vantagem no pullback."

    rr_final = round(plano.rr_alvo_1, 2)
    snap.payoff_sr_real = rr_final
    tem_vantagem = modo_exec in ("MERCADO", "LIMITE_PULLBACK") and plano.sinal_valido and ev_exibido >= EV_MINIMO_OPERACIONAL_R

    if tem_vantagem and avg_win_r > 0 and avg_loss_r > 0:
        f_kelly_full = max(0.0, ev_exibido / max(avg_win_r * max(avg_loss_r, 1.0), 0.5))
        kelly_seguro = round(min(3.0, 0.25 * f_kelly_full * 100.0), 2)
    else:
        kelly_seguro = 0.0

    res_quant = ResultadoQuant10Anos(
        nome_padrao=nome_padrao,
        anos_analisados=anos_reais,
        rotulo_janela=rotulo_janela,
        total_velas_10a=n,
        ocorrencias_similares=ocorrencias,
        amostra_suficiente=amostra_ok,
        win_rate_pct=wr_pct,
        ganho_medio_r=avg_win_r,
        perda_media_r=avg_loss_r,
        custo_operacional_r=custo_r,
        esperanca_matematica_r=ev_exibido,
        payoff_risco_retorno=rr_final,
        win_rate_minimo_empate=wr_min_empate,
        prob_violinada_pct=prob_violinada,
        estrategia_teoria_jogos=estrategia_gt,
        modo_execucao=modo_exec,
        utilidade_entrar_r=u_entrar,
        utilidade_pullback_r=u_pullback,
        kelly_seguro_pct=kelly_seguro,
        vantagem_estatistica=tem_vantagem,
        motivo_bloqueio=motivo_bloq,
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
    if not plano.sinal_valido or (q is not None and not q.vantagem_estatistica):
        ev_pen = (q.esperanca_matematica_r * 30.0) if q else -20.0
        return round(snap.score_quant_local - 80.0 + ev_pen, 2)

    ev_pts = (q.esperanca_matematica_r * 60.0) if q else 0.0
    gt_pts = (
        30.0
        if (q and q.modo_execucao == "MERCADO")
        else (14.0 if (q and q.modo_execucao == "LIMITE_PULLBACK") else -50.0)
    )
    rr_pts = min(24.0, plano.rr_alvo_1 * 9.0) if plano.rr_alvo_1 >= RR_MINIMO_OPERACIONAL else -25.0
    sr_pts = (
        14.0
        if ("APOIADO EM SUPORTE" in snap.zona_sr_descricao and plano.direcao == "COMPRA")
        else (
            14.0
            if ("TESTANDO TETO" in snap.zona_sr_descricao and plano.direcao == "VENDA")
            else (10.0 if "ROMPENDO" in snap.zona_sr_descricao else 0.0)
        )
    )
    return round(snap.score_quant_local + (22.0 if aprovado_pre else 0.0) + ev_pts + gt_pts + rr_pts + sr_pts, 2)


def minerar_lote_radar_10_anos(qtd_ativos: int = 2) -> int:
    """Minera silenciosamente em background padrões em dados de 10 anos (0 tokens gastos, 0 spam no chat),
    mantendo os melhores setups de Esperança Matemática + Teoria dos Jogos prontos na memória 24/7!
    """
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
            resp = _http_get(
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
        "plano_risco": asdict(plano),
    }
    prompt = (
        f"Audite tecnicamente este setup real:\n{json.dumps(payload_ind, ensure_ascii=False)}\n"
        "Retorne APENAS JSON com: aprovado (bool), nota_confluencia (0-100), regime_mercado, "
        "racional_tecnico (2 frases curtas sem citar IA), alerta_risco (1 frase), motivo_veto."
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 800, "responseMimeType": "application/json"},
    }
    for modelo in modelos:
        try:
            resp = _http_post(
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
_STOPWORDS_PT_TICKER: Set[str] = {
    "5M", "15M", "30M", "1H", "4H", "1D", "1W", "D1", "W1", "H1", "H4", "M5", "M15", "M30",
    "SWING", "DAY", "DAYTRADE", "POSITION", "POSITIONTRADE", "ANALISE", "ANALISAR", "SUGESTAO", "SUGERIR",
    "OI", "OLA", "OPA", "FALA", "BOM", "BOA", "DIA", "TARDE", "NOITE", "TUDO", "BEM",
    "QUAL", "QUAIS", "QUERO", "TEM", "TENHO", "COMO", "ESTA", "HOJE", "AGORA", "MAIS", "OUTRO", "OUTRA", "OUTROS",
    "MELHOR", "MELHORES", "ATIVO", "ATIVOS", "ACAO", "ACOES", "CRIPTO", "MOEDA", "MERCADO", "OPCAO", "TRADE",
    "COMPRA", "COMPRAR", "VENDA", "VENDER", "LONG", "SHORT", "ALTA", "BAIXA", "QUEDA", "SUBIR", "CAIR",
    "REAIS", "DOLAR", "DOLARES", "MIL", "CONTO", "PILAS", "BANCA", "CAPITAL", "APORTE", "VALOR", "LOTE",
    "STOP", "ALVO", "ALVOS", "FIB", "GRAFICO", "SETUP", "SINAL", "CALL", "CALLS", "ROBO", "BOT", "MAGNATA",
    "PARA", "PRA", "POR", "COM", "SEM", "QUE", "UMA", "UNS", "DAS", "DOS", "NOS", "NAS", "SIM", "NAO", "AJUDA", "MENU", "START",
}


def _extrair_intervalo_explicito(texto: str) -> Optional[str]:
    t = (texto or "").lower()
    for padrao, tf in (
        (r"\b(?:5\s*m|5\s*min|m5)\b", "5m"),
        (r"\b(?:15\s*m|15\s*min|m15)\b", "15m"),
        (r"\b(?:30\s*m|30\s*min|m30)\b", "30m"),
        (r"\b(?:1\s*h|60\s*m|60\s*min|h1)\b", "1h"),
        (r"\b(?:4\s*h|h4)\b", "4h"),
        (r"\b(?:1\s*d|di[áa]rio|d1)\b", "1d"),
        (r"\b(?:1\s*w|semanal|w1)\b", "1w"),
    ):
        if re.search(padrao, t):
            return tf
    return None


def detectar_modalidade_na_mensagem(texto: str) -> str:
    t = (texto or "").lower()
    tf_exp = _extrair_intervalo_explicito(t)

    # Palavras explícitas de modalidade têm prioridade máxima
    if re.search(r"(?:/position\b|\bposition\s*trade\b|\bpositiontrade\b|\blongo\s+prazo\b|\bacumular\b|\bpouca\s+grana\b|\bfracion[áa]rio\b)", t):
        return "POSITION TRADE"
    if re.search(r"\b(?:swing\s*trade|swingtrade)\b", t):
        return "SWING TRADE"
    if re.search(r"\b(?:day\s*trade|daytrade|intradi[áa]rio|scalp\w*)\b", t):
        return "DAY TRADE"

    # Se o usuário informou um timeframe explícito (ex: "/analise WIN 1d"), respeita o timeframe!
    if tf_exp == "1w":
        return "POSITION TRADE"
    if tf_exp in ("4h", "1d"):
        return "SWING TRADE"
    if tf_exp in ("5m", "15m", "30m", "1h"):
        return "DAY TRADE"

    if re.search(r"\b(?:mini\s*[íi]ndice|mini\s*d[óo]lar|winfut|wdofut|\bwin\b|\bwdo\b|contrato\w*)\b", t):
        return "DAY TRADE"
    if re.search(r"\bposition\b", t):
        return "POSITION TRADE"
    return "SWING TRADE"


def extrair_intervalo_da_mensagem(texto: str) -> str:
    tf_exp = _extrair_intervalo_explicito(texto)
    if tf_exp:
        return tf_exp
    if detectar_modalidade_na_mensagem(texto) == "DAY TRADE":
        return "15m"
    return "1d"


def eh_comando_analise_sem_ativo(texto: str, bot_username: str = "") -> bool:
    """Detecta quando o usuário clicou em /analise no menu do Telegram sem digitar o código do ativo junto."""
    if not texto or not REGEX_COMANDO_CHAT.search(texto.strip()):
        return False
    ativo = identificar_ativo_na_pergunta(
        texto,
        bot_username=bot_username,
        eh_resposta_ao_bot=True,
        permitir_cripto_generico=True,
    )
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


def identificar_ativo_na_pergunta(
    texto: str,
    bot_username: str = "",
    eh_resposta_ao_bot: bool = False,
    permitir_cripto_generico: bool = False,
) -> Optional[AtivoMonitorado]:
    if not texto:
        return None

    # Remove eventual @NomedoBot do texto antes de procurar tickers (evita confundir "B3" dentro de @OsMagnatasdaB3bot!)
    texto_sem_bot = re.sub(r"@[A-Za-z0-9_]+", " ", texto)
    if bot_username:
        texto_sem_bot = re.sub(re.escape(bot_username), " ", texto_sem_bot, flags=re.IGNORECASE)

    t_up = texto_sem_bot.upper()
    t_low = texto_sem_bot.lower()
    qtd_palavras = len(t_low.split())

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

    # Inferência genérica de ticker cripto curto (ex: "/analise PEPE" ou resposta "PEPE" ao prompt)
    # SOMENTE quando houve comando /analise explícito ou prompt aguardando ticker, filtrando palavras em português!
    if eh_comando or permitir_cripto_generico:
        limpo = REGEX_COMANDO_CHAT.sub("", t_up).strip()
        tokens = [
            tok
            for tok in re.findall(r"[A-Z0-9]{2,10}", limpo)
            if tok not in _STOPWORDS_PT_TICKER
        ]
        if len(tokens) == 1 or (eh_comando and tokens):
            tk = tokens[0]
            if tk.lower() in ALIASES_ATIVOS_CHAT:
                return ALIASES_ATIVOS_CHAT[tk.lower()]
            if not tk.endswith("USDT") and 2 <= len(tk) <= 5 and tk.isalpha() and tk not in _STOPWORDS_PT_TICKER:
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

    # 1. Aproveita os ativos já minerados recentemente (<= 180s) pelo Radar de 10 Anos SOMENTE quando modalidade = SWING TRADE
    if tf == "1d" and mod_label == "SWING TRADE":
        for simb_r, reg_r in list(_RADAR_PADROES_10A.items()):
            ts_r, nota_r, classe_r, snap_r, plano_r, aprov_r, st_r = reg_r
            if (agora_m - ts_r) > 180.0:
                continue
            if segmento != "TODOS" and classe_r != segmento:
                continue
            vistos_scan.add(simb_r)
            if apenas_compra and plano_r.direcao != "COMPRA":
                continue
            snap_c = copy.deepcopy(snap_r)
            plano_c = copy.deepcopy(plano_r)
            bonus_compra = 12.0 if plano_c.direcao == "COMPRA" else 0.0
            pen_rep = -60.0 if simb_r in ignorados else 0.0
            ev_val = snap_c.quant_10a.esperanca_matematica_r if snap_c.quant_10a else 0.0
            candidatos.append((nota_r + bonus_compra + pen_rep, ev_val, classe_r, snap_c, plano_c, aprov_r, st_r))

    # 2. Completa com varredura ao vivo + backtest coerente nos demais ativos do universo
    for ativo in universo:
        if ativo.simbolo.upper() in vistos_scan:
            continue
        snap = extrair_dados_tradingview(ativo, tf, enriquecer_mtf=False)
        if not snap:
            continue
        aprovado_pre, _ = pre_filtrar_confluencia_quant(snap)
        direcao, status_vies = diagnosticar_direcao_sob_demanda(snap)
        if apenas_compra and direcao != "COMPRA":
            continue
        plano = calcular_gestao_risco(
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
        q10 = analisar_padrao_10_anos(ativo, snap, plano)
        bonus_compra = 12.0 if (eh_swing or apenas_compra) and direcao == "COMPRA" else 0.0
        penalidade_repetido = -60.0 if ativo.simbolo.upper() in ignorados else 0.0
        nota_rank = _pontuar_setup_quant_10a(snap, plano, aprovado_pre) + bonus_compra + penalidade_repetido

        if ativo.simbolo in simbolos_global_macro:
            classe_ativo = "GLOBAL"
        elif ativo.screener == "crypto":
            classe_ativo = "CRIPTO"
        else:
            classe_ativo = "B3"

        status_final = "GATILHO CONFIRMADO" if aprovado_pre else status_vies
        if tf == "1d" and mod_label == "SWING TRADE":
            _RADAR_PADROES_10A[ativo.simbolo.upper()] = (
                agora_m,
                _pontuar_setup_quant_10a(snap, plano, aprovado_pre),
                classe_ativo,
                copy.deepcopy(snap),
                copy.deepcopy(plano),
                aprovado_pre,
                status_final,
            )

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
    """Formata /sugestao de forma cirúrgica (zero textão) com trava obrigatória:
    se nenhum ativo tiver Esperança Matemática líquida >= +0.15R e geometria 100% válida, manda FICAR DE FORA!
    """
    if not oportunidades:
        return "⚪ <b>FICAR DE FORA:</b> Nenhum ativo com setup válido encontrado no momento."

    snap1, plano1, _, _ = oportunidades[0]
    m, c = snap1.moeda, snap1.casas_decimais
    q1 = snap1.quant_10a or ResultadoQuant10Anos(payoff_risco_retorno=plano1.rr_alvo_1)
    eh_compra = plano1.direcao == "COMPRA"
    dir_txt = "COMPRA (LONG)" if eh_compra else "VENDA (SHORT)"

    ev_str = f"{q1.esperanca_matematica_r:+.2f}R".replace(".", ",")
    rr_str = f"1 : {plano1.rr_alvo_1:.1f}".replace(".", ",")
    wr_str = f"{q1.win_rate_pct:.1f}%".replace(".", ",")
    janela_txt = q1.rotulo_janela or f"{q1.anos_analisados:.1f}a"

    if not q1.vantagem_estatistica or not plano1.sinal_valido or q1.modo_execucao == "FORA":
        motivo_curto = q1.motivo_bloqueio or plano1.motivo_invalidez or "Sem vantagem estatística após custos."
        return (
            f"⚠️ <b>Mercado Sem Vantagem Matemática Agora · {html.escape(plano1.modalidade)}</b>\n"
            f"♟️ <b>Teoria dos Jogos:</b> ⚪ FICAR DE FORA (Proteger Capital)\n\n"
            f"🔎 <b>Melhor monitorado:</b> <b>{html.escape(snap1.simbolo)} ({html.escape(snap1.intervalo.upper())})</b> — {_fmt_preco(snap1.preco_atual, m, c)}\n"
            f"🧬 <b>Padrão ({html.escape(janela_txt)}):</b> {html.escape(q1.nome_padrao)} ({q1.ocorrencias_similares}x · Acerto {wr_str} · EV {ev_str})\n"
            f"🛡️ <b>Filtro:</b> {html.escape(motivo_curto)}"
        )

    alvo_1_str = _fmt_preco(plano1.alvo_1, m, c)
    alvo_2_str = _fmt_preco(plano1.alvo_2, m, c)
    kelly_txt = f" · Banca ótima: {q1.kelly_seguro_pct:.1f}%".replace(".", ",") if q1.kelly_seguro_pct > 0 else ""

    if q1.modo_execucao == "LIMITE_PULLBACK":
        tipo_ord = "Compra Limite no Pullback" if eh_compra else "Venda Limite no Repique"
        entrada_txt = f"<b>{_fmt_preco(plano1.entrada, m, c)}</b> <i>({tipo_ord})</i>"
    else:
        entrada_txt = f"<b>{_fmt_preco(plano1.entrada, m, c)}</b> <i>(A Mercado · {dir_txt})</i>"

    bloco = (
        f"🏆 <b>Melhor Padrão ({html.escape(janela_txt)}) · {html.escape(plano1.modalidade)} · {dir_txt}</b>\n"
        f"📊 <b>{html.escape(snap1.simbolo)} ({html.escape(snap1.intervalo.upper())})</b> — Cotação: <b>{_fmt_preco(snap1.preco_atual, m, c)}</b> ({snap1.variacao_pct:+.2f}%)\n"
        f"♟️ <b>Teoria dos Jogos:</b> {html.escape(q1.estrategia_teoria_jogos)}\n\n"
        f"🧬 <b>Padrão:</b> {html.escape(q1.nome_padrao)} ({q1.ocorrencias_similares}x · Acerto <b>{wr_str}</b>)\n"
        f"📈 <b>Esperança Mat. Líquida:</b> <b>{ev_str}/trade</b> · <b>Risco/Retorno:</b> <b>{rr_str}</b>{kelly_txt}\n\n"
        f"🎯 <b>Entrada:</b> {entrada_txt}\n"
        f"🛑 <b>Stop:</b> <b>{_fmt_preco(plano1.stop_loss, m, c)}</b> <i>(Risco {plano1.risco_percentual:.1f}%)</i> · 🚀 <b>Alvos:</b> <b>{alvo_1_str}</b> / <b>{alvo_2_str}</b>"
    )

    extras: List[str] = []
    for s_ex, p_ex, _, _ in oportunidades[1:3]:
        q_ex = s_ex.quant_10a
        if not q_ex or not q_ex.vantagem_estatistica or not p_ex.sinal_valido:
            continue
        ev_ex = f"{q_ex.esperanca_matematica_r:+.2f}R".replace(".", ",")
        ic = "🟢" if p_ex.direcao == "COMPRA" else "🔴"
        extras.append(f"{ic} <b>{html.escape(s_ex.simbolo)}</b> (EV {ev_ex} · RR 1:{p_ex.rr_alvo_1:.1f})")

    if extras:
        bloco += "\n\n🔎 <b>Radar EV+:</b> " + " | ".join(extras)
    return bloco


def formatar_resposta_analise_chat_html(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    auditoria: AuditoriaIA,
    status_vies: str,
    nome_usuario: str = "",
) -> str:
    """Formata /analise ATIVO com coerência geométrica absoluta entre Entrada, Stop e Alvos (Long e Short)."""
    m, c = snap.moeda, snap.casas_decimais
    q = snap.quant_10a or ResultadoQuant10Anos(payoff_risco_retorno=plano.rr_alvo_1)
    eh_compra = plano.direcao == "COMPRA"
    dir_txt = "COMPRA / LONG" if eh_compra else "VENDA / SHORT"

    sup_1 = _fmt_preco(snap.suporte_consolidado_1, m, c)
    res_1 = _fmt_preco(snap.resistencia_consolidada_1, m, c)
    f618 = _fmt_preco(snap.fib_618, m, c)
    extra_wdo = f" <i>({snap.preco_atual * 1000:,.0f} pts WDO)</i>".replace(",", ".") if snap.simbolo == "USDBRL" else ""

    ev_str = f"{q.esperanca_matematica_r:+.2f}R".replace(".", ",")
    rr_str = f"1 : {plano.rr_alvo_1:.1f}".replace(".", ",")
    wr_str = f"{q.win_rate_pct:.1f}%".replace(".", ",")
    janela_txt = q.rotulo_janela or f"{q.anos_analisados:.1f} anos"

    # Caso bloqueado pela Teoria dos Jogos (EV insuficiente) ou pela Trava Geométrica/Risco:
    if not q.vantagem_estatistica or not plano.sinal_valido or q.modo_execucao == "FORA":
        zona_obs = f"Suporte <b>{sup_1}</b>" if eh_compra else f"Resistência <b>{res_1}</b>"
        motivo_curto = q.motivo_bloqueio or plano.motivo_invalidez or "Sem vantagem estatística líquida."
        return (
            f"📊 <b>{html.escape(snap.simbolo)} ({html.escape(snap.intervalo.upper())})</b> — <b>{_fmt_preco(snap.preco_atual, m, c)}</b>{extra_wdo} ({snap.variacao_pct:+.2f}%)\n"
            f"♟️ <b>Teoria dos Jogos:</b> {html.escape(q.estrategia_teoria_jogos)}\n\n"
            f"🧬 <b>Padrão ({html.escape(janela_txt)}):</b> {html.escape(q.nome_padrao)} ({q.ocorrencias_similares}x · Acerto <b>{wr_str}</b>)\n"
            f"📈 <b>Esperança Matemática Líquida:</b> <b>{ev_str}/trade</b>\n"
            f"🛡️ <b>Trava Quant:</b> {html.escape(motivo_curto)}\n\n"
            f"📐 <b>Observação ({dir_txt}):</b> {zona_obs} · Fib 61.8%: <b>{f618}</b> · Sup/Res oposto: <b>{res_1 if eh_compra else sup_1}</b>"
        )

    alvo_1_str = _fmt_preco(plano.alvo_1, m, c)
    alvo_2_str = _fmt_preco(plano.alvo_2, m, c)
    kelly_txt = f" (Risco ótimo: {q.kelly_seguro_pct:.1f}%)".replace(".", ",") if q.kelly_seguro_pct > 0 else ""

    if q.modo_execucao == "LIMITE_PULLBACK":
        rotulo_ord = "Compra Limite no Pullback" if eh_compra else "Venda Limite no Repique"
        entrada_linha = f"<b>{_fmt_preco(plano.entrada, m, c)}</b> <i>({rotulo_ord})</i>"
    else:
        entrada_linha = f"<b>{_fmt_preco(plano.entrada, m, c)}</b> <i>(A Mercado · {dir_txt})</i>"

    return (
        f"📊 <b>{html.escape(snap.simbolo)} ({html.escape(snap.intervalo.upper())}) · {dir_txt}</b> — <b>{_fmt_preco(snap.preco_atual, m, c)}</b>{extra_wdo} ({snap.variacao_pct:+.2f}%)\n"
        f"♟️ <b>Teoria dos Jogos:</b> {html.escape(q.estrategia_teoria_jogos)}\n\n"
        f"🧬 <b>Padrão ({html.escape(janela_txt)}):</b> {html.escape(q.nome_padrao)} ({q.ocorrencias_similares}x · Acerto <b>{wr_str}</b>)\n"
        f"📈 <b>Esperança Matemática Líquida:</b> <b>{ev_str}/trade</b>\n"
        f"⚖️ <b>Risco/Retorno:</b> <b>{rr_str}</b>{kelly_txt}\n\n"
        f"🎯 <b>Entrada:</b> {entrada_linha}\n"
        f"🛑 <b>Stop:</b> <b>{_fmt_preco(plano.stop_loss, m, c)}</b> <i>(Risco {plano.risco_percentual:.1f}%)</i>\n"
        f"🚀 <b>Alvo 1:</b> <b>{alvo_1_str}</b>  ·  <b>Alvo 2:</b> <b>{alvo_2_str}</b>"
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
        "Você é o Estrategista-Chefe do grupo 'Os Magnatas da B3', especialista em Price Action, Fibonacci, "
        "Suportes/Resistências, Fluxo VWMA e Gestão de Risco para Ações B3, Mini-Índice (WIN), Mini-Dólar (WDO), Cripto (Long/Short) e Ouro.\n"
        "REGRAS OBRIGATÓRIAS:\n"
        "1. SEJA 100% FIEL AOS NÚMEROS FORNECIDOS NO CONTEXTO: Use EXATAMENTE os preços de Cotação, Suporte, Resistência, Fibonacci (50% e 61.8%) e Stop do contexto, pois eles estão desenhados no gráfico PNG anexo!\n"
        "2. HONESTIDADE TÉCNICA TOTAL: Se o ativo estiver LATERAL (ADX < 18) ou ESTICADO NO TOPO, diga claramente 'SEM ENTRADA AGORA — AGUARDAR GATILHO/PULLBACK' e informe o preço exato do suporte/Fibonacci para esperar. Nunca force operação ruim!\n"
        "3. ZERO TEXTÃO (MÁXIMO 450 A 750 CARACTERES): Direto, técnico e profissional. Use apenas <b> e <i>, sem <code>.\n"
        "4. PROIBIDO CITAR IA, XGBoost, Gemini ou algoritmo. Termine com 1 pergunta curta."
    )

    bloco_hist = ""
    if historico_mensagens_recentes:
        linhas_h = [f"- {m.get('autor', 'Trader')}: {m.get('texto', '')}" for m in historico_mensagens_recentes[-4:]]
        bloco_hist = "HISTÓRICO RECENTE:\n" + "\n".join(linhas_h) + "\n\n"

    user_prompt = (
        f"{bloco_hist}"
        f"DADOS REAIS DO GRÁFICO ANEXO:\n{contexto_dados_mercado}\n\n"
        f"PEDIDO DE {nome_usuario or 'Trader'}: \"{pergunta_usuario}\"\n\n"
        "Responda em português com no máximo 700 caracteres, citando exatamente os níveis do gráfico anexo:"
    )

    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200},
    }

    for modelo in modelos:
        try:
            resp = _http_post(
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
    ref_sr = _fmt_preco(snap.suporte_consolidado_1 if eh_compra else snap.resistencia_consolidada_1, m, c)
    rotulo_sr = "Suporte" if eh_compra else "Resistência"
    alvo_1 = _fmt_preco(plano.alvo_1, m, c)
    alvo_2 = _fmt_preco(plano.alvo_2, m, c)
    f618 = _fmt_preco(snap.fib_618, m, c)
    op_label = "COMPRA / LONG" if eh_compra else "VENDA / SHORT"
    icone = "🟢" if eh_compra else "🔴"
    racional_limpo = html.escape(re.sub(r"[*_`#]+", "", auditoria.racional_tecnico))

    return (
        f"{icone} <b>{html.escape(snap.simbolo)} ({html.escape(snap.intervalo.upper())}) · {op_label}</b>\n\n"
        f"{racional_limpo}\n\n"
        f"📐 <b>Fibonacci 61.8%:</b> <b>{f618}</b>  ·  <b>{rotulo_sr}:</b> <b>{ref_sr}</b>\n"
        f"🎯 <b>Entrada:</b> <b>{_fmt_preco(plano.entrada, m, c)}</b>  ·  <b>Stop:</b> <b>{_fmt_preco(plano.stop_loss, m, c)}</b> <i>(Risco {plano.risco_percentual:.1f}%)</i>\n"
        f"🚀 <b>Alvo 1 (Break-Even 0x0):</b> <b>{alvo_1}</b>  ·  <b>Alvo 2:</b> <b>{alvo_2}</b>\n\n"
        f"<i>Use /analise {html.escape(snap.simbolo)} para atualizar.</i>"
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
                # Se trocou de Bot no Telegram (novo Token), zera o offset antigo para não travar getUpdates!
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
        resp = _http_post(url, json=payload, timeout=20)
        if resp.status_code == 200:
            return True
        if resp.status_code == 400:
            try:
                novo_cid = ((resp.json() or {}).get("parameters") or {}).get("migrate_to_chat_id")
                if novo_cid:
                    TELEGRAM_CHAT_ID = str(novo_cid)
                    payload["chat_id"] = TELEGRAM_CHAT_ID
                    resp2 = _http_post(url, json=payload, timeout=20)
                    if resp2.status_code == 200:
                        return True
            except Exception:
                pass
        logger.error("Erro Telegram HTTP %s: %s", resp.status_code, resp.text[:200])
    except Exception as exc:
        logger.error("Falha de rede ao enviar para Telegram: %s", exc)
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
        return list(snap.velas_reais[-qtd:])
    ativo_tmp = AtivoMonitorado(snap.simbolo, snap.exchange, snap.screener, snap.moeda, snap.casas_decimais, False)
    velas, fonte = obter_velas_reais_mercado(ativo_tmp, snap.intervalo, qtd=max(qtd, 80))
    if len(velas) >= 15:
        snap.velas_reais = list(velas[-65:])
        snap.fonte_velas_reais = fonte
        return list(velas[-qtd:])
    return []


def _renderizar_grafico_matplotlib_hd(
    snap: SnapshotIndicadores,
    plano: PlanoRisco,
    velas: List[Tuple[float, float, float, float, float, float]],
) -> bytes:
    """Renderiza Gráfico Candlestick HD (1200x720) idêntico ao TradingView Pro Dark Mode,
    com velas 100% reais, datas reais no eixo X, Fibonacci Golden Pocket, Suporte/Resistência, EMAs e painel RSI(14).
    """
    n = len(velas)
    ts_list = [v[0] for v in velas]
    opens = [v[1] for v in velas]
    highs = [v[2] for v in velas]
    lows = [v[3] for v in velas]
    closes = [v[4] for v in velas]

    ema9_s = _calc_ema_serie(closes, 9)
    ema21_s = _calc_ema_serie(closes, 21)
    ema9_s[-1] = snap.ema_9
    ema21_s[-1] = snap.ema_21
    rsi_s = _calc_rsi_wilder_serie(closes, 14)
    rsi_s[-1] = snap.rsi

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
            for p in (snap.suporte_consolidado_1, snap.resistencia_consolidada_1, snap.fib_618, snap.fib_500, plano.stop_loss)
            if p > 0 and (c_min - 1.1 * amp_c) <= p <= (c_max + 1.1 * amp_c)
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

        if plano.sinal_valido and y_min <= plano.stop_loss <= y_max:
            ax.axhline(plano.stop_loss, color="#f43f5e", linewidth=1.2, linestyle="--", alpha=0.85)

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
        if plano.sinal_valido:
            etiquetas_raw.append((plano.stop_loss, f"STOP: {plano.stop_loss:.{snap.casas_decimais}f}", "#be123c"))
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
        ax_rsi.text(0.01, 0.80, f"RSI(14): {snap.rsi:.1f}  |  ADX(14): {snap.adx:.1f}", transform=ax_rsi.transAxes, color="#cbd5e1", fontsize=8.2, fontweight="bold")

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
    """Renderizador PNG 100% Python puro (960x540) usando APENAS velas reais (com datas no eixo X e painel RSI),
    caso matplotlib não esteja instalado no ambiente local.
    """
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
    _draw_text(f"RSI(14): {snap.rsi:.1f}  ADX: {snap.adx:.1f}", PLOT_X0 + 6, RSI_Y0 + 2, 203, 213, 225, scale=1)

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
        etiquetas.append((yst, f"STOP:  {plano.stop_loss:.{snap.casas_decimais}f}", (190, 18, 60)))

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
    """Gera o gráfico Candlestick PNG SOMENTE com velas reais de mercado.
    Se não houver velas reais disponíveis, retorna b'' para nunca enviar gráfico genérico/inventado.
    """
    velas = _obter_velas_para_plotagem(snap, qtd=55)
    if len(velas) < 15:
        logger.warning("[%s] Sem velas históricas reais disponíveis no momento; omitindo PNG para evitar gráfico genérico.", snap.simbolo)
        return b""

    if _TEM_MATPLOTLIB and plt is not None:
        try:
            return _renderizar_grafico_matplotlib_hd(snap, plano, velas)
        except Exception as exc:
            logger.warning("Aviso ao gerar gráfico via Matplotlib (%s); usando renderizador real stdlib.", str(exc)[:100])

    return _renderizar_grafico_stdlib_real(snap, plano, velas)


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

    # Gatekeeper final: se uma chamada tentar disparar recomendação ativa com geometria inválida, bloqueia na hora!
    q_chk = snap.quant_10a
    if q_chk is not None and q_chk.vantagem_estatistica:
        ok_inv, motivo_inv = validar_integridade_sinal(snap, plano)
        if not ok_inv:
            logger.error("🛑 Trava de Segurança bloqueou sinal inválido em %s: %s", snap.simbolo, motivo_inv)
            q_chk.vantagem_estatistica = False
            q_chk.modo_execucao = "FORA"
            q_chk.kelly_seguro_pct = 0.0
            q_chk.motivo_bloqueio = motivo_inv
            q_chk.estrategia_teoria_jogos = "⚪ FICAR DE FORA (Bloqueado pela Trava de Risco)"
            aud_vazia = AuditoriaIA(False, 0, "BLOQUEADO", "", "", motivo_inv, "SanityCheck")
            texto_html = formatar_resposta_analise_chat_html(snap, plano, aud_vazia, "BLOQUEADO")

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
            resp = _http_post(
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
                    resp2 = _http_post(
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
                f"Suporte: <b>{_fmt_preco(snap.suporte_consolidado_1, snap.moeda, snap.casas_decimais)}</b>  ·  "
                f"Fib 61.8%: <b>{_fmt_preco(snap.fib_618, snap.moeda, snap.casas_decimais)}</b>  ·  "
                f"Resistência: <b>{_fmt_preco(snap.resistencia_consolidada_1, snap.moeda, snap.casas_decimais)}</b>"
            )
            data_curta: Dict[str, Any] = {"chat_id": cid_efetivo, "caption": legenda_curta, "parse_mode": "HTML"}
            if reply_to_message_id:
