"""Motor Macroeconômico Point-in-Time (Zero Look-Ahead Bias) — Brasil, EUA e Liquidez Global.

Fontes gratuitas e estruturadas integradas:
1. Banco Central do Brasil (API SGS pública JSON, sem chave):
   - Série 432: Meta Selic (% a.a., diária — disponível após fechamento `lag = 0d`).
   - Série 433: IPCA mensal (% a.m. -> acumulado 12 meses composto, com `release_lag = +15 dias`
     após o último dia do mês de referência para impedir vazamento antes da divulgação do IBGE).
2. Federal Reserve / FRED (`fredgraph.csv` público ou API c/ `FRED_API_KEY` + fallback Yahoo):
   - `DFF`: Effective Federal Funds Rate (% a.a., diária, `release_lag = +1d`).
   - `DGS10` e `DGS2`: US Treasury Yields 10Y e 2Y (`release_lag = +1d`, spread `10Y - 2Y`).
   - `DFII10`: Juro Real EUA TIPS 10Y (`release_lag = +1d`).
   - `CPIAUCSL`: Índice CPI EUA -> inflação YoY 12m (`release_lag = +15 dias` pós-fim do mês).
3. Fatores Diários Cross-Asset (Yahoo Finance v8):
   - `^VIX` (volatilidade implícita S&P 500 -> z-score causal de 60 pregões);
   - `DX-Y.NYB` (`DXY` Dollar Index -> retorno de 20 pregões normalizado por volatilidade);
   - Benchmarks de 10 anos (`^BVSP`, `BTC-USD`, `^GSPC`) para alpha relativo causal de 20 pregões.
4. Calendário Monetário Oficial (COPOM / FOMC):
   - Calcula distância temporal até a próxima decisão de juros para contenção pré-evento.
"""

from __future__ import annotations

import bisect
import calendar
import datetime as dt
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

logger = logging.getLogger("RoboMagnataMacro")

MACRO_FEATURE_NAMES: Tuple[str, ...] = (
    "macro_impulso_selic_63d",
    "macro_aceleracao_ipca_6m",
    "macro_choque_us10y_20d_z",
    "macro_inclinacao_curva_20d",
    "macro_impulso_fed_63d",
    "macro_vix_zscore_60d",
    "macro_dxy_ret_20d_z",
    "cross_alpha_bench_20d",
)

DATA_DIR_DEFAULT = Path(__file__).resolve().parent / "data"
CACHE_MACRO_PATH = DATA_DIR_DEFAULT / "cache_macro" / "painel_macro_10a.json"
CACHE_MACRO_TTL_SEGUNDOS = 12 * 3600.0

_HEADERS_MACRO: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/csv,text/plain,*/*",
}

# Datas oficiais agendadas de decisões FOMC e COPOM (2º dia da reunião, ex-ante público)
DATAS_DECISAO_FOMC_UTC: Tuple[str, ...] = (
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-15",
)

DATAS_DECISAO_COPOM_UTC: Tuple[str, ...] = (
    "2024-01-31", "2024-03-20", "2024-05-08", "2024-06-19", "2024-07-31", "2024-09-18", "2024-11-06", "2024-12-11",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-11-05", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-05-06", "2026-06-17", "2026-08-05", "2026-09-16", "2026-11-04", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-05-05", "2027-06-16", "2027-08-04", "2027-09-15", "2027-11-03", "2027-12-08",
)


@dataclass(frozen=True)
class EstadoMacroPointInTime:
    ts_consulta: float
    selic_meta_aa: float
    ipca_12m_aa: float
    juro_real_br_aa: float
    variacao_selic_63d: float
    ciclo_monetario_br: str
    fed_funds_aa: float
    us10y_aa: float
    us2y_aa: float
    curva_us_10y2y: float
    us_real_yield_10y: float
    cpi_us_12m_aa: float
    diff_juros_br_us: float
    vix_nivel: float
    vix_zscore_60d: float
    dxy_ret_20d_z: float
    regime_liquidez_global: str
    proximo_evento_monetario: str = ""
    horas_ate_evento: float = 999.0
    alerta_risco_evento: bool = False


class SerieTemporalAsOf:
    """Série ordenada por `available_at_ts` (instante real em que o dado tornou-se público)."""

    def __init__(self, pares: Sequence[Tuple[float, float]]) -> None:
        limpos = sorted(
            ((float(ts), float(val)) for ts, val in pares if ts > 0 and not (math.isnan(val) or math.isinf(val))),
            key=lambda kv: kv[0],
        )
        # Deduplica timestamps mantendo o último valor conhecido naquele exato timestamp
        ts_u: List[float] = []
        val_u: List[float] = []
        for ts, val in limpos:
            if ts_u and abs(ts - ts_u[-1]) < 1.0:
                val_u[-1] = val
            else:
                ts_u.append(ts)
                val_u.append(val)
        self.timestamps: List[float] = ts_u
        self.valores: List[float] = val_u

    def __len__(self) -> int:
        return len(self.timestamps)

    def valor_asof(self, ts_consulta: float, default: float = math.nan) -> float:
        """Retorna o último valor com `available_at_ts <= ts_consulta` em O(log N)."""
        if not self.timestamps:
            return default
        idx = bisect.bisect_right(self.timestamps, float(ts_consulta)) - 1
        if idx < 0:
            return default
        return self.valores[idx]

    def janela_asof(self, ts_consulta: float, qtd: int) -> List[float]:
        """Retorna até `qtd` observações estritamente com `available_at_ts <= ts_consulta`."""
        if not self.timestamps or qtd <= 0:
            return []
        idx_fim = bisect.bisect_right(self.timestamps, float(ts_consulta))
        if idx_fim <= 0:
            return []
        idx_ini = max(0, idx_fim - qtd)
        return self.valores[idx_ini:idx_fim]

    def para_lista(self) -> List[Tuple[float, float]]:
        return list(zip(self.timestamps, self.valores))


@dataclass
class PainelMacro10Anos:
    selic_diaria: SerieTemporalAsOf
    ipca_12m_divulgado: SerieTemporalAsOf
    fed_funds: SerieTemporalAsOf
    us10y: SerieTemporalAsOf
    us2y: SerieTemporalAsOf
    us_real_10y: SerieTemporalAsOf
    us_cpi_12m_divulgado: SerieTemporalAsOf
    vix: SerieTemporalAsOf
    dxy: SerieTemporalAsOf
    bench_ibov: SerieTemporalAsOf
    bench_btc: SerieTemporalAsOf
    bench_sp500: SerieTemporalAsOf
    atualizado_em_utc: str = ""

    def obter_benchmark_por_screener(self, screener: str, simbolo: str = "") -> SerieTemporalAsOf:
        scr = (screener or "").lower()
        if scr == "crypto":
            return self.bench_btc
        if scr == "brazil" and not (simbolo or "").upper().endswith("34"):
            return self.bench_ibov
        return self.bench_sp500


_PAINEL_MACRO_MEMORIA: Optional[Tuple[float, PainelMacro10Anos]] = None
_CACHE_DRIVERS_INTRADIARIOS: Dict[str, Tuple[float, float, float]] = {}
_TTL_DRIVER_INTRADIARIO_S = 180.0

_MAPA_ADR_B3: Dict[str, str] = {
    "PETR4": "PBR",
    "PETR3": "PBR-A",
    "VALE3": "VALE",
    "ITUB4": "ITUB",
    "BBDC4": "BBD",
    "BBDCA": "BBD",
    "ABEV3": "ABEV",
    "GGBR4": "GGB",
    "CSNA3": "SID",
    "SUZB3": "SUZ",
    "SBSP3": "SBS",
    "CMIG4": "CIG",
    "ERJ3": "ERJ",
    "EMBR3": "ERJ",
}


def calcular_juro_real_fisher_aa(taxa_nominal_aa: float, inflacao_aa: float) -> float:
    """Equação Exata de Fisher: (1 + r_real) = (1 + i_nominal) / (1 + pi_inflacao)."""
    denom = 1.0 + (inflacao_aa / 100.0)
    if denom <= 0.05:
        return round(taxa_nominal_aa - inflacao_aa, 2)
    r_real = (((1.0 + (taxa_nominal_aa / 100.0)) / denom) - 1.0) * 100.0
    return round(r_real, 2)


# ==============================================================================
# 1. COLETORES PÚBLICOS COM REGRAS ESTRITAS DE RELEASE LAG (ANTI-LEAKAGE)
# ==============================================================================
def _fim_do_mes_utc_ts(ano: int, mes: int) -> float:
    ultimo_dia = calendar.monthrange(ano, mes)[1]
    return dt.datetime(ano, mes, ultimo_dia, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp()


def _coletar_bcb_sgs(
    codigo_sgs: int,
    ano_inicio: int = 2014,
    http_get: Optional[Callable[..., Any]] = None,
) -> List[Tuple[dt.date, float]]:
    """Coleta série histórica do SGS/BCB em blocos de 5 anos (evita erro HTTP 400 de janela >10 anos no BCB)."""
    getter = http_get or requests.get
    hoje = dt.datetime.now(dt.timezone.utc).date()
    registros: List[Tuple[dt.date, float]] = []

    ano_cur = ano_inicio
    while ano_cur <= hoje.year:
        dt_ini = dt.date(ano_cur, 1, 1)
        dt_fim = min(hoje, dt.date(ano_cur + 4, 12, 31))
        url = (
            f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo_sgs}/dados"
            f"?formato=json&dataInicial={dt_ini.strftime('%d/%m/%Y')}&dataFinal={dt_fim.strftime('%d/%m/%Y')}"
        )
        try:
            resp = getter(url, headers=_HEADERS_MACRO, timeout=9)
            if getattr(resp, "status_code", 0) == 200:
                dados = resp.json() or []
                if isinstance(dados, list):
                    for item in dados:
                        if not isinstance(item, dict):
                            continue
                        d_str = str(item.get("data") or "").strip()
                        v_str = str(item.get("valor") or "").strip().replace(",", ".")
                        if not d_str or not v_str:
                            continue
                        try:
                            d_obj = dt.datetime.strptime(d_str, "%d/%m/%Y").date()
                            val = float(v_str)
                            registros.append((d_obj, val))
                        except ValueError:
                            continue
        except Exception as exc:
            logger.debug("Aviso SGS %d (%d-%d): %s", codigo_sgs, ano_cur, dt_fim.year, str(exc)[:90])
        ano_cur += 5

    registros.sort(key=lambda x: x[0])
    return registros


def _construir_ipca_12m_com_lag_divulgacao(
    ipca_mensal: Sequence[Tuple[dt.date, float]],
    release_lag_dias: int = 15,
) -> List[Tuple[float, float]]:
    """Calcula IPCA acumulado 12 meses e aplica `release_lag_dias` APÓS o fim do mês de referência.
    Exemplo: IPCA de março/2022 (`01/03/2022` no BCB) só fica visível em `2022-04-15T23:59:59Z`.
    """
    por_mes: Dict[Tuple[int, int], float] = {}
    for d_obj, val_mensal in ipca_mensal:
        por_mes[(d_obj.year, d_obj.month)] = val_mensal

    meses_ord = sorted(por_mes.keys())
    saida: List[Tuple[float, float]] = []
    for idx in range(11, len(meses_ord)):
        janela_12 = [por_mes[meses_ord[k]] for k in range(idx - 11, idx + 1)]
        fator_acum = 1.0
        for taxa_m in janela_12:
            fator_acum *= 1.0 + (taxa_m / 100.0)
        ipca_12m = round((fator_acum - 1.0) * 100.0, 4)
        ano_ref, mes_ref = meses_ord[idx]
        ts_disponivel = _fim_do_mes_utc_ts(ano_ref, mes_ref) + (release_lag_dias * 86400.0)
        saida.append((ts_disponivel, ipca_12m))
    return saida


def _coletar_fred_serie(
    series_id: str,
    lag_segundos: float = 86400.0,
    eh_indice_mensal_yoy: bool = False,
    release_lag_mensal_dias: int = 15,
    http_get: Optional[Callable[..., Any]] = None,
) -> List[Tuple[float, float]]:
    """Coleta série do FRED (API oficial se `FRED_API_KEY` existir, ou CSV público `fredgraph.csv`)."""
    getter = http_get or requests.get
    api_key = (os.environ.get("FRED_API_KEY") or "").strip()
    brutos: List[Tuple[dt.date, float]] = []

    if api_key:
        try:
            resp = getter(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": series_id,
                    "api_key": api_key,
                    "file_type": "json",
                    "observation_start": "2014-01-01",
                },
                headers=_HEADERS_MACRO,
                timeout=9,
            )
            if getattr(resp, "status_code", 0) == 200:
                for obs in (resp.json() or {}).get("observations", []):
                    v_s = str(obs.get("value") or "").strip()
                    d_s = str(obs.get("date") or "").strip()
                    if v_s and v_s != "." and d_s:
                        try:
                            brutos.append((dt.date.fromisoformat(d_s), float(v_s)))
                        except ValueError:
                            continue
        except Exception:
            pass

    if not brutos:
        try:
            resp_csv = getter(
                "https://fred.stlouisfed.org/graph/fredgraph.csv",
                params={"id": series_id, "cosd": "2014-01-01"},
                headers=_HEADERS_MACRO,
                timeout=9,
            )
            if getattr(resp_csv, "status_code", 0) == 200 and "," in getattr(resp_csv, "text", ""):
                for ln in resp_csv.text.splitlines()[1:]:
                    partes = ln.strip().split(",")
                    if len(partes) >= 2 and partes[1] not in ("", "."):
                        try:
                            brutos.append((dt.date.fromisoformat(partes[0]), float(partes[1])))
                        except ValueError:
                            continue
        except Exception as exc:
            logger.debug("Aviso FRED %s: %s", series_id, str(exc)[:90])

    brutos.sort(key=lambda x: x[0])
    if not brutos:
        return []

    if eh_indice_mensal_yoy:
        por_mes: Dict[Tuple[int, int], float] = {(d.year, d.month): v for d, v in brutos if v > 0}
        meses_ord = sorted(por_mes.keys())
        out_yoy: List[Tuple[float, float]] = []
        for ano_m, mes_m in meses_ord:
            ant = (ano_m - 1, mes_m)
            if ant in por_mes and por_mes[ant] > 0:
                yoy = round(((por_mes[(ano_m, mes_m)] / por_mes[ant]) - 1.0) * 100.0, 4)
                ts_disp = _fim_do_mes_utc_ts(ano_m, mes_m) + (release_lag_mensal_dias * 86400.0)
                out_yoy.append((ts_disp, yoy))
        return out_yoy

    saida: List[Tuple[float, float]] = []
    for d_obj, val in brutos:
        ts_fechamento = dt.datetime(d_obj.year, d_obj.month, d_obj.day, 21, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        saida.append((ts_fechamento + lag_segundos, val))
    return saida


def _coletar_fechamento_diario_yahoo(
    simbolo_yf: str,
    anos_range: str = "10y",
    escala: float = 1.0,
    inverter: bool = False,
    http_get: Optional[Callable[..., Any]] = None,
) -> List[Tuple[float, float]]:
    """Coleta fechamentos diários de índices/taxas cross-asset no Yahoo Finance v8."""
    getter = http_get or requests.get
    for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
        try:
            resp = getter(
                f"https://{host}/v8/finance/chart/{simbolo_yf}",
                params={"interval": "1d", "range": anos_range, "includePrePost": "false"},
                headers=_HEADERS_MACRO,
                timeout=9,
            )
            if getattr(resp, "status_code", 0) != 200:
                continue
            res0 = ((resp.json() or {}).get("chart", {}).get("result") or [{}])[0] or {}
            tss = res0.get("timestamp") or []
            adj_list = ((res0.get("indicators", {}).get("adjclose") or [{}])[0] or {}).get("adjclose") or []
            cls_list = ((res0.get("indicators", {}).get("quote") or [{}])[0] or {}).get("close") or []
            base = adj_list if len(adj_list) == len(tss) and any(x is not None for x in adj_list) else cls_list

            pares: List[Tuple[float, float]] = []
            for i in range(min(len(tss), len(base))):
                v_raw = base[i]
                t_raw = tss[i]
                if v_raw is None or t_raw is None:
                    continue
                val = float(v_raw) * escala
                if val <= 0 and inverter:
                    continue
                if inverter:
                    val = 100.0 / val
                # Disponível apenas após o fechamento do dia (+20h se timestamp for meia-noite)
                pares.append((float(t_raw) + 14400.0, val))
            if len(pares) >= 40:
                return pares
        except Exception:
            continue
    return []


# ==============================================================================
# 2. GERENCIAMENTO DE CACHE PERSISTENTE E CONSTRUÇÃO DO PAINEL DE 10 ANOS
# ==============================================================================
def _serializar_painel(painel: PainelMacro10Anos, caminho: Path) -> None:
    try:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "atualizado_em_utc": painel.atualizado_em_utc,
            "ts_salvo_epoch": time.time(),
            "series": {
                "selic_diaria": painel.selic_diaria.para_lista(),
                "ipca_12m_divulgado": painel.ipca_12m_divulgado.para_lista(),
                "fed_funds": painel.fed_funds.para_lista(),
                "us10y": painel.us10y.para_lista(),
                "us2y": painel.us2y.para_lista(),
                "us_real_10y": painel.us_real_10y.para_lista(),
                "us_cpi_12m_divulgado": painel.us_cpi_12m_divulgado.para_lista(),
                "vix": painel.vix.para_lista(),
                "dxy": painel.dxy.para_lista(),
                "bench_ibov": painel.bench_ibov.para_lista(),
                "bench_btc": painel.bench_btc.para_lista(),
                "bench_sp500": painel.bench_sp500.para_lista(),
            },
        }
        tmp = caminho.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, caminho)
    except Exception as exc:
        logger.warning("Aviso ao gravar cache macro em disco: %s", str(exc)[:100])


def _desserializar_painel(caminho: Path, ignorar_ttl: bool = False) -> Optional[PainelMacro10Anos]:
    if not caminho.exists():
        return None
    try:
        obj = json.loads(caminho.read_text(encoding="utf-8"))
        ts_salvo = float(obj.get("ts_salvo_epoch") or 0.0)
        if (not ignorar_ttl) and (time.time() - ts_salvo) > CACHE_MACRO_TTL_SEGUNDOS:
            return None
        sr = obj.get("series") or {}
        painel = PainelMacro10Anos(
            selic_diaria=SerieTemporalAsOf(sr.get("selic_diaria") or []),
            ipca_12m_divulgado=SerieTemporalAsOf(sr.get("ipca_12m_divulgado") or []),
            fed_funds=SerieTemporalAsOf(sr.get("fed_funds") or []),
            us10y=SerieTemporalAsOf(sr.get("us10y") or []),
            us2y=SerieTemporalAsOf(sr.get("us2y") or []),
            us_real_10y=SerieTemporalAsOf(sr.get("us_real_10y") or []),
            us_cpi_12m_divulgado=SerieTemporalAsOf(sr.get("us_cpi_12m_divulgado") or []),
            vix=SerieTemporalAsOf(sr.get("vix") or []),
            dxy=SerieTemporalAsOf(sr.get("dxy") or []),
            bench_ibov=SerieTemporalAsOf(sr.get("bench_ibov") or []),
            bench_btc=SerieTemporalAsOf(sr.get("bench_btc") or []),
            bench_sp500=SerieTemporalAsOf(sr.get("bench_sp500") or []),
            atualizado_em_utc=str(obj.get("atualizado_em_utc") or ""),
        )
        if len(painel.selic_diaria) >= 50 or len(painel.vix) >= 50:
            return painel
    except Exception:
        return None
    return None


def carregar_painel_macro_10_anos(
    caminho_cache: Path = CACHE_MACRO_PATH,
    forcar_atualizacao: bool = False,
    http_get: Optional[Callable[..., Any]] = None,
) -> PainelMacro10Anos:
    """Carrega ou constrói o painel macroeconômico completo de 10+ anos com cache em memória e disco."""
    global _PAINEL_MACRO_MEMORIA
    agora_m = time.monotonic()
    if (not forcar_atualizacao) and _PAINEL_MACRO_MEMORIA is not None:
        ts_mem, p_mem = _PAINEL_MACRO_MEMORIA
        if (agora_m - ts_mem) <= 3600.0:
            return p_mem

    if not forcar_atualizacao:
        em_disco = _desserializar_painel(caminho_cache, ignorar_ttl=False)
        if em_disco is not None:
            _PAINEL_MACRO_MEMORIA = (agora_m, em_disco)
            return em_disco

    logger.info("🌐 Atualizando séries macroeconômicas Point-in-Time (BCB SGS + FRED + Cross-Asset 10Y)...")
    selic_raw = _coletar_bcb_sgs(432, ano_inicio=2014, http_get=http_get)
    selic_pares = [
        (dt.datetime(d.year, d.month, d.day, 21, 30, 0, tzinfo=dt.timezone.utc).timestamp(), v)
        for d, v in selic_raw
    ]

    ipca_mensal = _coletar_bcb_sgs(433, ano_inicio=2014, http_get=http_get)
    ipca_12m_pares = _construir_ipca_12m_com_lag_divulgacao(ipca_mensal, release_lag_dias=15)

    fed_pares = _coletar_fred_serie("DFF", lag_segundos=86400.0, http_get=http_get)
    if len(fed_pares) < 50:
        # Fallback: 13-Week US T-Bill (^IRX no Yahoo Finance)
        fed_pares = _coletar_fechamento_diario_yahoo("^IRX", anos_range="10y", http_get=http_get)

    us10y_pares = _coletar_fred_serie("DGS10", lag_segundos=86400.0, http_get=http_get)
    if len(us10y_pares) < 50:
        us10y_pares = _coletar_fechamento_diario_yahoo("^TNX", anos_range="10y", http_get=http_get)

    us2y_pares = _coletar_fred_serie("DGS2", lag_segundos=86400.0, http_get=http_get)
    if len(us2y_pares) < 50:
        # Fallback: 5Y Treasury (^FVX) caso FRED esteja indisponível
        us2y_pares = _coletar_fechamento_diario_yahoo("^FVX", anos_range="10y", http_get=http_get)

    us_real_pares = _coletar_fred_serie("DFII10", lag_segundos=86400.0, http_get=http_get)
    us_cpi_pares = _coletar_fred_serie(
        "CPIAUCSL", eh_indice_mensal_yoy=True, release_lag_mensal_dias=15, http_get=http_get
    )

    vix_pares = _coletar_fechamento_diario_yahoo("^VIX", anos_range="10y", http_get=http_get)
    dxy_pares = _coletar_fechamento_diario_yahoo("DX-Y.NYB", anos_range="10y", http_get=http_get)
    if len(dxy_pares) < 50:
        dxy_pares = _coletar_fechamento_diario_yahoo("EURUSD=X", anos_range="10y", inverter=True, http_get=http_get)

    ibov_pares = _coletar_fechamento_diario_yahoo("^BVSP", anos_range="10y", http_get=http_get)
    btc_pares = _coletar_fechamento_diario_yahoo("BTC-USD", anos_range="10y", http_get=http_get)
    sp500_pares = _coletar_fechamento_diario_yahoo("^GSPC", anos_range="10y", http_get=http_get)

    # Se estiver em ambiente 100% offline mas houver cache expirado em disco, reaproveita-o em vez de ficar vazio
    if len(selic_pares) < 20 and len(vix_pares) < 20:
        expirado = _desserializar_painel(caminho_cache, ignorar_ttl=True)
        if expirado is not None:
            _PAINEL_MACRO_MEMORIA = (agora_m, expirado)
            return expirado

    painel = PainelMacro10Anos(
        selic_diaria=SerieTemporalAsOf(selic_pares),
        ipca_12m_divulgado=SerieTemporalAsOf(ipca_12m_pares),
        fed_funds=SerieTemporalAsOf(fed_pares),
        us10y=SerieTemporalAsOf(us10y_pares),
        us2y=SerieTemporalAsOf(us2y_pares),
        us_real_10y=SerieTemporalAsOf(us_real_pares),
        us_cpi_12m_divulgado=SerieTemporalAsOf(us_cpi_pares),
        vix=SerieTemporalAsOf(vix_pares),
        dxy=SerieTemporalAsOf(dxy_pares),
        bench_ibov=SerieTemporalAsOf(ibov_pares),
        bench_btc=SerieTemporalAsOf(btc_pares),
        bench_sp500=SerieTemporalAsOf(sp500_pares),
        atualizado_em_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
    )

    if len(selic_pares) >= 50 or len(vix_pares) >= 50:
        _serializar_painel(painel, caminho_cache)
    _PAINEL_MACRO_MEMORIA = (agora_m, painel)
    return painel


# ==============================================================================
# 3. EXTRAÇÃO CAUSAL DE FEATURES MACRO P/ XGBOOST E DIAGNÓSTICO DE REGIME
# ==============================================================================
def avaliar_risco_calendario_monetario(ts_consulta: float) -> Tuple[str, float, bool]:
    """Calcula horas até a próxima decisão oficial do COPOM ou FOMC a partir de `ts_consulta`."""
    melhor_nome = ""
    menor_horas = 9999.0

    for d_str in DATAS_DECISAO_FOMC_UTC:
        ts_ev = dt.datetime.fromisoformat(f"{d_str}T18:00:00+00:00").timestamp()
        diff_h = (ts_ev - ts_consulta) / 3600.0
        if -4.0 <= diff_h < menor_horas:
            menor_horas = diff_h
            melhor_nome = f"Decisão FOMC/Fed ({d_str})"

    for d_str in DATAS_DECISAO_COPOM_UTC:
        ts_ev = dt.datetime.fromisoformat(f"{d_str}T21:30:00+00:00").timestamp()
        diff_h = (ts_ev - ts_consulta) / 3600.0
        if -4.0 <= diff_h < menor_horas:
            menor_horas = diff_h
            melhor_nome = f"Decisão COPOM/Selic ({d_str})"

    em_alerta = 0.0 <= menor_horas <= 24.0
    return melhor_nome, round(max(0.0, menor_horas), 1), em_alerta


def _clip(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _discretizar_regime_sigma(z: float, limiar: float = 1.0) -> float:
    """Converte choques macro diários em 3 regimes amplos {-1.0, 0.0, +1.0} (cada estado abrange
    centenas de pregões em múltiplos anos, eliminando 100% a memorização de datas específicas).
    """
    if math.isnan(z) or math.isinf(z):
        return math.nan
    if z >= limiar:
        return 1.0
    if z <= -limiar:
        return -1.0
    return 0.0


def extrair_vetor_features_macro_asof(
    painel: Optional[PainelMacro10Anos],
    ts_vela_fechada: float,
    close_t: float,
    close_t_20: float,
    atr_t: float,
    screener: str = "brazil",
    simbolo: str = "",
) -> Tuple[float, ...]:
    """Retorna 8 features macro/cross-asset ESTACIONÁRIAS I(0) e anti-memorização de data em `ts_vela_fechada`.

    Nota quantitativa crítica:
    - Séries mensais/reuniões (Selic, IPCA, Fed) são discretizadas em regimes {-1.0, 0.0, +1.0} para
      impedir que árvores de decisão isolem meses específicos (clusterização por data no painel).
    - Choques diários globais (US10Y, Curva 10Y-2Y, VIX, DXY) são quantizados em degraus de 0.5σ.
    - `cross_alpha_bench_20d` varia transversalmente por ativo e por barra (contínuo normalizado por ATR).
    """
    if painel is None or ts_vela_fechada <= 86400.0:
        return (math.nan,) * len(MACRO_FEATURE_NAMES)

    # 1. Regime do ciclo COPOM/Selic em 63d corridos: {-1.0 corte, 0.0 manutenção, +1.0 aperto}
    selic_t = painel.selic_diaria.valor_asof(ts_vela_fechada)
    selic_ant = painel.selic_diaria.valor_asof(ts_vela_fechada - 90.0 * 86400.0)
    if math.isnan(selic_t) or math.isnan(selic_ant):
        impulso_selic = math.nan
    elif (selic_t - selic_ant) >= 0.25:
        impulso_selic = 1.0
    elif (selic_t - selic_ant) <= -0.25:
        impulso_selic = -1.0
    else:
        impulso_selic = 0.0

    # 2. Regime de aceleração/desinflação de 6 meses do IPCA 12m (respeitando lag +15d de divulgação)
    ipca_t = painel.ipca_12m_divulgado.valor_asof(ts_vela_fechada)
    ipca_6m = painel.ipca_12m_divulgado.valor_asof(ts_vela_fechada - 185.0 * 86400.0)
    if math.isnan(ipca_t) or math.isnan(ipca_6m):
        acel_ipca = math.nan
    elif (ipca_t - ipca_6m) >= 0.50:
        acel_ipca = 1.0
    elif (ipca_t - ipca_6m) <= -0.50:
        acel_ipca = -1.0
    else:
        acel_ipca = 0.0

    # 3. Regime de choque de 20 pregões na taxa longa americana US10Y (±1.0σ)
    jan_us10 = painel.us10y.janela_asof(ts_vela_fechada, 61)
    if len(jan_us10) >= 22:
        diffs_10 = [jan_us10[k] - jan_us10[k - 1] for k in range(1, len(jan_us10))]
        sd_10 = math.sqrt(sum(d * d for d in diffs_10) / float(len(diffs_10)))
        delta_20_10 = jan_us10[-1] - jan_us10[-21]
        choque_us10_z = _discretizar_regime_sigma(delta_20_10 / max(sd_10 * math.sqrt(20.0), 0.12), 1.0)
    else:
        choque_us10_z = math.nan

    # 4. Regime de inclinação/inversão de 20 pregões na curva US (10Y - 2Y) (±0.20pp)
    jan_us2 = painel.us2y.janela_asof(ts_vela_fechada, 25)
    if len(jan_us10) >= 21 and len(jan_us2) >= 21:
        slope_now = jan_us10[-1] - jan_us2[-1]
        slope_20 = jan_us10[-21] - jan_us2[-21]
        inclinacao_20d = _discretizar_regime_sigma((slope_now - slope_20) / 0.20, 1.0)
    else:
        inclinacao_20d = math.nan

    # 5. Regime do ciclo FOMC / Fed Funds: {-1.0 corte, 0.0 manutenção, +1.0 aperto}
    fed_t = painel.fed_funds.valor_asof(ts_vela_fechada)
    fed_ant = painel.fed_funds.valor_asof(ts_vela_fechada - 90.0 * 86400.0)
    if math.isnan(fed_t) or math.isnan(fed_ant):
        impulso_fed = math.nan
    elif (fed_t - fed_ant) >= 0.20:
        impulso_fed = 1.0
    elif (fed_t - fed_ant) <= -0.20:
        impulso_fed = -1.0
    else:
        impulso_fed = 0.0

    # 6. Regime de estresse global VIX (±1.0σ sobre janela causal de 60d)
    jan_vix = painel.vix.janela_asof(ts_vela_fechada, 60)
    if len(jan_vix) >= 20:
        mu_v = sum(jan_vix) / float(len(jan_vix))
        sd_v = math.sqrt(sum((x - mu_v) ** 2 for x in jan_vix) / float(len(jan_vix)))
        vix_z = _discretizar_regime_sigma((jan_vix[-1] - mu_v) / max(sd_v, 0.5), 1.0)
    else:
        vix_z = math.nan

    # 7. Regime de pressão do dólar global DXY em 20 pregões (±1.0σ)
    jan_dxy = painel.dxy.janela_asof(ts_vela_fechada, 22)
    if len(jan_dxy) >= 21 and jan_dxy[-21] > 0:
        rets_d = [(jan_dxy[k] - jan_dxy[k - 1]) / max(jan_dxy[k - 1], 1e-9) for k in range(1, len(jan_dxy))]
        sd_d = math.sqrt(sum(r * r for r in rets_d) / float(len(rets_d)))
        ret_20_dxy = (jan_dxy[-1] - jan_dxy[-21]) / jan_dxy[-21]
        dxy_z = _discretizar_regime_sigma(ret_20_dxy / max(sd_d * math.sqrt(20.0), 0.004), 1.0)
    else:
        dxy_z = math.nan

    # 8. Alpha relativo contínuo de 20 barras contra o benchmark da classe (específico de cada ativo!)
    serie_bench = painel.obter_benchmark_por_screener(screener, simbolo)
    jan_b = serie_bench.janela_asof(ts_vela_fechada, 22)
    if len(jan_b) >= 21 and jan_b[-21] > 0 and close_t > 0 and close_t_20 > 0:
        ret_ativo_20 = (close_t / close_t_20) - 1.0
        ret_bench_20 = (jan_b[-1] / jan_b[-21]) - 1.0
        vol_norm = max((atr_t / close_t) * math.sqrt(20.0), 0.01)
        alpha_20 = _clip((ret_ativo_20 - ret_bench_20) / vol_norm, -4.0, 4.0)
    else:
        alpha_20 = math.nan

    return (
        impulso_selic,
        acel_ipca,
        choque_us10_z,
        inclinacao_20d,
        impulso_fed,
        vix_z,
        dxy_z,
        alpha_20,
    )


def obter_estado_macro_asof(
    painel: PainelMacro10Anos,
    ts_consulta: Optional[float] = None,
) -> EstadoMacroPointInTime:
    """Sintetiza o regime monetário e de liquidez global conhecido até `ts_consulta`."""
    ts_q = float(ts_consulta) if ts_consulta is not None else dt.datetime.now(dt.timezone.utc).timestamp()

    selic = painel.selic_diaria.valor_asof(ts_q, 10.5)
    selic_63 = painel.selic_diaria.valor_asof(ts_q - 90.0 * 86400.0, selic)
    ipca12 = painel.ipca_12m_divulgado.valor_asof(ts_q, 4.5)
    juro_real_br = calcular_juro_real_fisher_aa(selic, ipca12)
    var_selic = round(selic - selic_63, 2)

    if var_selic >= 0.25 or juro_real_br >= 6.0:
        ciclo_br = "RESTRITIVO / HAWKISH" if var_selic >= 0.25 else "JURO REAL CONTRACIONISTA"
    elif var_selic <= -0.25 or juro_real_br <= 3.0:
        ciclo_br = "EXPANSIONISTA / CORTE"
    else:
        ciclo_br = "NEUTRO / MANUTENÇÃO"

    fed = painel.fed_funds.valor_asof(ts_q, 4.5)
    us10 = painel.us10y.valor_asof(ts_q, 4.2)
    us2 = painel.us2y.valor_asof(ts_q, 4.1)
    cpi_us = painel.us_cpi_12m_divulgado.valor_asof(ts_q, 2.8)
    us_real = painel.us_real_10y.valor_asof(ts_q, calcular_juro_real_fisher_aa(us10, cpi_us))
    curva = round(us10 - us2, 2)

    jan_vix = painel.vix.janela_asof(ts_q, 60)
    vix_atual = jan_vix[-1] if jan_vix else 18.0
    if len(jan_vix) >= 20:
        mu_v = sum(jan_vix) / float(len(jan_vix))
        sd_v = math.sqrt(sum((x - mu_v) ** 2 for x in jan_vix) / float(len(jan_vix)))
        vix_z = round((vix_atual - mu_v) / max(sd_v, 0.5), 2)
    else:
        vix_z = 0.0

    jan_dxy = painel.dxy.janela_asof(ts_q, 22)
    if len(jan_dxy) >= 21 and jan_dxy[-21] > 0:
        rets_d = [(jan_dxy[k] - jan_dxy[k - 1]) / max(jan_dxy[k - 1], 1e-9) for k in range(1, len(jan_dxy))]
        sd_d = math.sqrt(sum(r * r for r in rets_d) / float(len(rets_d)))
        dxy_z = round(((jan_dxy[-1] - jan_dxy[-21]) / jan_dxy[-21]) / max(sd_d * math.sqrt(20.0), 0.004), 2)
    else:
        dxy_z = 0.0

    if vix_atual >= 26.0 or vix_z >= 1.6:
        regime_liq = "RISK-OFF (ESTRESSE DE VOLATILIDADE)"
    elif vix_atual <= 16.5 and us_real <= 1.8:
        regime_liq = "RISK-ON (LIQUIDEZ FAVORÁVEL)"
    else:
        regime_liq = "SELETIVO / LIQUIDEZ MODERADA"

    ev_nome, ev_horas, ev_alerta = avaliar_risco_calendario_monetario(ts_q)

    return EstadoMacroPointInTime(
        ts_consulta=ts_q,
        selic_meta_aa=round(selic, 2),
        ipca_12m_aa=round(ipca12, 2),
        juro_real_br_aa=juro_real_br,
        variacao_selic_63d=var_selic,
        ciclo_monetario_br=ciclo_br,
        fed_funds_aa=round(fed, 2),
        us10y_aa=round(us10, 2),
        us2y_aa=round(us2, 2),
        curva_us_10y2y=curva,
        us_real_yield_10y=round(us_real, 2),
        cpi_us_12m_aa=round(cpi_us, 2),
        diff_juros_br_us=round(selic - fed, 2),
        vix_nivel=round(vix_atual, 2),
        vix_zscore_60d=vix_z,
        dxy_ret_20d_z=dxy_z,
        regime_liquidez_global=regime_liq,
        proximo_evento_monetario=ev_nome,
        horas_ate_evento=ev_horas,
        alerta_risco_evento=ev_alerta,
    )


def _obter_cotacao_driver_rapida(
    simbolo_yf: str,
    http_get: Optional[Callable[..., Any]] = None,
) -> Optional[Tuple[float, float]]:
    """Retorna `(preco_atual, variacao_pct_dia)` com cache de 3 min para drivers intradiários."""
    agora_m = time.monotonic()
    if simbolo_yf in _CACHE_DRIVERS_INTRADIARIOS:
        ts_c, p_c, v_c = _CACHE_DRIVERS_INTRADIARIOS[simbolo_yf]
        if (agora_m - ts_c) <= _TTL_DRIVER_INTRADIARIO_S:
            return p_c, v_c

    getter = http_get or requests.get
    try:
        resp = getter(
            f"https://query2.finance.yahoo.com/v8/finance/chart/{simbolo_yf}",
            params={"interval": "1d", "range": "5d", "includePrePost": "false"},
            headers=_HEADERS_MACRO,
            timeout=4,
        )
        if getattr(resp, "status_code", 0) != 200:
            return None
        res0 = ((resp.json() or {}).get("chart", {}).get("result") or [{}])[0] or {}
        meta = res0.get("meta") or {}
        closes = [
            float(x)
            for x in (((res0.get("indicators", {}).get("quote") or [{}])[0] or {}).get("close") or [])
            if x is not None and float(x) > 0
        ]
        p_atual = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0.0))
        p_ant = float(meta.get("chartPreviousClose") or meta.get("previousClose") or (closes[-2] if len(closes) >= 2 else p_atual))
        if p_atual <= 0:
            return None
        var_pct = ((p_atual - p_ant) / p_ant * 100.0) if p_ant > 0 else 0.0
        _CACHE_DRIVERS_INTRADIARIOS[simbolo_yf] = (agora_m, p_atual, var_pct)
        return p_atual, var_pct
    except Exception:
        return None


def formatar_linha_macro_curta(
    estado: EstadoMacroPointInTime,
    screener: str,
    intervalo: str = "1d",
    simbolo: str = "",
    permitir_rede_intraday: bool = True,
) -> str:
    """Formata resumo macroeconômico enxuto adaptado tanto ao mercado quanto ao horizonte temporal:
    - Swing/Position (`4h`, `1d`, `1w`): Ciclo Monetário (Selic/IPCA/Juro Real de Fisher, Fed, Curva 10Y-2Y e VIX).
    - Day Trade Intradiário (`5m`, `15m`, `30m`, `1h`): Fatores de fluxo em tempo real (Brent, Dólar, ADR/EWZ, S&P/DXY e VIX),
      evitando poluir gráficos curtos com variáveis mensais estáticas.
    """
    alerta_ev = f" · ⚠️ {estado.proximo_evento_monetario} em {estado.horas_ate_evento:.0f}h" if estado.alerta_risco_evento else ""
    tf = (intervalo or "1d").strip().lower()
    scr = (screener or "").strip().lower()
    sim = (simbolo or "").strip().upper()

    if tf in ("5m", "15m", "30m", "1h"):
        partes_intra: List[str] = []
        if permitir_rede_intraday:
            if scr == "brazil" and not sim.endswith("34"):
                if sim in ("PETR4", "PETR3", "PRIO3", "RECV3", "BRAV3"):
                    brent = _obter_cotacao_driver_rapida("BZ=F")
                    if brent:
                        partes_intra.append(f"Brent US$ {brent[0]:.2f} ({brent[1]:+.1f}%)")
                usd = _obter_cotacao_driver_rapida("BRL=X")
                if usd:
                    partes_intra.append(f"Dólar R$ {usd[0]:.2f} ({usd[1]:+.1f}%)")
                adr_sym = _MAPA_ADR_B3.get(sim)
                if adr_sym:
                    adr = _obter_cotacao_driver_rapida(adr_sym)
                    if adr:
                        partes_intra.append(f"ADR {adr_sym} {adr[1]:+.1f}%")
                else:
                    ewz = _obter_cotacao_driver_rapida("EWZ")
                    if ewz:
                        partes_intra.append(f"EWZ {ewz[1]:+.1f}%")
            elif scr == "crypto":
                if sim != "BTCUSDT":
                    btc = _obter_cotacao_driver_rapida("BTC-USD")
                    if btc:
                        partes_intra.append(f"BTC {btc[1]:+.1f}%")
                sp = _obter_cotacao_driver_rapida("ES=F")
                if sp:
                    partes_intra.append(f"S&P Fut {sp[1]:+.1f}%")
                dxy = _obter_cotacao_driver_rapida("DX-Y.NYB")
                if dxy:
                    partes_intra.append(f"DXY {dxy[0]:.1f} ({dxy[1]:+.1f}%)")
            else:
                sp = _obter_cotacao_driver_rapida("ES=F")
                if sp:
                    partes_intra.append(f"S&P Fut {sp[1]:+.1f}%")
                dxy = _obter_cotacao_driver_rapida("DX-Y.NYB")
                if dxy:
                    partes_intra.append(f"DXY {dxy[0]:.1f} ({dxy[1]:+.1f}%)")

        partes_intra.append(f"VIX {estado.vix_nivel:.1f} ({estado.regime_liquidez_global.split()[0]})")
        return (" · ".join(partes_intra) + alerta_ev).replace(".", ",")

    if scr == "brazil" and not sim.endswith("34"):
        return (
            f"Selic {estado.selic_meta_aa:.2f}% (IPCA {estado.ipca_12m_aa:.1f}% · Real Fisher {estado.juro_real_br_aa:+.2f}%) · "
            f"Fed {estado.fed_funds_aa:.2f}% · VIX {estado.vix_nivel:.1f}{alerta_ev}"
        ).replace(".", ",")
    return (
        f"Fed {estado.fed_funds_aa:.2f}% · US10Y {estado.us10y_aa:.2f}% (Curva {estado.curva_us_10y2y:+.2f}pp) · "
        f"VIX {estado.vix_nivel:.1f} ({estado.regime_liquidez_global.split()[0]}){alerta_ev}"
    ).replace(".", ",")


def estado_macro_para_dict(estado: EstadoMacroPointInTime) -> Dict[str, Any]:
    return asdict(estado)
