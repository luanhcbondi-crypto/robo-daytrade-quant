"""Memória Histórica Causal de 10 Anos (Temporal RAG Estrito / Zero Data Leakage).

Responsabilidades:
1. Cruzar oscilações extremas passadas do ativo (>= 2.0σ em janelas históricas fechadas)
   com eventos econômicos, monetários e setoriais auditados (`data/eventos_macro_10a.json`)
   e o estado macroeconômico exato daquela data (`Selic`, `Fed Funds`, `US10Y`, `VIX`).
2. Calcular a taxa de acerto condicional e Esperança Matemática do padrão técnico
   especificamente nos períodos dos últimos 10 anos que compartilhavam o MESMO regime
   monetário atual (ex.: juro restritivo vs. juro expansionista).
3. Blindagem temporal: toda consulta recebe `ts_limite_max` e bloqueia qualquer evento
   ou barra com timestamp superior ao instante analisado. Nenhum texto deste módulo
   entra na matriz `X` do XGBoost (uso exclusivo pós-inferência e grounding factual do LLM).
"""

from __future__ import annotations

import calendar
import datetime as dt
import html
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from macro_engine import PainelMacro10Anos, calcular_juro_real_fisher_aa, obter_estado_macro_asof

EVENTOS_MACRO_PATH = Path(__file__).resolve().parent / "data" / "eventos_macro_10a.json"

_PESO_ESCOPO_ESPECIFICO: Dict[str, float] = {
    "PETROLEO": 3.2,
    "MINERIO": 3.2,
    "CRIPTO": 3.0,
    "METAIS": 2.8,
    "CAMBIO_BR": 2.6,
    "TECH_US": 2.4,
    "BRASIL": 1.5,
    "GLOBAL": 1.0,
}


@dataclass(frozen=True)
class EventoCatalogado10A:
    id: str
    data_inicio: str
    data_fim: str
    ts_inicio: float
    ts_fim: float
    escopos: Tuple[str, ...]
    titulo: str
    regime_monetario: str
    mecanismo_causal: str


@dataclass(frozen=True)
class EpisodioHistoricoCausal:
    periodo_ym: str
    data_inicio_iso: str
    data_fim_iso: str
    variacao_pct: float
    z_score_sigma: float
    evento_id: str
    titulo_evento: str
    motivo_verificado: str
    selic_epoca_aa: float
    fed_epoca_aa: float
    vix_epoca: float


@dataclass
class ResumoMemoria10Anos:
    regime_monetario_atual: str
    ocorrencias_mesmo_regime: int = 0
    wr_mesmo_regime_pct: float = 0.0
    ev_mesmo_regime_r: float = 0.0
    episodios: List[EpisodioHistoricoCausal] = field(default_factory=list)
    linha_resumo_curta: str = ""

    def episodios_para_dict(self) -> List[Dict[str, Any]]:
        return [asdict(ep) for ep in self.episodios]


_CACHE_EVENTOS: Optional[List[EventoCatalogado10A]] = None


def carregar_eventos_macro_10a(caminho: Path = EVENTOS_MACRO_PATH) -> List[EventoCatalogado10A]:
    global _CACHE_EVENTOS
    if _CACHE_EVENTOS is not None and caminho == EVENTOS_MACRO_PATH:
        return _CACHE_EVENTOS
    if not caminho.exists():
        return []
    try:
        bruto = json.loads(caminho.read_text(encoding="utf-8"))
        eventos: List[EventoCatalogado10A] = []
        for item in bruto:
            if not isinstance(item, dict):
                continue
            d_ini = str(item.get("data_inicio") or "").strip()
            d_fim = str(item.get("data_fim") or "").strip()
            if not d_ini or not d_fim:
                continue
            ts_ini = dt.datetime.fromisoformat(f"{d_ini}T00:00:00+00:00").timestamp()
            ts_fim = dt.datetime.fromisoformat(f"{d_fim}T23:59:59+00:00").timestamp()
            eventos.append(
                EventoCatalogado10A(
                    id=str(item.get("id") or ""),
                    data_inicio=d_ini,
                    data_fim=d_fim,
                    ts_inicio=ts_ini,
                    ts_fim=ts_fim,
                    escopos=tuple(str(x).upper() for x in (item.get("escopos") or ["GLOBAL"])),
                    titulo=str(item.get("titulo") or ""),
                    regime_monetario=str(item.get("regime_monetario") or "JURO_NEUTRO"),
                    mecanismo_causal=str(item.get("mecanismo_causal") or ""),
                )
            )
        if caminho == EVENTOS_MACRO_PATH:
            _CACHE_EVENTOS = eventos
        return eventos
    except Exception:
        return []


def mapear_tags_causais_ativo(simbolo: str, screener: str) -> Set[str]:
    sim = (simbolo or "").upper().strip()
    scr = (screener or "").lower().strip()
    if scr == "crypto" or sim.endswith("USDT") or sim in ("BTCUSD", "ETHUSD"):
        return {"CRIPTO", "GLOBAL"}
    if sim in ("PETR4", "PETR3", "PRIO3", "RECV3", "BRAV3"):
        return {"PETROLEO", "BRASIL", "GLOBAL"}
    if sim in ("VALE3", "GGBR4", "CSNA3", "CMIN3", "USIM5"):
        return {"MINERIO", "BRASIL", "GLOBAL"}
    if sim in ("XAUUSD", "XAGUSD"):
        return {"METAIS", "GLOBAL"}
    if sim in ("USDBRL", "WDO", "WDO1!"):
        return {"CAMBIO_BR", "BRASIL", "GLOBAL"}
    if sim.endswith("34") or sim == "IVVB11":
        return {"TECH_US", "CAMBIO_BR", "GLOBAL"}
    if scr == "brazil":
        return {"BRASIL", "GLOBAL"}
    return {"GLOBAL"}


def classificar_regime_monetario_asof(
    painel: Optional[PainelMacro10Anos],
    ts_consulta: float,
    screener: str,
    simbolo: str = "",
) -> str:
    """Classifica o regime de juros dominante do ativo em `ts_consulta` usando apenas dados passados."""
    if painel is None or ts_consulta <= 86400.0:
        return "JURO_NEUTRO"

    eh_domestico_br = (screener or "").lower() == "brazil" and not (simbolo or "").upper().endswith("34")
    if eh_domestico_br:
        selic = painel.selic_diaria.valor_asof(ts_consulta)
        selic_90 = painel.selic_diaria.valor_asof(ts_consulta - 90.0 * 86400.0)
        ipca = painel.ipca_12m_divulgado.valor_asof(ts_consulta)
        if math.isnan(selic):
            return "JURO_NEUTRO"
        var_s = 0.0 if math.isnan(selic_90) else (selic - selic_90)
        real_br = calcular_juro_real_fisher_aa(selic, ipca if not math.isnan(ipca) else 4.5)
        if var_s >= 0.25 or real_br >= 6.0 or selic >= 11.5:
            return "JURO_RESTRITIVO"
        if var_s <= -0.25 or real_br <= 3.0 or selic <= 7.0:
            return "JURO_EXPANSIONISTA"
        return "JURO_NEUTRO"

    fed = painel.fed_funds.valor_asof(ts_consulta)
    fed_90 = painel.fed_funds.valor_asof(ts_consulta - 90.0 * 86400.0)
    us_real = painel.us_real_10y.valor_asof(ts_consulta)
    if math.isnan(fed):
        return "JURO_NEUTRO"
    var_f = 0.0 if math.isnan(fed_90) else (fed - fed_90)
    if var_f >= 0.20 or (not math.isnan(us_real) and us_real >= 1.5) or fed >= 4.0:
        return "JURO_RESTRITIVO"
    if var_f <= -0.20 or fed <= 1.5:
        return "JURO_EXPANSIONISTA"
    return "JURO_NEUTRO"


def _rotulo_regime_curto(regime: str) -> str:
    if regime == "JURO_RESTRITIVO":
        return "Juro Restritivo"
    if regime == "JURO_EXPANSIONISTA":
        return "Juro Expansionista"
    return "Juro Neutro"


def calcular_win_rate_condicional_regime(
    ts_analogos: Sequence[float],
    resultados_r_analogos: Sequence[float],
    painel_macro: Optional[PainelMacro10Anos],
    ts_atual: float,
    screener: str,
    simbolo: str = "",
) -> Tuple[str, int, float, float]:
    """Avalia o desempenho histórico do padrão técnico estritamente sob o mesmo regime de juros atual."""
    regime_atual = classificar_regime_monetario_asof(painel_macro, ts_atual, screener, simbolo)
    if painel_macro is None or not ts_analogos or len(ts_analogos) != len(resultados_r_analogos):
        return regime_atual, 0, 0.0, 0.0

    rs_mesmo: List[float] = []
    for ts_i, r_liq in zip(ts_analogos, resultados_r_analogos):
        # Garantia anti-leakage estrita: somente ocorrências estritamente anteriores a ts_atual
        if ts_i <= 86400.0 or ts_i >= ts_atual:
            continue
        reg_i = classificar_regime_monetario_asof(painel_macro, ts_i, screener, simbolo)
        if reg_i == regime_atual:
            rs_mesmo.append(float(r_liq))

    n_m = len(rs_mesmo)
    if n_m == 0:
        return regime_atual, 0, 0.0, 0.0
    wins = sum(1 for r in rs_mesmo if r > 0.0)
    wr = round((wins / float(n_m)) * 100.0, 1)
    ev = round(sum(rs_mesmo) / float(n_m), 2)
    return regime_atual, n_m, wr, ev


def atribuir_causa_economica_episodio(
    ts_ini: float,
    ts_fim: float,
    variacao_pct: float,
    z_score_sigma: float,
    simbolo: str,
    screener: str,
    painel_macro: Optional[PainelMacro10Anos],
    ts_limite_max: Optional[float] = None,
    eventos_custom: Optional[Sequence[EventoCatalogado10A]] = None,
) -> EpisodioHistoricoCausal:
    """Associa um choque passado do ativo ao evento macro/setorial verificado e aos juros exatos da data."""
    limite = float(ts_limite_max) if ts_limite_max is not None else ts_fim
    dt_i = dt.datetime.fromtimestamp(ts_ini, tz=dt.timezone.utc)
    dt_f = dt.datetime.fromtimestamp(ts_fim, tz=dt.timezone.utc)
    periodo_ym = dt_i.strftime("%m/%Y")

    tags_ativo = mapear_tags_causais_ativo(simbolo, screener)
    catalogo = list(eventos_custom) if eventos_custom is not None else carregar_eventos_macro_10a()

    margem_s = 18.0 * 86400.0
    melhor_ev: Optional[EventoCatalogado10A] = None
    melhor_score = -1.0

    for ev in catalogo:
        # Bloqueio estrito contra eventos futuros em relação a `ts_limite_max`
        if ev.ts_inicio > limite:
            continue
        ev_fim_clamp = min(ev.ts_fim, limite)
        if (ts_fim + margem_s) < ev.ts_inicio or (ts_ini - margem_s) > ev_fim_clamp:
            continue
        intersecao_tags = tags_ativo.intersection(ev.escopos)
        if not intersecao_tags:
            continue
        peso_tag = max(_PESO_ESCOPO_ESPECIFICO.get(tg, 1.0) for tg in intersecao_tags)
        duracao_dias = max(1.0, (ev.ts_fim - ev.ts_inicio) / 86400.0)
        especificidade_janela = 1.0 / math.sqrt(duracao_dias + 7.0)
        score = peso_tag * (1.0 + 4.0 * especificidade_janela)
        if score > melhor_score:
            melhor_score = score
            melhor_ev = ev

    if painel_macro is not None:
        est_epoca = obter_estado_macro_asof(painel_macro, min(ts_fim, limite))
        selic_ep = est_epoca.selic_meta_aa
        fed_ep = est_epoca.fed_funds_aa
        vix_ep = est_epoca.vix_nivel
    else:
        selic_ep, fed_ep, vix_ep = 0.0, 0.0, 0.0

    if melhor_ev is not None:
        ev_id = melhor_ev.id
        titulo = melhor_ev.titulo
        if painel_macro is not None:
            motivo = (
                f"{melhor_ev.mecanismo_causal} "
                f"[Macro na data: Selic {selic_ep:.2f}%, Fed {fed_ep:.2f}%, VIX {vix_ep:.1f}]"
            )
        else:
            motivo = melhor_ev.mecanismo_causal
    else:
        ev_id = "OSCILACAO_ENDOGENA_SETORIAL"
        titulo = f"Choque Técnico/Setorial ({periodo_ym})"
        if painel_macro is not None:
            motivo = (
                f"Movimento endógeno/setorial sem choque macro extraordinário catalogado na janela "
                f"[Macro medido na data: Selic {selic_ep:.2f}%, Fed {fed_ep:.2f}%, VIX {vix_ep:.1f}]."
            )
        else:
            motivo = "Movimento endógeno/setorial sem choque macro extraordinário catalogado na janela."

    return EpisodioHistoricoCausal(
        periodo_ym=periodo_ym,
        data_inicio_iso=dt_i.strftime("%Y-%m-%d"),
        data_fim_iso=dt_f.strftime("%Y-%m-%d"),
        variacao_pct=round(variacao_pct, 2),
        z_score_sigma=round(z_score_sigma, 2),
        evento_id=ev_id,
        titulo_evento=titulo,
        motivo_verificado=motivo,
        selic_epoca_aa=selic_ep,
        fed_epoca_aa=fed_ep,
        vix_epoca=vix_ep,
    )


def detectar_maiores_choques_10a(
    velas_fechadas: Sequence[Tuple[float, float, float, float, float, float]],
    simbolo: str,
    screener: str,
    painel_macro: Optional[PainelMacro10Anos],
    intervalo: str = "1d",
    top_k: int = 3,
    ts_limite_max: Optional[float] = None,
    eventos_custom: Optional[Sequence[EventoCatalogado10A]] = None,
) -> List[EpisodioHistoricoCausal]:
    """Detecta os `top_k` maiores choques históricos fechados do ativo e atribui a causa macro verificada."""
    n = len(velas_fechadas)
    if n < 80 or velas_fechadas[-1][0] <= 86400.0:
        return []

    tf = (intervalo or "1d").lower()
    span_anos = (float(velas_fechadas[-1][0]) - float(velas_fechadas[0][0])) / (365.25 * 86400.0)
    if tf not in ("4h", "1d", "1w") or span_anos < 1.0:
        return []
    if tf == "1w":
        jan = 4
        dist_min = 12
    elif tf == "4h":
        jan = 30
        dist_min = 90
    else:
        jan = 10
        dist_min = 45

    limite = float(ts_limite_max) if ts_limite_max is not None else float(velas_fechadas[-1][0])
    retornos_janela: List[Tuple[int, float]] = []

    # Exclui a última barra (momento atual) e qualquer janela cujo fim ultrapasse `limite`
    for i in range(10, n - jan - 1):
        ts_fim_j = float(velas_fechadas[i + jan][0])
        if ts_fim_j >= limite:
            break
        c_ini = float(velas_fechadas[i][4])
        c_fim = float(velas_fechadas[i + jan][4])
        if c_ini <= 0 or c_fim <= 0:
            continue
        ret_pct = ((c_fim - c_ini) / c_ini) * 100.0
        retornos_janela.append((i, ret_pct))

    if len(retornos_janela) < 25:
        return []

    vals = [r for _, r in retornos_janela]
    mu = sum(vals) / float(len(vals))
    sd = math.sqrt(sum((r - mu) ** 2 for r in vals) / float(len(vals)))
    sd_safe = max(sd, 0.5)

    candidatos = sorted(
        ((idx_i, ret_p, abs(ret_p - mu) / sd_safe) for idx_i, ret_p in retornos_janela),
        key=lambda t: abs(t[1]),
        reverse=True,
    )

    escolhidos_idx: List[int] = []
    episodios: List[EpisodioHistoricoCausal] = []

    for idx_i, ret_p, z_sig in candidatos:
        if z_sig < 2.0 and episodios:
            break
        if any(abs(idx_i - j_ant) < dist_min for j_ant in escolhidos_idx):
            continue
        escolhidos_idx.append(idx_i)
        ts_ini = float(velas_fechadas[idx_i][0])
        ts_fim = float(velas_fechadas[idx_i + jan][0])
        ep = atribuir_causa_economica_episodio(
            ts_ini=ts_ini,
            ts_fim=ts_fim,
            variacao_pct=ret_p,
            z_score_sigma=z_sig,
            simbolo=simbolo,
            screener=screener,
            painel_macro=painel_macro,
            ts_limite_max=limite,
            eventos_custom=eventos_custom,
        )
        episodios.append(ep)
        if len(episodios) >= top_k:
            break

    return episodios


def construir_memoria_causal_10a(
    velas_fechadas: Sequence[Tuple[float, float, float, float, float, float]],
    simbolo: str,
    screener: str,
    intervalo: str,
    painel_macro: Optional[PainelMacro10Anos],
    ts_analogos: Sequence[float],
    resultados_r_analogos: Sequence[float],
    ts_limite_max: Optional[float] = None,
) -> ResumoMemoria10Anos:
    """Consolida regime condicional + episódios históricos auditados para o card e prompt LLM."""
    if not velas_fechadas or velas_fechadas[-1][0] <= 86400.0:
        return ResumoMemoria10Anos(regime_monetario_atual="JURO_NEUTRO")

    ts_ref = float(ts_limite_max) if ts_limite_max is not None else float(velas_fechadas[-1][0])
    reg_atual, n_reg, wr_reg, ev_reg = calcular_win_rate_condicional_regime(
        ts_analogos=ts_analogos,
        resultados_r_analogos=resultados_r_analogos,
        painel_macro=painel_macro,
        ts_atual=ts_ref,
        screener=screener,
        simbolo=simbolo,
    )

    episodios = detectar_maiores_choques_10a(
        velas_fechadas=velas_fechadas,
        simbolo=simbolo,
        screener=screener,
        painel_macro=painel_macro,
        intervalo=intervalo,
        top_k=3,
        ts_limite_max=ts_ref,
    )

    partes_linha: List[str] = []
    total_analogos = len(resultados_r_analogos)
    # Anti-dupla contagem: só exibe estatística condicional do regime quando a amostra total atravessou
    # múltiplos ciclos monetários (`n_reg` é um subconjunto estrito < 92% do total de ocorrências).
    tem_contraste_de_regimes = (n_reg >= 5) and (total_analogos >= 8) and (n_reg < int(total_analogos * 0.92))
    if tem_contraste_de_regimes:
        partes_linha.append(
            f"{_rotulo_regime_curto(reg_atual)}: {n_reg}x (Acerto {wr_reg:.1f}% · EV {ev_reg:+.2f}R)".replace(".", ",")
        )
    if episodios:
        ep0 = episodios[0]
        titulo_curto = ep0.titulo_evento.split("(")[0].split("—")[-1].strip()
        if len(titulo_curto) > 42:
            titulo_curto = titulo_curto[:39].rstrip() + "..."
        var_fmt = f"{ep0.variacao_pct:+.1f}%".replace(".", ",")
        partes_linha.append(f"Choque 10a: {ep0.periodo_ym} ({var_fmt} · {titulo_curto})")

    return ResumoMemoria10Anos(
        regime_monetario_atual=reg_atual,
        ocorrencias_mesmo_regime=n_reg,
        wr_mesmo_regime_pct=wr_reg,
        ev_mesmo_regime_r=ev_reg,
        episodios=episodios,
        linha_resumo_curta=" · ".join(partes_linha),
    )


# ==============================================================================
# CONSULTA DETERMINÍSTICA A DADOS PASSADOS (PREÇOS DE TELA, DIVIDENDOS E MACRO 10A)
# ==============================================================================
_MESES_PT_MAP: Dict[str, int] = {
    "janeiro": 1, "jan": 1,
    "fevereiro": 2, "fev": 2,
    "marco": 3, "março": 3, "mar": 3,
    "abril": 4, "abr": 4,
    "maio": 5, "mai": 5,
    "junho": 6, "jun": 6,
    "julho": 7, "jul": 7,
    "agosto": 8, "ago": 8,
    "setembro": 9, "set": 9,
    "outubro": 10, "out": 10,
    "novembro": 11, "nov": 11,
    "dezembro": 12, "dez": 12,
}

_EPISODIOS_NOMEADOS_RAPIDOS: Tuple[Tuple[str, str, str, str], ...] = (
    (r"\b(?:pandemia|covid(?:-?19)?|circuit\s*breaker\s*de\s*2020|crash\s*de\s*2020)\b", "Crise COVID-19 (Fev–Abr/2020)", "2020-02-20", "2020-04-30"),
    (r"\bjoesley(?:\s*day)?\b", "Choque 'Joesley Day' (Mai/2017)", "2017-05-15", "2017-05-31"),
    (r"\bcaminhoneiros\b", "Greve dos Caminhoneiros (Mai–Jun/2018)", "2018-05-18", "2018-06-20"),
    (r"\bbrumadinho\b", "Rompimento em Brumadinho (Jan–Fev/2019)", "2019-01-24", "2019-02-20"),
    (r"\bftx\b", "Quebra da Exchange FTX (Nov/2022)", "2022-11-05", "2022-11-28"),
    (r"\b(?:terra\s*luna|colapso\s+da\s+luna|\bluna\b|\bust\b)\b", "Colapso Terra/Luna (Mai–Jun/2022)", "2022-05-05", "2022-06-25"),
    (r"\b(?:svb|silicon\s+valley\s+bank|bancos\s+regionais)\b", "Crise Bancária SVB (Mar/2023)", "2023-03-08", "2023-04-05"),
    (r"\b(?:guerra\s+da\s+ucr[âa]nia|invas[ãa]o\s+da\s+ucr[âa]nia)\b", "Choque Guerra Rússia-Ucrânia (1S/2022)", "2022-02-22", "2022-06-30"),
)


@dataclass(frozen=True)
class PeriodoConsultaHistorica:
    rotulo_periodo: str
    ts_inicio: float
    ts_fim: float
    eh_data_pontual: bool = False
    eh_panorama_10a: bool = False


@dataclass
class ResultadoConsultaPassado:
    encontrou_dados: bool
    rotulo_periodo: str
    simbolo: str = ""
    contexto_factual_llm: str = ""
    card_html_deterministico: str = ""


def _fmt_moeda_hist(valor: float, moeda: str, casas: int) -> str:
    s = f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if (moeda or "").strip().lower() == "pts":
        return f"{s} pts"
    return f"{moeda} {s}".strip()


def extrair_periodo_historico_da_pergunta(
    texto: str,
    agora_utc: Optional[dt.datetime] = None,
) -> Optional[PeriodoConsultaHistorica]:
    """Identifica datas, meses, anos, eventos históricos ou pedidos de recordes de 10 anos na pergunta."""
    if not texto:
        return None
    now_dt = agora_utc or dt.datetime.now(dt.timezone.utc)
    t_low = texto.lower().strip()

    # 1. Episódios históricos nomeados (pandemia, Joesley Day, Brumadinho, FTX, caminhoneiros...)
    for padrao_ep, rotulo_ep, d_ini_ep, d_fim_ep in _EPISODIOS_NOMEADOS_RAPIDOS:
        if re.search(padrao_ep, t_low):
            ts_i = dt.datetime.fromisoformat(f"{d_ini_ep}T00:00:00+00:00").timestamp()
            ts_f = dt.datetime.fromisoformat(f"{d_fim_ep}T23:59:59+00:00").timestamp()
            return PeriodoConsultaHistorica(rotulo_ep, ts_i, min(ts_f, now_dt.timestamp()))

    # 2. Data específica DD/MM/YYYY ou YYYY-MM-DD
    m_dmy = re.search(r"\b([0-3]?\d)/([01]?\d)/(20(?:1[4-9]|2\d))\b", t_low)
    if m_dmy:
        dia, mes, ano = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        try:
            alvo_d = dt.datetime(ano, mes, dia, 23, 59, 59, tzinfo=dt.timezone.utc)
            return PeriodoConsultaHistorica(
                f"{dia:02d}/{mes:02d}/{ano}",
                alvo_d.timestamp() - 5.0 * 86400.0,
                min(alvo_d.timestamp(), now_dt.timestamp()),
                eh_data_pontual=True,
            )
        except ValueError:
            pass

    m_iso = re.search(r"\b(20(?:1[4-9]|2\d))-([01]\d)-([0-3]\d)\b", t_low)
    if m_iso:
        ano, mes, dia = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            alvo_d = dt.datetime(ano, mes, dia, 23, 59, 59, tzinfo=dt.timezone.utc)
            return PeriodoConsultaHistorica(
                f"{dia:02d}/{mes:02d}/{ano}",
                alvo_d.timestamp() - 5.0 * 86400.0,
                min(alvo_d.timestamp(), now_dt.timestamp()),
                eh_data_pontual=True,
            )
        except ValueError:
            pass

    # 3. Data por extenso: "18 de março de 2020" ou "março de 2020" / "mar/2020"
    nomes_meses_rx = "|".join(sorted(_MESES_PT_MAP.keys(), key=len, reverse=True))
    m_ext_dia = re.search(rf"\b([0-3]?\d)\s+de\s+({nomes_meses_rx})\s+(?:de\s+)?(20(?:1[4-9]|2\d))\b", t_low)
    if m_ext_dia:
        dia = int(m_ext_dia.group(1))
        mes = _MESES_PT_MAP[m_ext_dia.group(2)]
        ano = int(m_ext_dia.group(3))
        try:
            alvo_d = dt.datetime(ano, mes, dia, 23, 59, 59, tzinfo=dt.timezone.utc)
            return PeriodoConsultaHistorica(
                f"{dia:02d}/{mes:02d}/{ano}",
                alvo_d.timestamp() - 5.0 * 86400.0,
                min(alvo_d.timestamp(), now_dt.timestamp()),
                eh_data_pontual=True,
            )
        except ValueError:
            pass

    m_mes_ano = re.search(rf"\b({nomes_meses_rx})\s*(?:de\s+|/|-|\s)\s*(20(?:1[4-9]|2\d))\b", t_low)
    if m_mes_ano:
        mes = _MESES_PT_MAP[m_mes_ano.group(1)]
        ano = int(m_mes_ano.group(2))
        ult_dia = calendar.monthrange(ano, mes)[1]
        ts_i = dt.datetime(ano, mes, 1, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        ts_f = dt.datetime(ano, mes, ult_dia, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp()
        return PeriodoConsultaHistorica(f"{mes:02d}/{ano}", ts_i, min(ts_f, now_dt.timestamp()))

    m_mm_yyyy = re.search(r"(?<![0-9/])\b(0?[1-9]|1[0-2])/(20(?:1[4-9]|2\d))\b", t_low)
    if m_mm_yyyy:
        mes, ano = int(m_mm_yyyy.group(1)), int(m_mm_yyyy.group(2))
        ult_dia = calendar.monthrange(ano, mes)[1]
        ts_i = dt.datetime(ano, mes, 1, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        ts_f = dt.datetime(ano, mes, ult_dia, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp()
        return PeriodoConsultaHistorica(f"{mes:02d}/{ano}", ts_i, min(ts_f, now_dt.timestamp()))

    # 4. Intervalo entre dois anos ("entre 2020 e 2022", "de 2018 a 2021")
    m_faixa = re.search(r"\b(?:entre|de)\s+(20(?:1[4-9]|2\d))\s+(?:e|a|at[ée])\s+(20(?:1[4-9]|2\d))\b", t_low)
    if m_faixa:
        a1, a2 = sorted((int(m_faixa.group(1)), int(m_faixa.group(2))))
        ts_i = dt.datetime(a1, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        ts_f = dt.datetime(a2, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp()
        return PeriodoConsultaHistorica(f"{a1} a {a2}", ts_i, min(ts_f, now_dt.timestamp()))

    # 5. Ano específico ("em 2020", "ano de 2022", "desde 2021", ou ano passado explícito < ano atual)
    m_ano_prep = re.search(r"\b(?:em|no\s+ano\s+de|ano\s+de|ano|de|desde|durante)\s+(20(?:1[4-9]|2\d))\b", t_low)
    if m_ano_prep:
        ano = int(m_ano_prep.group(1))
        if ano <= now_dt.year:
            ts_i = dt.datetime(ano, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp()
            ts_f = (
                now_dt.timestamp()
                if "desde" in m_ano_prep.group(0)
                else min(dt.datetime(ano, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp(), now_dt.timestamp())
            )
            rot = f"Desde {ano}" if "desde" in m_ano_prep.group(0) else f"Ano de {ano}"
            return PeriodoConsultaHistorica(rot, ts_i, ts_f)

    # 6. Expressões relativas ("ano passado", "mês passado", "há X anos", "X meses atrás", "nos últimos X anos")
    if re.search(r"\bano\s+passado\b", t_low):
        ano_p = now_dt.year - 1
        ts_i = dt.datetime(ano_p, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        ts_f = dt.datetime(ano_p, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp()
        return PeriodoConsultaHistorica(f"Ano de {ano_p}", ts_i, ts_f)

    if re.search(r"\bm[êe]s\s+passado\b", t_low):
        ano_m = now_dt.year if now_dt.month > 1 else (now_dt.year - 1)
        mes_m = (now_dt.month - 1) if now_dt.month > 1 else 12
        ult_d = calendar.monthrange(ano_m, mes_m)[1]
        ts_i = dt.datetime(ano_m, mes_m, 1, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        ts_f = dt.datetime(ano_m, mes_m, ult_d, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp()
        return PeriodoConsultaHistorica(f"{mes_m:02d}/{ano_m}", ts_i, ts_f)

    m_ult_anos = re.search(r"\bnos\s+[úu]ltimos\s+(\d{1,2})\s+anos?\b", t_low)
    if m_ult_anos:
        n_a = max(1, min(10, int(m_ult_anos.group(1))))
        return PeriodoConsultaHistorica(
            f"Últimos {n_a} ano(s)",
            now_dt.timestamp() - n_a * 365.25 * 86400.0,
            now_dt.timestamp(),
        )

    m_ha_anos = re.search(r"\b(?:(?:h[áa]|faz)\s+(\d{1,2})\s+anos?|(\d{1,2})\s+anos?\s+atr[áa]s)\b", t_low)
    if m_ha_anos:
        n_a = max(1, min(10, int(m_ha_anos.group(1) or m_ha_anos.group(2))))
        ts_alvo = now_dt.timestamp() - n_a * 365.25 * 86400.0
        dt_a = dt.datetime.fromtimestamp(ts_alvo, tz=dt.timezone.utc)
        return PeriodoConsultaHistorica(
            f"{dt_a.strftime('%d/%m/%Y')} (há {n_a} ano(s))",
            ts_alvo - 5.0 * 86400.0,
            ts_alvo,
            eh_data_pontual=True,
        )

    m_ha_meses = re.search(r"\b(?:(?:h[áa]|faz)\s+(\d{1,2})\s+meses?|(\d{1,2})\s+meses?\s+atr[áa]s)\b", t_low)
    if m_ha_meses:
        n_m = max(1, min(60, int(m_ha_meses.group(1) or m_ha_meses.group(2))))
        ts_alvo = now_dt.timestamp() - n_m * 30.4375 * 86400.0
        dt_a = dt.datetime.fromtimestamp(ts_alvo, tz=dt.timezone.utc)
        return PeriodoConsultaHistorica(
            f"{dt_a.strftime('%d/%m/%Y')} (há {n_m} mês/meses)",
            ts_alvo - 5.0 * 86400.0,
            ts_alvo,
            eh_data_pontual=True,
        )

    # 7. Recordes históricos / Panorama de 10 anos sem ano específico
    if re.search(
        r"\b(?:m[áa]xima\s+hist[óo]rica|m[íi]nima\s+hist[óo]rica|\bath\b|recorde\s+hist[óo]rico|"
        r"maior(?:es)?\s+(?:queda|quedas|alta|altas|choque|choques|tombo|rali)|"
        r"quanto\s+j[áa]\s+(?:bateu|chegou|valeu|custou)|dados?\s+passados?|hist[óo]rico\s+de\s+10\s+anos)\b",
        t_low,
    ):
        return PeriodoConsultaHistorica(
            "Últimos 10 Anos",
            now_dt.timestamp() - 10.0 * 365.25 * 86400.0,
            now_dt.timestamp(),
            eh_panorama_10a=True,
        )

    return None


def consultar_dados_historicos_10a(
    periodo: PeriodoConsultaHistorica,
    painel_macro: Optional[PainelMacro10Anos],
    simbolo: str = "",
    screener: str = "",
    moeda: str = "R$",
    casas_decimais: int = 2,
    velas_nominais_10a: Sequence[Tuple[float, float, float, float, float, float]] = (),
    velas_ajustadas_10a: Sequence[Tuple[float, float, float, float, float, float]] = (),
    preco_atual_hoje: float = 0.0,
) -> ResultadoConsultaPassado:
    """Extrai preços históricos reais (nominais de tela e ajustados por proventos), taxas macro e eventos da época."""
    ts_i, ts_f = periodo.ts_inicio, periodo.ts_fim
    linhas_ctx: List[str] = [f"PERÍODO CONSULTADO: {periodo.rotulo_periodo}"]
    linhas_html: List[str] = []

    tem_ativo = bool(simbolo and (velas_nominais_10a or velas_ajustadas_10a))
    base_nom = list(velas_nominais_10a) if velas_nominais_10a else list(velas_ajustadas_10a)
    base_adj = list(velas_ajustadas_10a) if velas_ajustadas_10a else base_nom

    recorte_nom: List[Tuple[float, float, float, float, float, float]] = []
    recorte_adj: List[Tuple[float, float, float, float, float, float]] = []

    if tem_ativo and base_nom:
        recorte_nom = [v for v in base_nom if ts_i <= float(v[0]) <= (ts_f + 86400.0)]
        recorte_adj = [v for v in base_adj if ts_i <= float(v[0]) <= (ts_f + 86400.0)]
        # Se for consulta pontual em fim de semana/feriado, pega o pregão imediatamente anterior
        if not recorte_nom and periodo.eh_data_pontual:
            ant_nom = [v for v in base_nom if float(v[0]) <= (ts_f + 86400.0)]
            ant_adj = [v for v in base_adj if float(v[0]) <= (ts_f + 86400.0)]
            if ant_nom:
                recorte_nom = [ant_nom[-1]]
            if ant_adj:
                recorte_adj = [ant_adj[-1]]

    if tem_ativo and recorte_nom:
        if periodo.eh_data_pontual:
            v_ref = recorte_nom[-1]
            dt_ref = dt.datetime.fromtimestamp(float(v_ref[0]), tz=dt.timezone.utc).strftime("%d/%m/%Y")
            c_nom = float(v_ref[4])
            h_nom = float(v_ref[2])
            l_nom = float(v_ref[3])
            c_adj = float(recorte_adj[-1][4]) if recorte_adj else c_nom
            p_hoje = preco_atual_hoje if preco_atual_hoje > 0 else float(base_nom[-1][4])

            ret_ate_hoje_adj = ((p_hoje / c_adj) - 1.0) * 100.0 if c_adj > 0 else 0.0
            ret_ate_hoje_nom = ((p_hoje / c_nom) - 1.0) * 100.0 if c_nom > 0 else 0.0

            linhas_ctx.append(
                f"ATIVO {simbolo} EM {dt_ref}: Fechamento de tela = {_fmt_moeda_hist(c_nom, moeda, casas_decimais)} "
                f"(Mín {_fmt_moeda_hist(l_nom, moeda, casas_decimais)} / Máx {_fmt_moeda_hist(h_nom, moeda, casas_decimais)}). "
                f"Cotação hoje = {_fmt_moeda_hist(p_hoje, moeda, casas_decimais)} "
                f"(Variação nominal até hoje: {ret_ate_hoje_nom:+.1f}% | Retorno total c/ dividendos: {ret_ate_hoje_adj:+.1f}%)."
            )
            linhas_html.append(
                f"🕰️ <b>{html.escape(simbolo)} — Pregão de {dt_ref}</b>\n"
                f"💵 <b>Cotação de Tela na Data:</b> <b>{_fmt_moeda_hist(c_nom, moeda, casas_decimais)}</b> "
                f"<i>(Mín {_fmt_moeda_hist(l_nom, moeda, casas_decimais)} · Máx {_fmt_moeda_hist(h_nom, moeda, casas_decimais)})</i>"
            )
            if abs(ret_ate_hoje_adj - ret_ate_hoje_nom) >= 1.5:
                linhas_html.append(
                    f"📈 <b>Até Hoje ({_fmt_moeda_hist(p_hoje, moeda, casas_decimais)}):</b> "
                    f"Preço nominal <b>{ret_ate_hoje_nom:+.1f}%</b> · Total c/ dividendos <b>{ret_ate_hoje_adj:+.1f}%</b>".replace(".", ",")
                )
            else:
                linhas_html.append(
                    f"📈 <b>Até Hoje ({_fmt_moeda_hist(p_hoje, moeda, casas_decimais)}):</b> <b>{ret_ate_hoje_nom:+.1f}%</b>".replace(".", ",")
                )
        else:
            dt_i_str = dt.datetime.fromtimestamp(float(recorte_nom[0][0]), tz=dt.timezone.utc).strftime("%d/%m/%Y")
            dt_f_str = dt.datetime.fromtimestamp(float(recorte_nom[-1][0]), tz=dt.timezone.utc).strftime("%d/%m/%Y")
            o_ini = float(recorte_nom[0][1])
            c_fim = float(recorte_nom[-1][4])
            v_max = max(recorte_nom, key=lambda x: float(x[2]))
            v_min = min(recorte_nom, key=lambda x: float(x[3]))
            h_max, d_max = float(v_max[2]), dt.datetime.fromtimestamp(float(v_max[0]), tz=dt.timezone.utc).strftime("%d/%m/%Y")
            l_min, d_min = float(v_min[3]), dt.datetime.fromtimestamp(float(v_min[0]), tz=dt.timezone.utc).strftime("%d/%m/%Y")
            var_nom_pct = ((c_fim / o_ini) - 1.0) * 100.0 if o_ini > 0 else 0.0

            var_adj_pct = var_nom_pct
            if len(recorte_adj) >= 2 and float(recorte_adj[0][1]) > 0:
                var_adj_pct = ((float(recorte_adj[-1][4]) / float(recorte_adj[0][1])) - 1.0) * 100.0

            linhas_ctx.append(
                f"ATIVO {simbolo} ({dt_i_str} a {dt_f_str}, {len(recorte_nom)} pregões): "
                f"Abertura {_fmt_moeda_hist(o_ini, moeda, casas_decimais)} -> Fechamento {_fmt_moeda_hist(c_fim, moeda, casas_decimais)} "
                f"(Variação no período: {var_nom_pct:+.1f}% nominal | {var_adj_pct:+.1f}% c/ proventos). "
                f"Máxima de tela: {_fmt_moeda_hist(h_max, moeda, casas_decimais)} em {d_max} | "
                f"Mínima de tela: {_fmt_moeda_hist(l_min, moeda, casas_decimais)} em {d_min}."
            )
            extra_div = (
                f" <i>({var_adj_pct:+.1f}% c/ dividendos)</i>".replace(".", ",")
                if abs(var_adj_pct - var_nom_pct) >= 1.5
                else ""
            )
            linhas_html.append(
                f"🕰️ <b>{html.escape(simbolo)} — {html.escape(periodo.rotulo_periodo)}</b> <i>({dt_i_str} a {dt_f_str})</i>\n"
                f"💵 <b>De / Para (Tela):</b> {_fmt_moeda_hist(o_ini, moeda, casas_decimais)} → <b>{_fmt_moeda_hist(c_fim, moeda, casas_decimais)}</b> "
                f"(<b>{var_nom_pct:+.1f}%</b>{extra_div})\n".replace(".", ",")
                + f"📊 <b>Extremos no Período:</b> Máx <b>{_fmt_moeda_hist(h_max, moeda, casas_decimais)}</b> ({d_max}) · "
                f"Mín <b>{_fmt_moeda_hist(l_min, moeda, casas_decimais)}</b> ({d_min})"
            )

    # Contexto Macroeconômico Histórico Exato no Período
    tem_macro = painel_macro is not None and (len(painel_macro.selic_diaria) > 0 or len(painel_macro.vix) > 0)
    if tem_macro and painel_macro is not None:
        est_f = obter_estado_macro_asof(painel_macro, ts_f)
        est_i = obter_estado_macro_asof(painel_macro, max(ts_i, ts_f - 86400.0)) if periodo.eh_data_pontual else obter_estado_macro_asof(painel_macro, ts_i)
        vix_vals = [val for ts_v, val in painel_macro.vix.para_lista() if ts_i <= ts_v <= (ts_f + 86400.0)]
        vix_pico = max(vix_vals) if vix_vals else est_f.vix_nivel

        selic_str = (
            f"{est_f.selic_meta_aa:.2f}%"
            if abs(est_i.selic_meta_aa - est_f.selic_meta_aa) < 0.05
            else f"{est_i.selic_meta_aa:.2f}% → {est_f.selic_meta_aa:.2f}%"
        )
        fed_str = (
            f"{est_f.fed_funds_aa:.2f}%"
            if abs(est_i.fed_funds_aa - est_f.fed_funds_aa) < 0.05
            else f"{est_i.fed_funds_aa:.2f}% → {est_f.fed_funds_aa:.2f}%"
        )
        linhas_ctx.append(
            f"MACRO NA ÉPOCA ({periodo.rotulo_periodo}): Selic {selic_str} | IPCA 12m divulgado {est_f.ipca_12m_aa:.2f}% "
            f"(Juro Real Fisher {est_f.juro_real_br_aa:+.2f}%) | Fed Funds {fed_str} | US10Y {est_f.us10y_aa:.2f}% | "
            f"VIX fechamento {est_f.vix_nivel:.1f} (pico no período {vix_pico:.1f})."
        )
        cabecalho_macro = f"🕰️ <b>Cenário Macro — {html.escape(periodo.rotulo_periodo)}</b>\n" if not linhas_html else ""
        linhas_html.append(
            f"{cabecalho_macro}🌐 <b>Macro na Época:</b> Selic <b>{selic_str}</b> (IPCA {est_f.ipca_12m_aa:.1f}% · Real {est_f.juro_real_br_aa:+.1f}%) · "
            f"Fed <b>{fed_str}</b> · US10Y {est_f.us10y_aa:.2f}% · VIX {est_f.vix_nivel:.1f} (pico {vix_pico:.1f})".replace(".", ",")
        )

    # Eventos Econômicos Catalogados ou Maiores Choques Reais de 10 Anos
    if periodo.eh_panorama_10a and tem_ativo and len(base_adj) >= 120:
        choques_pan = detectar_maiores_choques_10a(
            velas_fechadas=base_adj,
            simbolo=simbolo,
            screener=screener,
            painel_macro=painel_macro,
            intervalo="1d",
            top_k=3,
        )
        if choques_pan:
            resumo_ch_html: List[str] = []
            for ch in choques_pan:
                linhas_ctx.append(
                    f"CHOQUE HISTÓRICO DO ATIVO ({ch.periodo_ym}, {ch.variacao_pct:+.1f}%, {ch.z_score_sigma:.1f}σ): "
                    f"{ch.titulo_evento} — {ch.motivo_verificado}"
                )
                resumo_ch_html.append(
                    f"• <b>{ch.periodo_ym} ({ch.variacao_pct:+.1f}%):</b> {html.escape(ch.titulo_evento)}".replace(".", ",")
                )
            linhas_html.append("📌 <b>Maiores Choques em 10 Anos:</b>\n" + "\n".join(resumo_ch_html))
    else:
        tags_busca = (
            mapear_tags_causais_ativo(simbolo, screener)
            if simbolo
            else {"GLOBAL", "BRASIL", "CRIPTO", "PETROLEO", "MINERIO", "CAMBIO_BR"}
        )
        eventos_match: List[EventoCatalogado10A] = []
        for ev in carregar_eventos_macro_10a():
            if ev.ts_fim < (ts_i - 10.0 * 86400.0) or ev.ts_inicio > (ts_f + 10.0 * 86400.0):
                continue
            if tags_busca.intersection(ev.escopos):
                eventos_match.append(ev)

        if eventos_match:
            eventos_match.sort(key=lambda e: (e.ts_fim - e.ts_inicio))
            for ev in eventos_match[:2]:
                linhas_ctx.append(f"EVENTO ECONÔMICO VERIFICADO ({ev.data_inicio} a {ev.data_fim}): {ev.titulo} — {ev.mecanismo_causal}")
            ev0 = eventos_match[0]
            linhas_html.append(f"📌 <b>Contexto Econômico:</b> <b>{html.escape(ev0.titulo)}</b> — {html.escape(ev0.mecanismo_causal)}")

    encontrou = bool((tem_ativo and recorte_nom) or tem_macro or eventos_match)
    if not encontrou:
        return ResultadoConsultaPassado(False, periodo.rotulo_periodo, simbolo=simbolo)

    return ResultadoConsultaPassado(
        encontrou_dados=True,
        rotulo_periodo=periodo.rotulo_periodo,
        simbolo=simbolo,
        contexto_factual_llm="\n".join(linhas_ctx),
        card_html_deterministico="\n\n".join(linhas_html),
    )
