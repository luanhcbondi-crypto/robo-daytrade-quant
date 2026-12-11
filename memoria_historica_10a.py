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

import datetime as dt
import json
import math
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
