"""Script Reproduzível de Treinamento Purged Walk-Forward XGBoost v2.0 (29 Features Técnicas + Macro 10Y).

Fluxo completo sem vazamento temporal:
1. Atualiza e persiste o painel macroeconômico Point-in-Time de 10+ anos (`BCB SGS` Selic/IPCA c/ lag +15d,
   `FRED` Fed Funds/Treasuries/TIPS/CPI c/ lag +15d, `VIX`, `DXY` e Benchmarks).
2. Coleta 10 anos de velas diárias ajustadas por proventos (`adjclose` na B3), descarta velas abertas
   (`separar_velas_fechadas`) e extrai as 29 features causais + rótulos Triple-Barrier líquidos de custos e gaps.
3. Treina 4 domínios homogêneos (`b3`, `cripto`, `bdrs`, `fx_metais`) + fallback `geral` nas direções
   `COMPRA` e `VENDA` (10 artefatos `.ubj` + `.meta.json`), removendo artefatos legados `xgb_global_*`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from bot_daytrade import (
    CARTEIRA_SWING_B3,
    CARTEIRA_SWING_CRIPTO,
    CARTEIRA_SWING_GLOBAL_MACRO,
    AtivoMonitorado,
    obter_historico_10_anos,
)
from macro_engine import PainelMacro10Anos, carregar_painel_macro_10_anos
from quant_xgboost import (
    FEATURE_NAMES,
    MODELS_DIR_DEFAULT,
    rotular_triple_barrier_causal,
    separar_velas_fechadas,
    treinar_e_serializar_modelo_xgb,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("TreinoXGBWalkForwardV2")

# Carteiras especializadas para evitar mistura de dinâmicas opostas no mesmo Booster
ATIVOS_TREINO_BDRS: Tuple[AtivoMonitorado, ...] = tuple(
    [a for a in CARTEIRA_SWING_GLOBAL_MACRO if a.simbolo.endswith("34") or a.simbolo == "IVVB11"]
    + [
        AtivoMonitorado("NFLX34", "BMFBOVESPA", "brazil", "R$", 2, False),
        AtivoMonitorado("MELI34", "BMFBOVESPA", "brazil", "R$", 2, False),
        AtivoMonitorado("BERK34", "BMFBOVESPA", "brazil", "R$", 2, False),
        AtivoMonitorado("DISB34", "BMFBOVESPA", "brazil", "R$", 2, False),
    ]
)

ATIVOS_TREINO_FX_METAIS: Tuple[AtivoMonitorado, ...] = (
    AtivoMonitorado("XAUUSD", "OANDA", "cfd", "US$", 2, False),
    AtivoMonitorado("XAGUSD", "OANDA", "cfd", "US$", 3, False),
    AtivoMonitorado("USDBRL", "FX_IDC", "forex", "R$", 4, False),
    AtivoMonitorado("EURUSD", "FX_IDC", "forex", "US$", 4, False),
    AtivoMonitorado("GBPUSD", "FX_IDC", "forex", "US$", 4, False),
    AtivoMonitorado("USDJPY", "FX_IDC", "forex", "JPY", 3, False),
    AtivoMonitorado("AUDUSD", "FX_IDC", "forex", "US$", 4, False),
    AtivoMonitorado("USDCAD", "FX_IDC", "forex", "CAD", 4, False),
)

ATIVOS_TREINO_B3: Tuple[AtivoMonitorado, ...] = tuple(
    [a for a in CARTEIRA_SWING_B3 if a.simbolo != "JBSS3"][:18]
    + [
        AtivoMonitorado("IBOV", "BMFBOVESPA", "brazil", "pts", 0, False),
        AtivoMonitorado("BOVA11", "BMFBOVESPA", "brazil", "R$", 2, False),
    ]
)


def coletar_dataset_segmento(
    ativos: Sequence[AtivoMonitorado],
    direcao: str,
    painel_macro: PainelMacro10Anos,
    horizonte_bars: int = 12,
    mult_atr_stop: float = 1.8,
    rr_alvo: float = 1.5,
    custo_r: float = 0.06,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    xs_all: List[np.ndarray] = []
    ys_all: List[np.ndarray] = []
    rs_all: List[np.ndarray] = []
    ts_all: List[np.ndarray] = []
    usados: List[str] = []

    for ativo in ativos:
        velas_brutas, fonte = obter_historico_10_anos(ativo)
        velas_fechadas, _ = separar_velas_fechadas(velas_brutas, intervalo="1d")
        if len(velas_fechadas) < 260:
            logger.warning("[%s] Histórico fechado insuficiente (%d velas) — ignorando.", ativo.simbolo, len(velas_fechadas))
            continue

        X_a, y_a, r_a, ts_a = rotular_triple_barrier_causal(
            velas_fechadas=velas_fechadas,
            direcao=direcao,
            horizonte_bars=horizonte_bars,
            mult_atr_stop=mult_atr_stop,
            rr_alvo=rr_alvo,
            custo_r=custo_r,
            painel_macro=painel_macro,
            screener=ativo.screener,
            simbolo=ativo.simbolo,
            intervalo="1d",
        )
        if len(y_a) >= 40:
            xs_all.append(X_a)
            ys_all.append(y_a)
            rs_all.append(r_a)
            ts_all.append(ts_a)
            usados.append(f"{ativo.simbolo}({len(y_a)}x,{fonte})")

    if not xs_all:
        return (
            np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float64),
            [],
        )

    return (
        np.vstack(xs_all),
        np.concatenate(ys_all),
        np.concatenate(rs_all),
        np.concatenate(ts_all),
        usados,
    )


def _limpar_artefatos_legados(models_dir: Path) -> None:
    for legado in ("xgb_global_long.ubj", "xgb_global_long.meta.json", "xgb_global_short.ubj", "xgb_global_short.meta.json"):
        p = models_dir / legado
        if p.exists():
            p.unlink()
            logger.info("Artefato legado removido: %s", p.name)


def executar_treinamento_completo(
    models_dir: Path = MODELS_DIR_DEFAULT,
    forcar_atualizacao_macro: bool = False,
) -> Dict[str, Dict[str, object]]:
    painel_macro = carregar_painel_macro_10_anos(forcar_atualizacao=forcar_atualizacao_macro)
    logger.info(
        "Painel Macro 10Y carregado: Selic=%d obs | IPCA12m=%d obs | Fed=%d obs | US10Y=%d obs | VIX=%d obs | DXY=%d obs",
        len(painel_macro.selic_diaria),
        len(painel_macro.ipca_12m_divulgado),
        len(painel_macro.fed_funds),
        len(painel_macro.us10y),
        len(painel_macro.vix),
        len(painel_macro.dxy),
    )

    _limpar_artefatos_legados(models_dir)

    segmentos: Tuple[Tuple[str, Sequence[AtivoMonitorado], float, float], ...] = (
        ("b3", ATIVOS_TREINO_B3, 0.06, 0.09),
        ("cripto", CARTEIRA_SWING_CRIPTO[:12], 0.07, 0.07),
        ("bdrs", ATIVOS_TREINO_BDRS, 0.06, 0.08),
        ("fx_metais", ATIVOS_TREINO_FX_METAIS, 0.05, 0.05),
    )

    relatorio: Dict[str, Dict[str, object]] = {}
    pool_geral: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
        "COMPRA": [],
        "VENDA": [],
    }

    for nome_seg, carteira, custo_long, custo_short in segmentos:
        for direcao, tag_dir, custo in (
            ("COMPRA", "long", custo_long),
            ("VENDA", "short", custo_short),
        ):
            modelo_id = f"xgb_{nome_seg}_{tag_dir}"
            logger.info("Coletando 10 anos de velas fechadas + macro para %s (%s)...", modelo_id, direcao)
            X_s, y_s, r_s, ts_s, ativos_ok = coletar_dataset_segmento(
                ativos=carteira,
                direcao=direcao,
                painel_macro=painel_macro,
                horizonte_bars=12,
                mult_atr_stop=1.8,
                rr_alvo=1.5,
                custo_r=custo,
            )
            if len(y_s) < 200:
                raise RuntimeError(f"Dataset insuficiente para {modelo_id}: apenas {len(y_s)} amostras coletadas.")

            pool_geral[direcao].append((X_s, y_s, r_s, ts_s))
            meta = treinar_e_serializar_modelo_xgb(
                X=X_s,
                y=y_s,
                ret_liquido_r=r_s,
                timestamps=ts_s,
                modelo_id=modelo_id,
                direcao=direcao,
                intervalo="1d",
                horizonte_bars=12,
                rr_alvo=1.5,
                mult_atr_stop=1.8,
                custo_r=custo,
                models_dir=models_dir,
            )
            meta["ativos_treinados"] = ativos_ok
            (models_dir / f"{modelo_id}.meta.json").write_text(
                __import__("json").dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            relatorio[modelo_id] = meta
            logger.info(
                "Modelo %s salvo | Amostras OOS=%d | ROC-AUC=%.4f (Aprovado=%s) | Brier=%.4f | EV Top25%%=%+.3fR | Árvores=%d",
                modelo_id,
                meta["oos_samples"],
                meta["oos_roc_auc"],
                meta["qualidade_oos_aprovada"],
                meta["oos_brier_score"],
                meta["oos_top_quartile_ev_r"],
                meta["num_trees"],
            )

    for direcao, tag_dir in (("COMPRA", "long"), ("VENDA", "short")):
        blocos = pool_geral[direcao]
        if blocos:
            modelo_id = f"xgb_geral_{tag_dir}"
            X_g = np.vstack([b[0] for b in blocos])
            y_g = np.concatenate([b[1] for b in blocos])
            r_g = np.concatenate([b[2] for b in blocos])
            ts_g = np.concatenate([b[3] for b in blocos])
            meta_g = treinar_e_serializar_modelo_xgb(
                X=X_g,
                y=y_g,
                ret_liquido_r=r_g,
                timestamps=ts_g,
                modelo_id=modelo_id,
                direcao=direcao,
                intervalo="1d",
                horizonte_bars=12,
                rr_alvo=1.5,
                mult_atr_stop=1.8,
                custo_r=0.07,
                models_dir=models_dir,
            )
            relatorio[modelo_id] = meta_g
            logger.info(
                "Modelo Global Fallback %s salvo | Amostras OOS=%d | ROC-AUC=%.4f (Aprovado=%s) | Brier=%.4f",
                modelo_id,
                meta_g["oos_samples"],
                meta_g["oos_roc_auc"],
                meta_g["qualidade_oos_aprovada"],
                meta_g["oos_brier_score"],
            )

    return relatorio


def main() -> int:
    parser = argparse.ArgumentParser(description="Treinamento Purged Walk-Forward XGBoost v2.0 (10 Anos + Macro)")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR_DEFAULT,
        help="Diretório de saída para os arquivos .ubj e .meta.json",
    )
    args = parser.parse_args()
    executar_treinamento_completo(models_dir=args.models_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
