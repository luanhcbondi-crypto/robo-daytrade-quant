"""Script Reproduzível de Treinamento Purged Walk-Forward para os Modelos XGBoost Reais.

Coleta 10 anos de velas reais OHLCV (B3, Cripto e Global/Macro), remove qualquer candle
em formação (`separar_velas_fechadas`), gera features estacionárias causais e rótulos
Triple-Barrier líquidos de custos/gaps, valida via Purged & Embargoed Walk-Forward (5 folds
cronológicos sem shuffle), calibra probabilidades Out-of-Sample (Platt Scaling) e salva os
artefatos binários nativos `.ubj` + manifestos `.meta.json` em `models/`.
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
from quant_xgboost import (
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
logger = logging.getLogger("TreinoXGBWalkForward")


def coletar_dataset_segmento(
    ativos: Sequence[AtivoMonitorado],
    direcao: str,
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
        )
        if len(y_a) >= 40:
            xs_all.append(X_a)
            ys_all.append(y_a)
            rs_all.append(r_a)
            ts_all.append(ts_a)
            usados.append(f"{ativo.simbolo}({len(y_a)}x,{fonte})")

    if not xs_all:
        return (
            np.empty((0, 21), dtype=np.float32),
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


def executar_treinamento_completo(models_dir: Path = MODELS_DIR_DEFAULT) -> Dict[str, Dict[str, object]]:
    segmentos: Tuple[Tuple[str, Sequence[AtivoMonitorado], float, float], ...] = (
        ("b3", CARTEIRA_SWING_B3[:16], 0.06, 0.09),
        ("cripto", CARTEIRA_SWING_CRIPTO[:11], 0.07, 0.07),
        ("global", CARTEIRA_SWING_GLOBAL_MACRO[:12], 0.06, 0.06),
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
            logger.info("Coletando 10 anos de velas fechadas para %s (%s)...", modelo_id, direcao)
            X_s, y_s, r_s, ts_s, ativos_ok = coletar_dataset_segmento(
                ativos=carteira,
                direcao=direcao,
                horizonte_bars=12,
                mult_atr_stop=1.8,
                rr_alvo=1.5,
                custo_r=custo,
            )
            if len(y_s) < 200:
                raise RuntimeError(
                    f"Dataset insuficiente para {modelo_id}: apenas {len(y_s)} amostras coletadas."
                )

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
            relatorio[modelo_id] = meta
            logger.info(
                "Modelo %s salvo | Amostras OOS=%d | ROC-AUC=%.4f | Brier=%.4f | EV Top25%%=%+.3fR | Árvores=%d",
                modelo_id,
                meta["oos_samples"],
                meta["oos_roc_auc"],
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
                "Modelo Global Fallback %s salvo | Amostras OOS=%d | ROC-AUC=%.4f | Brier=%.4f",
                modelo_id,
                meta_g["oos_samples"],
                meta_g["oos_roc_auc"],
                meta_g["oos_brier_score"],
            )

    return relatorio


def main() -> int:
    parser = argparse.ArgumentParser(description="Treinamento Purged Walk-Forward XGBoost (10 Anos Reais)")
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
