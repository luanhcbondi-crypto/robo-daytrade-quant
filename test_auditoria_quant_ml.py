"""Suíte Formal de Testes Quantitativos, Geométricos, Anti-Leakage, Price Action (Candles) e XGBoost Real."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

import bot_daytrade as bot
import macro_engine as macro
import memoria_historica_10a as mem10
import quant_xgboost as qxgb


def _gerar_serie_ohlcv_deterministica(
    n: int = 340,
    ts_inicial: float = 1_650_000_000.0,
    passo_s: int = 86400,
    preco_base: float = 100.0,
    seed: int = 7,
) -> List[Tuple[float, float, float, float, float, float]]:
    rng = np.random.default_rng(seed)
    velas: List[Tuple[float, float, float, float, float, float]] = []
    preco = preco_base
    for i in range(n):
        drift = 0.0018 * math.sin(i / 18.0) + 0.0004
        ret = drift + float(rng.normal(0.0, 0.016))
        abertura = preco
        fechamento = max(0.5, abertura * (1.0 + ret))
        amp = abs(fechamento - abertura) + abertura * float(rng.uniform(0.004, 0.018))
        maxima = max(abertura, fechamento) + 0.55 * amp
        minima = max(0.2, min(abertura, fechamento) - 0.45 * amp)
        vol = float(rng.uniform(1_000_000, 5_000_000))
        velas.append((ts_inicial + i * passo_s, abertura, maxima, minima, fechamento, vol))
        preco = fechamento
    return velas


def test_reproducao_btcusdt_short_geometria_coerente() -> None:
    """Reproduz exatamente o cenário de produção BTCUSDT (1D) Short (~US$ 48.171,08) onde antes
    a Entrada em Pullback (US$ 66.256,23) saía ACIMA do Stop Loss (US$ 57.841,37).
    """
    velas = _gerar_serie_ohlcv_deterministica(n=270, ts_inicial=1_770_000_000.0, preco_base=52000.0)
    snap = bot.SnapshotIndicadores(
        simbolo="BTCUSDT",
        exchange="BINANCE",
        screener="crypto",
        intervalo="1d",
        moeda="US$",
        casas_decimais=2,
        preco_atual=48171.08,
        abertura=50435.00,
        maxima=50600.00,
        minima=47950.00,
        ema_9=50800.00,
        ema_21=53400.00,
        sma_200=61200.00,
        rsi=36.5,
        macd_line=-1450.0,
        macd_signal=-1120.0,
        macd_hist=-330.0,
        volume=35000.0,
        atr=2850.0,
        adx=29.4,
        recomendacao_tv="STRONG_SELL",
        direcao_preliminar="VENDA",
        suporte_consolidado_1=40832.87,
        suporte_consolidado_2=37200.00,
        resistencia_consolidada_1=56843.87,
        resistencia_consolidada_2=62100.00,
        fib_382=58585.00,
        fib_500=62420.00,
        fib_618=66256.23,
        fib_topo=78670.00,
        fib_fundo=46170.00,
        perna_fib_direcao="BAIXA",
        velas_reais=velas,
    )

    plano_mercado = bot.calcular_gestao_risco(
        preco_entrada=snap.preco_atual,
        atr=snap.atr,
        direcao="VENDA",
        multiplicador_atr=bot.ATR_MULTIPLIER_SWING,
        casas_decimais=2,
        modalidade="SWING TRADE",
        moeda="US$",
        suporte_ref=snap.suporte_consolidado_1,
        resistencia_ref=snap.resistencia_consolidada_1,
    )
    estrategia_pb = "🟡 ORDEM NO PULLBACK (Defesa Anti-Violinada)"
    plano_pb = bot.resolver_plano_operacional_coerente(
        snap=snap,
        plano_base=plano_mercado,
        estrategia_gt=estrategia_pb,
        multiplicador_atr=bot.ATR_MULTIPLIER_SWING,
        modalidade="SWING TRADE",
    )

    assert plano_pb.direcao == "VENDA"
    assert plano_pb.entrada >= snap.preco_atual
    assert plano_pb.stop_loss > plano_pb.entrada > plano_pb.alvo_1 > plano_pb.alvo_2 > plano_pb.alvo_3 > 0
    ok_san, motivo = bot.validar_sanidade_sinal(snap, plano_pb, verificar_frescor=False)
    assert ok_san, motivo

    snap.quant_10a = bot.ResultadoQuant10Anos(
        nome_padrao="Tendência de Baixa Confirmada",
        anos_analisados=10.0,
        ocorrencias_similares=48,
        win_rate_pct=54.2,
        esperanca_matematica_r=0.22,
        payoff_risco_retorno=plano_pb.rr_alvo_1,
        estrategia_teoria_jogos=estrategia_pb,
        vantagem_estatistica=True,
    )
    aud = bot.AuditoriaIA(True, 82, "TENDENCIA", "Fluxo vendedor.", "Stop rígido.")
    html_out = bot.formatar_resposta_analise_chat_html(snap, plano_pb, aud, "AGUARDAR REPIQUE")
    assert "Pullback Vendedor" in html_out
    assert "ou Suporte" not in html_out
    assert "Candle (1D):" in html_out


def test_vale3_ev_negativo_bloqueado_pela_trava_e_formatacao() -> None:
    snap = bot.SnapshotIndicadores(
        simbolo="VALE3",
        exchange="BMFBOVESPA",
        screener="brazil",
        intervalo="1d",
        moeda="R$",
        casas_decimais=2,
        preco_atual=58.23,
        abertura=58.60,
        maxima=58.90,
        minima=58.05,
        ema_9=59.10,
        ema_21=60.40,
        sma_200=62.00,
        rsi=41.0,
        macd_line=-0.45,
        macd_signal=-0.30,
        macd_hist=-0.15,
        volume=18_000_000.0,
        atr=1.15,
        adx=22.0,
        recomendacao_tv="SELL",
        direcao_preliminar="VENDA",
        suporte_consolidado_1=56.81,
        resistencia_consolidada_1=59.72,
        fib_618=66.76,
    )
    plano = bot.calcular_gestao_risco(
        preco_entrada=58.23,
        atr=1.15,
        direcao="VENDA",
        multiplicador_atr=1.8,
        casas_decimais=2,
        modalidade="SWING TRADE",
        moeda="R$",
        suporte_ref=56.81,
        resistencia_ref=59.72,
    )
    q_neg = bot.ResultadoQuant10Anos(
        nome_padrao="Tendência de Baixa Confirmada",
        anos_analisados=9.9,
        ocorrencias_similares=42,
        win_rate_pct=37.9,
        esperanca_matematica_r=-0.06,
        estrategia_teoria_jogos="⚪ FICAR DE FORA (EV ≤ 0 · Proteger Banca)",
        vantagem_estatistica=False,
    )
    snap.quant_10a = q_neg

    ok_op, _ = bot.validar_sanidade_sinal(
        snap, plano, q10=q_neg, exigir_vantagem_operacional=True, verificar_frescor=False
    )
    assert not ok_op

    aud = bot.AuditoriaIA(False, 55, "AGUARDANDO", "Sem vantagem.", "Proteger banca.")
    txt = bot.formatar_resposta_analise_chat_html(snap, plano, aud, "AGUARDAR")
    assert "Sem entrada operacional agora" in txt
    assert "Alvo 1:" not in txt


def test_sinal_short_alvos_corretos_e_microcap_abaixo_de_um_centavo() -> None:
    plano_micro = bot.calcular_gestao_risco(
        preco_entrada=0.000015,
        atr=0.0000012,
        direcao="VENDA",
        multiplicador_atr=1.8,
        casas_decimais=2,
        modalidade="SWING TRADE",
        moeda="US$",
    )
    assert plano_micro.stop_loss > plano_micro.entrada > plano_micro.alvo_1 > plano_micro.alvo_2 > plano_micro.alvo_3 > 0

    snap_short = bot.SnapshotIndicadores(
        simbolo="PETR4",
        exchange="BMFBOVESPA",
        screener="brazil",
        intervalo="1d",
        moeda="R$",
        casas_decimais=2,
        preco_atual=36.00,
        abertura=36.50,
        maxima=36.60,
        minima=35.80,
        ema_9=36.40,
        ema_21=37.10,
        sma_200=38.00,
        rsi=39.0,
        macd_line=-0.3,
        macd_signal=-0.1,
        macd_hist=-0.2,
        volume=20_000_000.0,
        atr=0.80,
        adx=26.0,
        recomendacao_tv="SELL",
        direcao_preliminar="VENDA",
        suporte_consolidado_1=33.50,
        resistencia_consolidada_1=37.40,
        resistencia_consolidada_2=38.90,
        fib_618=37.20,
    )
    plano_short = bot.calcular_gestao_risco(
        preco_entrada=36.00,
        atr=0.80,
        direcao="VENDA",
        multiplicador_atr=1.8,
        casas_decimais=2,
        modalidade="SWING TRADE",
        moeda="R$",
        suporte_ref=33.50,
        resistencia_ref=37.40,
    )
    aud = bot.AuditoriaIA(True, 86, "TENDENCIA_FORTE", "Venda confirmada.", "Parcial no alvo 1.")
    msg = bot.formatar_mensagem_sinal_html(snap_short, plano_short, aud)
    assert "38,90" not in msg
    assert bot._fmt_preco(plano_short.alvo_1, "R$", 2) in msg


def test_anti_leakage_mutacao_futura_e_paridade_treino_inferencia() -> None:
    velas = _gerar_serie_ohlcv_deterministica(n=310)
    idx_t = 245

    mat_treino = qxgb.extrair_matriz_features_causais(velas)
    vet_inferencia = qxgb.extrair_vetor_features_fechadas(velas, idx_t=idx_t)
    np.testing.assert_allclose(vet_inferencia[0], mat_treino[idx_t], rtol=0.0, atol=0.0, equal_nan=True)

    velas_mutadas = list(velas)
    for k in range(idx_t + 1, len(velas_mutadas)):
        ts_k, o_k, h_k, l_k, c_k, v_k = velas_mutadas[k]
        velas_mutadas[k] = (ts_k, o_k * 8.0, h_k * 12.0, l_k * 0.1, c_k * 9.5, v_k * 50.0)

    mat_mutada = qxgb.extrair_matriz_features_causais(velas_mutadas)
    vet_mutado = qxgb.extrair_vetor_features_fechadas(velas_mutadas, idx_t=idx_t)

    np.testing.assert_allclose(mat_mutada[idx_t], mat_treino[idx_t], rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(vet_mutado[0], vet_inferencia[0], rtol=0.0, atol=0.0, equal_nan=True)


def test_separar_velas_fechadas_isola_candle_aberto() -> None:
    velas = _gerar_serie_ohlcv_deterministica(n=60, ts_inicial=1_700_000_000.0, passo_s=86400)
    ts_abertura_ultima = velas[-1][0]
    fechadas, aberta = qxgb.separar_velas_fechadas(velas, intervalo="1d", agora_utc_ts=ts_abertura_ultima + 43200.0)
    assert len(fechadas) == 59
    assert aberta == velas[-1]

    fechadas_pos, aberta_pos = qxgb.separar_velas_fechadas(velas, intervalo="1d", agora_utc_ts=ts_abertura_ultima + 86405.0)
    assert len(fechadas_pos) == 60
    assert aberta_pos is None


def test_purged_walk_forward_estritamente_cronologico_sem_overlap() -> None:
    ts = np.repeat(np.arange(1_600_000_000.0, 1_600_000_000.0 + 900 * 86400.0, 86400.0), 3)
    purge_s = 13 * 86400.0
    embargo_s = 5 * 86400.0
    splits = qxgb.gerar_splits_purged_walk_forward(ts, n_splits=5, purge_seconds=purge_s, embargo_seconds=embargo_s)
    assert len(splits) == 5
    for idx_tr, idx_va in splits:
        max_tr = float(np.max(ts[idx_tr]))
        min_va = float(np.min(ts[idx_va]))
        assert (min_va - max_tr) >= (purge_s + embargo_s - 1e-6)


def test_triple_barrier_perda_real_de_gap_e_desempate_pessimista() -> None:
    opens = [100.0, 100.0, 88.0, 88.0]
    highs = [101.0, 101.0, 90.0, 90.0]
    lows = [99.0, 99.5, 87.0, 87.0]
    closes = [100.0, 100.2, 89.0, 89.0]
    atrs = [2.0, 2.0, 2.0, 2.0]

    res_gap = qxgb.simular_trade_triple_barrier(
        opens, highs, lows, closes, atrs, idx_sinal=0, direcao="COMPRA", horizonte_bars=3, mult_atr_stop=2.0, rr_alvo=1.5, custo_r=0.06
    )
    assert res_gap is not None
    assert res_gap[0] == pytest.approx(-3.06, abs=1e-4)

    opens2 = [100.0, 100.0]
    highs2 = [101.0, 108.0]
    lows2 = [99.0, 95.0]
    closes2 = [100.0, 105.0]
    res_amb = qxgb.simular_trade_triple_barrier(
        opens2, highs2, lows2, closes2, [2.0, 2.0], idx_sinal=0, direcao="COMPRA", horizonte_bars=2, mult_atr_stop=2.0, rr_alvo=1.5, custo_r=0.06
    )
    assert res_amb is not None
    assert res_amb[0] == pytest.approx(-1.06, abs=1e-4)


def test_treino_serializacao_e_inferencia_real_xgboost(tmp_path: Path) -> None:
    velas_1 = _gerar_serie_ohlcv_deterministica(n=620, seed=11)
    velas_2 = _gerar_serie_ohlcv_deterministica(n=620, seed=29, preco_base=45.0)
    X1, y1, r1, t1 = qxgb.rotular_triple_barrier_causal(velas_1, direcao="COMPRA")
    X2, y2, r2, t2 = qxgb.rotular_triple_barrier_causal(velas_2, direcao="COMPRA")

    X = np.vstack([X1, X2])
    y = np.concatenate([y1, y2])
    r = np.concatenate([r1, r2])
    ts = np.concatenate([t1, t2])

    meta = qxgb.treinar_e_serializar_modelo_xgb(
        X=X,
        y=y,
        ret_liquido_r=r,
        timestamps=ts,
        modelo_id="xgb_b3_long",
        direcao="COMPRA",
        models_dir=tmp_path,
    )
    assert (tmp_path / "xgb_b3_long.ubj").exists()
    assert (tmp_path / "xgb_b3_long.meta.json").exists()
    assert meta["oos_samples"] > 100

    ts_pos_fechamento = velas_1[-1][0] + 90_000.0
    pred = qxgb.prever_probabilidade_xgboost(
        velas=velas_1,
        intervalo="1d",
        screener="brazil",
        simbolo="PETR4",
        direcao="COMPRA",
        agora_utc_ts=ts_pos_fechamento,
        models_dir=tmp_path,
    )
    assert pred.disponivel is True
    assert 0.05 <= pred.prob_vitoria_calibrada <= 0.92
    assert pred.fator_chave_shap != ""


def test_agregacao_4h_sem_repainting_historico() -> None:
    ts0 = 1_700_006_400.0
    velas_1h = _gerar_serie_ohlcv_deterministica(n=40, ts_inicial=ts0, passo_s=3600)
    agg_40 = bot._agregar_velas_bloco(velas_1h, fator=4, screener="crypto")
    velas_41 = velas_1h + [(ts0 + 40 * 3600, 105.0, 106.0, 104.0, 105.5, 900_000.0)]
    agg_41 = bot._agregar_velas_bloco(velas_41, fator=4, screener="crypto")
    assert agg_40 == agg_41[: len(agg_40)]


def test_chat_roteamento_lotes_minicontratos_e_mascaramento_token() -> None:
    assert bot.identificar_ativo_na_pergunta("@OsMagnatasdaB3bot qual melhor ativo hoje?", bot_username="OsMagnatasdaB3bot") is None
    assert bot.identificar_ativo_na_pergunta("tenho 3000 reais", eh_resposta_ao_bot=True) is None
    assert bot.extrair_valor_banca_da_mensagem("15") is None
    assert bot.extrair_valor_banca_da_mensagem("tenho 3000 reais") == 3000.0
    assert bot.detectar_modalidade_na_mensagem("/analise WIN 1d") == "SWING TRADE"
    assert bot.detectar_modalidade_na_mensagem("/analise WIN 5m") == "DAY TRADE"

    snap_win = bot.SnapshotIndicadores(
        simbolo="IBOV",
        exchange="BMFBOVESPA",
        screener="brazil",
        intervalo="15m",
        moeda="pts",
        casas_decimais=0,
        preco_atual=128000.0,
        abertura=127900.0,
        maxima=128100.0,
        minima=127800.0,
        ema_9=127950.0,
        ema_21=127850.0,
        sma_200=127000.0,
        rsi=55.0,
        macd_line=50.0,
        macd_signal=30.0,
        macd_hist=20.0,
        volume=1_000_000.0,
        atr=250.0,
        adx=24.0,
        recomendacao_tv="BUY",
        direcao_preliminar="COMPRA",
    )
    plano_win = bot.calcular_gestao_risco(128000.0, 250.0, "COMPRA", 1.5, 0, "DAY TRADE", "pts")
    sim_win = bot._calcular_simulacao_banca_usuario(snap_win, plano_win, 5000.0)
    assert "minicontrato(s)" in sim_win
    assert "R$ 0,20/pt" in sim_win

    vazamento_bruto = "HTTPSConnectionPool(host='api.telegram.org'): Max retries exceeded with url: /bot9165595548:AAF9xSecretToken1234567890_AbCdEf/sendMessage"
    limpo = bot._mascarar_segredos(vazamento_bruto)
    assert "AAF9xSecretToken" not in limpo
    assert "bot***REDACTED***" in limpo


def test_modelos_producao_serializados_em_models_dir() -> None:
    esperados = (
        "xgb_b3_long",
        "xgb_b3_short",
        "xgb_cripto_long",
        "xgb_cripto_short",
        "xgb_bdrs_long",
        "xgb_bdrs_short",
        "xgb_fx_metais_long",
        "xgb_fx_metais_short",
        "xgb_geral_long",
        "xgb_geral_short",
    )
    assert len(qxgb.FEATURE_NAMES) == 29
    velas = _gerar_serie_ohlcv_deterministica(n=275, ts_inicial=1_700_000_000.0)
    ts_pos = velas[-1][0] + 90_000.0

    for mid in esperados:
        carregado = qxgb.carregar_modelo_serializado(mid)
        assert carregado is not None, f"Artefato {mid} ausente ou inválido em {qxgb.MODELS_DIR_DEFAULT}"
        bst, meta = carregado
        assert meta["feature_schema_version"] == "xgb-quant-v2.0"
        assert meta["feature_names"] == list(qxgb.FEATURE_NAMES)
        assert meta["num_trees"] >= 12
        assert bst.num_boosted_rounds() >= 12

    for scr, simb, dir_op in (
        ("brazil", "PETR4", "COMPRA"),
        ("brazil", "VALE3", "VENDA"),
        ("crypto", "BTCUSDT", "COMPRA"),
        ("crypto", "BTCUSDT", "VENDA"),
        ("brazil", "NVDC34", "COMPRA"),
        ("brazil", "NVDC34", "VENDA"),
        ("cfd", "XAUUSD", "VENDA"),
    ):
        pred = qxgb.prever_probabilidade_xgboost(
            velas=velas,
            intervalo="1d",
            screener=scr,
            simbolo=simb,
            direcao=dir_op,
            agora_utc_ts=ts_pos,
        )
        assert pred.disponivel is True, f"Falha inesperada em {simb} {dir_op}: {pred.sinal_label}"
        assert 0.05 <= pred.prob_vitoria_calibrada <= 0.92
        assert pred.fator_chave_shap != ""

    pred_quarentena = qxgb.prever_probabilidade_xgboost(
        velas=velas,
        intervalo="1d",
        screener="cfd",
        simbolo="XAUUSD",
        direcao="COMPRA",
        agora_utc_ts=ts_pos,
    )
    assert pred_quarentena.disponivel is False
    assert "QUARENTENA OOS" in pred_quarentena.sinal_label


def test_macro_release_lag_ipca_e_paridade_causal_29_features() -> None:
    meses_ipca = [(dt.date(2021, m, 1), 0.50) for m in range(1, 13)] + [
        (dt.date(2022, 1, 1), 0.50),
        (dt.date(2022, 2, 1), 0.50),
        (dt.date(2022, 3, 1), 2.50),
    ]
    pares_ipca12 = macro._construir_ipca_12m_com_lag_divulgacao(meses_ipca, release_lag_dias=15)
    serie_ipca = macro.SerieTemporalAsOf(pares_ipca12)

    ts_31_mar = dt.datetime(2022, 3, 31, 22, 0, tzinfo=dt.timezone.utc).timestamp()
    ts_10_abr = dt.datetime(2022, 4, 10, 18, 0, tzinfo=dt.timezone.utc).timestamp()
    ts_16_abr = dt.datetime(2022, 4, 16, 12, 0, tzinfo=dt.timezone.utc).timestamp()

    val_31_mar = serie_ipca.valor_asof(ts_31_mar)
    val_10_abr = serie_ipca.valor_asof(ts_10_abr)
    val_16_abr = serie_ipca.valor_asof(ts_16_abr)
    assert val_31_mar == pytest.approx(val_10_abr, abs=1e-4)
    assert val_16_abr > (val_10_abr + 1.8)

    velas = _gerar_serie_ohlcv_deterministica(n=260, ts_inicial=1_640_000_000.0)
    idx_t = 220
    ts_corte = velas[idx_t][0] + 86400.0

    base_pares = [(1_630_000_000.0 + k * 86400.0, 10.0 + 0.02 * (k % 15)) for k in range(450)]
    painel_limpo = macro.PainelMacro10Anos(
        selic_diaria=macro.SerieTemporalAsOf(base_pares),
        ipca_12m_divulgado=macro.SerieTemporalAsOf(base_pares),
        fed_funds=macro.SerieTemporalAsOf(base_pares),
        us10y=macro.SerieTemporalAsOf(base_pares),
        us2y=macro.SerieTemporalAsOf(base_pares),
        us_real_10y=macro.SerieTemporalAsOf(base_pares),
        us_cpi_12m_divulgado=macro.SerieTemporalAsOf(base_pares),
        vix=macro.SerieTemporalAsOf(base_pares),
        dxy=macro.SerieTemporalAsOf(base_pares),
        bench_ibov=macro.SerieTemporalAsOf(base_pares),
        bench_btc=macro.SerieTemporalAsOf(base_pares),
        bench_sp500=macro.SerieTemporalAsOf(base_pares),
    )
    mat_1 = qxgb.extrair_matriz_features_causais(velas, painel_macro=painel_limpo, screener="brazil", simbolo="PETR4")
    vet_1 = qxgb.extrair_vetor_features_fechadas(
        velas, idx_t=idx_t, painel_macro=painel_limpo, screener="brazil", simbolo="PETR4"
    )
    np.testing.assert_allclose(vet_1[0], mat_1[idx_t], rtol=0.0, atol=0.0, equal_nan=True)

    pares_mutados = [(ts, (val * 50.0 if ts > ts_corte else val)) for ts, val in base_pares]
    painel_mutado = macro.PainelMacro10Anos(
        selic_diaria=macro.SerieTemporalAsOf(pares_mutados),
        ipca_12m_divulgado=macro.SerieTemporalAsOf(pares_mutados),
        fed_funds=macro.SerieTemporalAsOf(pares_mutados),
        us10y=macro.SerieTemporalAsOf(pares_mutados),
        us2y=macro.SerieTemporalAsOf(pares_mutados),
        us_real_10y=macro.SerieTemporalAsOf(pares_mutados),
        us_cpi_12m_divulgado=macro.SerieTemporalAsOf(pares_mutados),
        vix=macro.SerieTemporalAsOf(pares_mutados),
        dxy=macro.SerieTemporalAsOf(pares_mutados),
        bench_ibov=macro.SerieTemporalAsOf(pares_mutados),
        bench_btc=macro.SerieTemporalAsOf(pares_mutados),
        bench_sp500=macro.SerieTemporalAsOf(pares_mutados),
    )
    mat_2 = qxgb.extrair_matriz_features_causais(velas, painel_macro=painel_mutado, screener="brazil", simbolo="PETR4")
    np.testing.assert_allclose(mat_2[idx_t], mat_1[idx_t], rtol=0.0, atol=0.0, equal_nan=True)


def test_calendario_monetario_pre_copom_fomc() -> None:
    ts_pre_fomc = dt.datetime.fromisoformat("2026-12-09T08:00:00+00:00").timestamp()
    nome_ev, horas_ev, alerta = macro.avaliar_risco_calendario_monetario(ts_pre_fomc)
    assert alerta is True
    assert 0.0 < horas_ev <= 24.0
    assert "FOMC" in nome_ev or "COPOM" in nome_ev

    ts_longe = dt.datetime.fromisoformat("2026-12-01T12:00:00+00:00").timestamp()
    _, _, alerta_longe = macro.avaliar_risco_calendario_monetario(ts_longe)
    assert alerta_longe is False


def test_memoria_historica_10a_atribuicao_causal_e_bloqueio_futuro() -> None:
    ts_covid_ini = dt.datetime(2020, 3, 5, tzinfo=dt.timezone.utc).timestamp()
    ts_covid_fim = dt.datetime(2020, 3, 19, tzinfo=dt.timezone.utc).timestamp()
    ep_petr = mem10.atribuir_causa_economica_episodio(
        ts_ini=ts_covid_ini,
        ts_fim=ts_covid_fim,
        variacao_pct=-46.5,
        z_score_sigma=4.8,
        simbolo="PETR4",
        screener="brazil",
        painel_macro=None,
    )
    assert ep_petr.evento_id == "GLOBAL_COVID19_CRASH_PETROLEO_2020"

    ts_ftx_ini = dt.datetime(2022, 11, 6, tzinfo=dt.timezone.utc).timestamp()
    ts_ftx_fim = dt.datetime(2022, 11, 15, tzinfo=dt.timezone.utc).timestamp()
    ep_btc = mem10.atribuir_causa_economica_episodio(
        ts_ini=ts_ftx_ini,
        ts_fim=ts_ftx_fim,
        variacao_pct=-24.8,
        z_score_sigma=3.1,
        simbolo="BTCUSDT",
        screener="crypto",
        painel_macro=None,
    )
    assert ep_btc.evento_id == "CRIPTO_QUEBRA_FTX_2022"

    ts_limite_2019 = dt.datetime(2019, 12, 31, tzinfo=dt.timezone.utc).timestamp()
    ep_bloqueado = mem10.atribuir_causa_economica_episodio(
        ts_ini=ts_covid_ini,
        ts_fim=ts_covid_fim,
        variacao_pct=-46.5,
        z_score_sigma=4.8,
        simbolo="PETR4",
        screener="brazil",
        painel_macro=None,
        ts_limite_max=ts_limite_2019,
    )
    assert ep_bloqueado.evento_id == "OSCILACAO_ENDOGENA_SETORIAL"


def test_bloqueio_xgb_diario_em_timeframe_curto_15m() -> None:
    velas = _gerar_serie_ohlcv_deterministica(n=270, ts_inicial=1_700_000_000.0, passo_s=900)
    pred_15m = qxgb.prever_probabilidade_xgboost(
        velas=velas,
        intervalo="15m",
        screener="brazil",
        simbolo="PETR4",
        direcao="COMPRA",
        agora_utc_ts=velas[-1][0] + 1000.0,
    )
    assert pred_15m.disponivel is False
    assert pred_15m.modelo_id == "bloqueado_tf_curto"


def test_resumo_conversa_short_sem_alvo_invertido_e_validador_pos_llm() -> None:
    snap_s = bot.SnapshotIndicadores(
        simbolo="PETR4",
        exchange="BMFBOVESPA",
        screener="brazil",
        intervalo="1d",
        moeda="R$",
        casas_decimais=2,
        preco_atual=36.00,
        abertura=36.40,
        maxima=36.50,
        minima=35.80,
        ema_9=36.30,
        ema_21=36.90,
        sma_200=38.00,
        rsi=38.0,
        macd_line=-0.3,
        macd_signal=-0.1,
        macd_hist=-0.2,
        volume=15_000_000.0,
        atr=0.80,
        adx=27.0,
        recomendacao_tv="SELL",
        direcao_preliminar="VENDA",
        suporte_consolidado_1=33.50,
        suporte_consolidado_2=32.10,
        resistencia_consolidada_1=37.40,
        resistencia_consolidada_2=38.90,
        fib_618=37.20,
    )
    plano_s = bot.calcular_gestao_risco(
        preco_entrada=36.00,
        atr=0.80,
        direcao="VENDA",
        multiplicador_atr=1.8,
        casas_decimais=2,
        modalidade="SWING TRADE",
        moeda="R$",
        suporte_ref=33.50,
        resistencia_ref=37.40,
    )
    q_fora = bot.ResultadoQuant10Anos(
        nome_padrao="Tendência de Baixa Confirmada",
        estrategia_teoria_jogos="⚪ FICAR DE FORA (EV ≤ 0 · Proteger Banca)",
        esperanca_matematica_r=-0.04,
        linha_macro_atual="Selic 14,25% (IPCA 4,8% · Real +9,4%) · Fed 4,25% · VIX 17,2",
    )
    snap_s.quant_10a = q_fora

    resumo = bot._resumir_ativo_para_conversa(snap_s, plano_s, False, "AGUARDAR REPIQUE")
    assert "Resistência 1 (Alvo 1)" not in resumo
    assert f"Alvo 1 Oficial = {bot._fmt_preco(plano_s.alvo_1, 'R$', 2)}" in resumo
    assert "Cenário Macro Atual:" in resumo
    assert "Candle Fechado (1D):" in resumo

    ok1, _ = bot._validar_fidelidade_resposta_llm(
        "O papel caiu bem, <b>venda agora</b> a mercado buscando queda forte nos próximos dias.",
        snap_s,
        plano_s,
        q10=q_fora,
    )
    assert ok1 is False

    q_ativo = bot.ResultadoQuant10Anos(estrategia_teoria_jogos="🔴 VENDA AGORA (Estratégia Dominante)")
    ok2, _ = bot._validar_fidelidade_resposta_llm(
        "Operação de venda confirmada em PETR4, posicionando <b>alvo 1 na resistência</b> de R$ 37,40 com disciplina.",
        snap_s,
        plano_s,
        q10=q_ativo,
    )
    assert ok2 is False

    ok3, _ = bot._validar_fidelidade_resposta_llm(
        "Operação vendedora alinhada na PETR4 com <b>stop técnico em R$ 41,90</b> e parcial no suporte.",
        snap_s,
        plano_s,
        q10=q_ativo,
    )
    assert ok3 is False

    stop_fmt = bot._fmt_preco(plano_s.stop_loss, "R$", 2)
    alvo1_fmt = bot._fmt_preco(plano_s.alvo_1, "R$", 2)
    ok4, motivo4 = bot._validar_fidelidade_resposta_llm(
        f"Fluxo vendedor dominante em <b>PETR4</b> sob juros reais restritivos, mantendo <b>stop técnico em {stop_fmt}</b> e parcial em <b>{alvo1_fmt}</b>. Qual tamanho de lote você pretende operar?",
        snap_s,
        plano_s,
        q10=q_ativo,
    )
    assert ok4 is True, motivo4


def test_fisher_juro_real_exato_e_macro_intradiario_vs_diario() -> None:
    assert macro.calcular_juro_real_fisher_aa(13.75, 4.60) == pytest.approx(8.75, abs=0.01)

    est = macro.EstadoMacroPointInTime(
        ts_consulta=1_760_000_000.0,
        selic_meta_aa=13.75,
        ipca_12m_aa=4.60,
        juro_real_br_aa=macro.calcular_juro_real_fisher_aa(13.75, 4.60),
        variacao_selic_63d=0.0,
        ciclo_monetario_br="JURO REAL CONTRACIONISTA",
        fed_funds_aa=4.24,
        us10y_aa=4.50,
        us2y_aa=4.30,
        curva_us_10y2y=0.20,
        us_real_yield_10y=1.70,
        cpi_us_12m_aa=2.70,
        diff_juros_br_us=9.51,
        vix_nivel=25.3,
        vix_zscore_60d=1.2,
        dxy_ret_20d_z=0.5,
        regime_liquidez_global="SELETIVO / LIQUIDEZ MODERADA",
    )
    linha_1d = macro.formatar_linha_macro_curta(est, "brazil", intervalo="1d", simbolo="PETR4", permitir_rede_intraday=False)
    assert "Real Fisher +8,75%" in linha_1d
    assert "Selic 13,75%" in linha_1d

    linha_15m = macro.formatar_linha_macro_curta(est, "brazil", intervalo="15m", simbolo="PETR4", permitir_rede_intraday=False)
    assert "Selic" not in linha_15m
    assert "IPCA" not in linha_15m
    assert "VIX 25,3" in linha_15m


def test_anti_dupla_contagem_regime_quando_amostra_inteira_mesmo_ciclo() -> None:
    ts_base = 1_760_000_000.0
    velas_15m = _gerar_serie_ohlcv_deterministica(n=160, ts_inicial=ts_base - 60 * 86400.0, passo_s=900)
    pares_selic_alta = [(ts_base - 300 * 86400.0 + k * 86400.0, 13.75) for k in range(320)]
    pares_ipca = [(ts_base - 300 * 86400.0 + k * 86400.0, 4.50) for k in range(320)]
    vazio = macro.SerieTemporalAsOf([])
    painel = macro.PainelMacro10Anos(
        selic_diaria=macro.SerieTemporalAsOf(pares_selic_alta),
        ipca_12m_divulgado=macro.SerieTemporalAsOf(pares_ipca),
        fed_funds=vazio,
        us10y=vazio,
        us2y=vazio,
        us_real_10y=vazio,
        us_cpi_12m_divulgado=vazio,
        vix=vazio,
        dxy=vazio,
        bench_ibov=vazio,
        bench_btc=vazio,
        bench_sp500=vazio,
    )
    ts_analogos = [ts_base - (50 - k) * 86400.0 for k in range(41)]
    rs_analogos = [1.2 if (k % 2 == 0) else -1.0 for k in range(41)]

    mem_unico_regime = mem10.construir_memoria_causal_10a(
        velas_fechadas=velas_15m,
        simbolo="PETR4",
        screener="brazil",
        intervalo="15m",
        painel_macro=painel,
        ts_analogos=ts_analogos,
        resultados_r_analogos=rs_analogos,
        ts_limite_max=ts_base,
    )
    assert mem_unico_regime.ocorrencias_mesmo_regime == 41
    assert "41x" not in mem_unico_regime.linha_resumo_curta


def test_ajuste_proventos_e_splits_velas_intradiarias_15m_b3() -> None:
    ts_ex = 1_760_000_000.0
    velas_raw = [
        (ts_ex - 1800.0, 40.00, 40.40, 39.80, 40.00, 100_000.0),
        (ts_ex + 900.0, 38.00, 38.30, 37.90, 38.10, 120_000.0),
    ]
    res0_fake = {"events": {"dividends": {"1": {"amount": 2.00, "date": ts_ex}}}}
    ajustadas = bot._ajustar_velas_intradiarias_proventos_yahoo(velas_raw, res0_fake, screener="brazil")

    assert ajustadas[0][4] == pytest.approx(38.00, abs=1e-4)
    assert ajustadas[1][4] == pytest.approx(38.10, abs=1e-4)


def test_canal_estreito_petr4_15m_decisao_quant_e_ic95() -> None:
    snap_15m = bot.SnapshotIndicadores(
        simbolo="PETR4",
        exchange="BMFBOVESPA",
        screener="brazil",
        intervalo="15m",
        moeda="R$",
        casas_decimais=2,
        preco_atual=41.66,
        abertura=41.55,
        maxima=41.72,
        minima=41.50,
        ema_9=41.63,
        ema_21=41.61,
        sma_200=41.40,
        rsi=51.0,
        macd_line=0.01,
        macd_signal=0.01,
        macd_hist=0.0,
        volume=800_000.0,
        atr=0.22,
        adx=15.0,
        recomendacao_tv="NEUTRAL",
        direcao_preliminar="COMPRA",
        suporte_consolidado_1=41.49,
        resistencia_consolidada_1=41.74,
        fib_618=41.49,
    )
    plano_15m = bot.calcular_gestao_risco(
        preco_entrada=41.66,
        atr=0.22,
        direcao="COMPRA",
        multiplicador_atr=1.5,
        casas_decimais=2,
        modalidade="DAY TRADE",
        moeda="R$",
        suporte_ref=41.49,
        resistencia_ref=41.74,
    )
    snap_15m.quant_10a = bot.ResultadoQuant10Anos(
        nome_padrao="Consolidação Lateral (Sem Tendência)",
        anos_analisados=86.0,
        ocorrencias_similares=41,
        win_rate_pct=43.9,
        margem_erro_wr_95_pct=15.2,
        esperanca_matematica_r=-0.10,
        estrategia_teoria_jogos="⚪ FICAR DE FORA (Canal Estreito · Sem Amplitude)",
        unidade_tempo_backtest="dias",
        linha_macro_atual="Brent US$ 73,40 (-0,8%) · Dólar R$ 5,98 (+0,4%) · ADR PBR -0,6% · VIX 25,3 (SELETIVO)",
        linha_memoria_10a="",
    )
    aud = bot.AuditoriaIA(False, 50, "CONSOLIDACAO", "Lateral.", "Proteger capital.")
    html_card = bot.formatar_resposta_analise_chat_html(snap_15m, plano_15m, aud, "LATERAL")

    assert "Teoria dos Jogos" not in html_card
    assert "Decisão Quant:" in html_card
    assert "Fluxo Intraday:" in html_card
    assert "(±15%)" in html_card
    assert "canal estreito" in html_card
    assert "rompimento fora da congestão" in html_card


def test_extrator_periodo_historico_datas_meses_anos_e_crises() -> None:
    agora_ref = dt.datetime(2026, 12, 11, 14, 0, tzinfo=dt.timezone.utc)

    p_dia = mem10.extrair_periodo_historico_da_pergunta("Quanto estava o dólar em 18/03/2020?", agora_utc=agora_ref)
    assert p_dia is not None and p_dia.eh_data_pontual is True and p_dia.rotulo_periodo == "18/03/2020"

    p_mes = mem10.extrair_periodo_historico_da_pergunta("@bot quanto caiu a PETR4 em março de 2020?", agora_utc=agora_ref)
    assert p_mes is not None and p_mes.rotulo_periodo == "03/2020"

    p_ano = mem10.extrair_periodo_historico_da_pergunta("Quanto estava a Selic em 2021?", agora_utc=agora_ref)
    assert p_ano is not None and p_ano.rotulo_periodo == "Ano de 2021"

    p_crise = mem10.extrair_periodo_historico_da_pergunta("O que aconteceu com o BTC na quebra da FTX?", agora_utc=agora_ref)
    assert p_crise is not None and "FTX" in p_crise.rotulo_periodo

    p_rec = mem10.extrair_periodo_historico_da_pergunta("Qual foi a máxima histórica e maiores quedas da VALE3?", agora_utc=agora_ref)
    assert p_rec is not None and p_rec.eh_panorama_10a is True

    p_hoje = mem10.extrair_periodo_historico_da_pergunta("@bot por que o dólar está caindo hoje?", agora_utc=agora_ref)
    assert p_hoje is None


def test_consulta_historica_10a_preco_tela_vs_dividendos_e_macro() -> None:
    ts_mar_ini = dt.datetime(2020, 3, 2, 18, 0, tzinfo=dt.timezone.utc).timestamp()
    ts_mar_meio = dt.datetime(2020, 3, 18, 18, 0, tzinfo=dt.timezone.utc).timestamp()
    ts_mar_fim = dt.datetime(2020, 3, 30, 18, 0, tzinfo=dt.timezone.utc).timestamp()
    ts_hoje = dt.datetime(2026, 12, 10, 18, 0, tzinfo=dt.timezone.utc).timestamp()

    velas_nom = [
        (ts_mar_ini, 25.00, 25.50, 24.20, 25.00, 50_000_000.0),
        (ts_mar_meio, 12.50, 13.00, 11.30, 11.50, 95_000_000.0),
        (ts_mar_fim, 13.50, 14.30, 13.10, 14.00, 60_000_000.0),
        (ts_hoje, 41.10, 41.70, 40.90, 41.40, 35_000_000.0),
    ]
    velas_adj = [
        (ts_mar_ini, 8.75, 8.925, 8.47, 8.75, 50_000_000.0),
        (ts_mar_meio, 4.375, 4.55, 3.955, 4.025, 95_000_000.0),
        (ts_mar_fim, 4.725, 5.005, 4.585, 4.90, 60_000_000.0),
        (ts_hoje, 41.10, 41.70, 40.90, 41.40, 35_000_000.0),
    ]
    vazio = macro.SerieTemporalAsOf([])
    painel = macro.PainelMacro10Anos(
        selic_diaria=macro.SerieTemporalAsOf([(ts_mar_ini - 86400, 4.25), (ts_mar_fim, 3.75)]),
        ipca_12m_divulgado=macro.SerieTemporalAsOf([(ts_mar_ini - 86400, 4.01)]),
        fed_funds=macro.SerieTemporalAsOf([(ts_mar_ini - 86400, 1.58), (ts_mar_fim, 0.08)]),
        us10y=macro.SerieTemporalAsOf([(ts_mar_fim, 0.70)]),
        us2y=macro.SerieTemporalAsOf([(ts_mar_fim, 0.25)]),
        us_real_10y=vazio,
        us_cpi_12m_divulgado=macro.SerieTemporalAsOf([(ts_mar_ini - 86400, 2.30)]),
        vix=macro.SerieTemporalAsOf([(ts_mar_ini, 33.4), (ts_mar_meio, 82.7), (ts_mar_fim, 53.5)]),
        dxy=vazio,
        bench_ibov=vazio,
        bench_btc=vazio,
        bench_sp500=vazio,
    )

    periodo_mes = mem10.extrair_periodo_historico_da_pergunta("PETR4 em março de 2020")
    assert periodo_mes is not None
    res_mes = mem10.consultar_dados_historicos_10a(
        periodo=periodo_mes,
        painel_macro=painel,
        simbolo="PETR4",
        screener="brazil",
        moeda="R$",
        casas_decimais=2,
        velas_nominais_10a=velas_nom,
        velas_ajustadas_10a=velas_adj,
        preco_atual_hoje=41.40,
    )
    assert res_mes.encontrou_dados is True
    assert "R$ 11,30" in res_mes.card_html_deterministico
    assert "R$ 14,00" in res_mes.card_html_deterministico
    assert "COVID-19" in res_mes.card_html_deterministico
    assert "pico 82,7" in res_mes.card_html_deterministico

    periodo_dia = mem10.extrair_periodo_historico_da_pergunta("Quanto custava PETR4 em 18/03/2020?")
    assert periodo_dia is not None
    res_dia = mem10.consultar_dados_historicos_10a(
        periodo=periodo_dia,
        painel_macro=painel,
        simbolo="PETR4",
        screener="brazil",
        moeda="R$",
        casas_decimais=2,
        velas_nominais_10a=velas_nom,
        velas_ajustadas_10a=velas_adj,
        preco_atual_hoje=41.40,
    )
    assert "R$ 11,50" in res_dia.card_html_deterministico
    assert "Total c/ dividendos" in res_dia.card_html_deterministico


def test_roteamento_hibrido_arroba_causal_e_panorama_macro() -> None:
    assert bot.REGEX_PERGUNTA_CAUSAL_OU_MACRO.search("@OsMagnatasdaB3bot por que o dólar está caindo hoje?") is not None
    assert bot.REGEX_PERGUNTA_CAUSAL_OU_MACRO.search("@OsMagnatasdaB3bot o que explica a queda da Petrobras") is not None
    assert bot.REGEX_PERGUNTA_CAUSAL_OU_MACRO.search("@OsMagnatasdaB3bot barra de 15 min do WIN foi positiva?") is not None
    assert bot.REGEX_PERGUNTA_CAUSAL_OU_MACRO.search("/analise PETR4 15m") is None
    assert bot.REGEX_PERGUNTA_CAUSAL_OU_MACRO.search("/sugestao") is None

    ativo_dolar = bot.identificar_ativo_na_pergunta(
        "@OsMagnatasdaB3bot por que o dólar está caindo hoje?",
        bot_username="OsMagnatasdaB3bot",
    )
    assert ativo_dolar is not None and ativo_dolar.simbolo == "USDBRL"

    ctx_m, card_m = bot.montar_panorama_macro_mercado_ao_vivo(permitir_rede=False)
    assert "Selic" in card_m or "Fluxo de Mercado" in card_m
    assert ctx_m != ""


def test_analise_candles_price_action_e_consulta_intraday_win_csv(tmp_path: Path) -> None:
    """Valida leitura completa de Price Action (Martelo, Engolfo, Marubozu, Doji),
    primeiro dia útil sem vazamento de março, formatação de pontos sem bug e leitura de CSV local WIN_15m.
    """
    # 1. Padrões de candle
    pa_forca = mem10.analisar_candle_price_action((1_612_180_800.0, 115000.0, 117600.0, 114900.0, 117500.0, 1000.0))
    assert pa_forca.eh_positiva is True
    assert "Força Compradora" in pa_forca.padrao_candle

    pa_martelo = mem10.analisar_candle_price_action((1_612_180_800.0, 100.0, 100.5, 95.0, 100.4, 1000.0))
    assert "Martelo" in pa_martelo.padrao_candle or "Libélula" in pa_martelo.padrao_candle

    pa_engolfo = mem10.analisar_candle_price_action(
        (1_612_181_700.0, 99.0, 103.5, 98.8, 103.2, 2000.0),
        vela_anterior=(1_612_180_800.0, 102.0, 102.5, 99.5, 100.0, 1500.0),
    )
    assert pa_engolfo.padrao_candle == "Engolfo de Alta"

    # 2. Pergunta do usuário sobre WIN 15 min no 1º dia útil de Fevereiro de 2021
    pergunta = "@OsMagnatasdaB3bot barra de 15 min do WIN no primeiro dia útil de Fevereiro de 2021 foi positiva ou negativa?"
    periodo = mem10.extrair_periodo_historico_da_pergunta(pergunta)
    assert periodo is not None
    assert periodo.eh_data_pontual is True
    assert periodo.selecao_pontual == "primeiro"

    ativo_win = bot.identificar_ativo_na_pergunta(pergunta, bot_username="OsMagnatasdaB3bot")
    assert ativo_win is not None and ativo_win.simbolo == "IBOV"
    assert bot._extrair_timeframe_explicito(pergunta) == "15m"

    # Sem CSV local: avisa limitação 15m/IBOV e analisa o candle diário 1D exato de 01/02/2021 sem vazar 01/03/2021
    aviso = bot._avaliar_limitacao_consulta_historica(pergunta, periodo, ativo_win, tf_explicito="15m", tem_velas_intraday=False)
    assert "15M" in aviso and "IBOV" in aviso

    velas_d = [
        (dt.datetime(2021, 2, 1, 13, 0, tzinfo=dt.timezone.utc).timestamp(), 115093.0, 118200.0, 115050.0, 117518.0, 1000.0),
        (dt.datetime(2021, 2, 26, 13, 0, tzinfo=dt.timezone.utc).timestamp(), 112000.0, 112500.0, 109827.0, 110035.0, 1000.0),
        (dt.datetime(2021, 3, 1, 13, 0, tzinfo=dt.timezone.utc).timestamp(), 110036.0, 112000.0, 109900.0, 110335.0, 1000.0),
    ]
    res_sem_csv = mem10.consultar_dados_historicos_10a(
        periodo=periodo,
        painel_macro=None,
        simbolo="IBOV",
        screener="brazil",
        moeda="pts",
        casas_decimais=0,
        velas_nominais_10a=velas_d,
        velas_ajustadas_10a=velas_d,
        aviso_limitacao=aviso,
    )
    assert res_sem_csv.encontrou_dados is True
    assert "01/02/2021" in res_sem_csv.card_html_deterministico
    assert "01/03/2021" not in res_sem_csv.card_html_deterministico
    assert "115.093 pts" in res_sem_csv.card_html_deterministico
    assert "115,093" not in res_sem_csv.card_html_deterministico
    assert "POSITIVA" in res_sem_csv.card_html_deterministico

    # 3. Com CSV local ProfitChart (WIN_15m.csv) -> lê a 1ª barra exata de 15m de 01/02/2021!
    csv_file = tmp_path / "WIN_15m.csv"
    csv_file.write_text(
        "Data;Hora;Abertura;Maxima;Minima;Fechamento;Volume\n"
        "01/02/2021;09:00;116200;116950;116100;116850;45000\n"
        "01/02/2021;09:15;116850;117000;116600;116700;38000\n",
        encoding="utf-8",
    )
    velas_csv, fonte_csv = bot._carregar_velas_csv_local(
        ativo_win, "15m", periodo.ts_inicio, periodo.ts_fim, texto_original=pergunta, base_dir=tmp_path
    )
    assert len(velas_csv) == 2
    assert "WIN_15m.csv" in fonte_csv

    res_com_csv = mem10.consultar_dados_historicos_10a(
        periodo=periodo,
        painel_macro=None,
        simbolo="WIN",
        screener="brazil",
        moeda="pts",
        casas_decimais=0,
        velas_nominais_10a=velas_d,
        velas_ajustadas_10a=velas_d,
        velas_intraday_periodo=velas_csv,
        intervalo_intraday="15m",
        fonte_intraday=fonte_csv,
    )
    assert "01/02/2021 09:00 BRT" in res_com_csv.card_html_deterministico
    assert "POSITIVA (Alta)" in res_com_csv.card_html_deterministico
    assert "116.200 pts" in res_com_csv.card_html_deterministico
    assert "116.850 pts" in res_com_csv.card_html_deterministico
