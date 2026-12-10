"""Suíte Formal de Testes Quantitativos, Geométricos, Anti-Leakage e XGBoost Real."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

import bot_daytrade as bot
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


def test_vale3_ev_negativo_bloqueado_pela_trava_e_formatacao() -> None:
    """Garante que setups com EV negativo (como VALE3 com -0,06R) jamais gerem call operacional."""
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
    """Valida que Short nunca imprime Resistência como Alvo e que ativos < US$ 0,01 mantêm geometria."""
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
    assert "38,90" not in msg  # Resistência 2 jamais pode aparecer como Alvo de Short!
    assert bot._fmt_preco(plano_short.alvo_1, "R$", 2) in msg


def test_anti_leakage_mutacao_futura_e_paridade_treino_inferencia() -> None:
    """Prova matematicamente que mutar velas t+1..N não altera 1 único bit das features em t
    e que a matriz de treino e o vetor de inferência ao vivo são bit-a-bit idênticos.
    """
    velas = _gerar_serie_ohlcv_deterministica(n=310)
    idx_t = 245

    mat_treino = qxgb.extrair_matriz_features_causais(velas)
    vet_inferencia = qxgb.extrair_vetor_features_fechadas(velas, idx_t=idx_t)

    # 1. Paridade 100% Treino vs Inferência
    np.testing.assert_allclose(vet_inferencia[0], mat_treino[idx_t], rtol=0.0, atol=0.0, equal_nan=True)

    # 2. Mutação extrema de todas as velas futuras (idx_t + 1 em diante)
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
    # Simula consulta no meio do dia (12h após abertura da vela diária -> vela ainda não fechou!)
    fechadas, aberta = qxgb.separar_velas_fechadas(velas, intervalo="1d", agora_utc_ts=ts_abertura_ultima + 43200.0)
    assert len(fechadas) == 59
    assert aberta == velas[-1]

    # Simula consulta após o fechamento da vela diária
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
    opens = [100.0, 100.0, 88.0, 88.0]   # Barra 2 abre com gap brutal abaixo do stop (96.0)
    highs = [101.0, 101.0, 90.0, 90.0]
    lows = [99.0, 99.5, 87.0, 87.0]
    closes = [100.0, 100.2, 89.0, 89.0]
    atrs = [2.0, 2.0, 2.0, 2.0]

    # Entrada em opens[1] = 100.0, mult_atr=2.0 -> r_unit = 4.0 (Stop = 96.0). Na barra 2, open = 88.0 -> -3.0R!
    res_gap = qxgb.simular_trade_triple_barrier(
        opens, highs, lows, closes, atrs, idx_sinal=0, direcao="COMPRA", horizonte_bars=3, mult_atr_stop=2.0, rr_alvo=1.5, custo_r=0.06
    )
    assert res_gap is not None
    assert res_gap[0] == pytest.approx(-3.06, abs=1e-4)

    # Barra ambígua que toca tanto o Stop (96.0) quanto o Alvo (106.0) -> deve registrar derrota (-1.06R)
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
    ts0 = 1_700_006_400.0  # Alinhado a múltiplo exato de 4h UTC
    velas_1h = _gerar_serie_ohlcv_deterministica(n=40, ts_inicial=ts0, passo_s=3600)
    agg_40 = bot._agregar_velas_bloco(velas_1h, fator=4, screener="crypto")
    velas_41 = velas_1h + [(ts0 + 40 * 3600, 105.0, 106.0, 104.0, 105.5, 900_000.0)]
    agg_41 = bot._agregar_velas_bloco(velas_41, fator=4, screener="crypto")
    # Todas as 10 velas 4h fechadas anteriores permanecem 100% imutáveis quando entra a 41ª hora!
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
    """Verifica os 8 artefatos reais .ubj e .meta.json treinados via Purged Walk-Forward em `models/`."""
    esperados = (
        "xgb_b3_long",
        "xgb_b3_short",
        "xgb_cripto_long",
        "xgb_cripto_short",
        "xgb_global_long",
        "xgb_global_short",
        "xgb_geral_long",
        "xgb_geral_short",
    )
    velas = _gerar_serie_ohlcv_deterministica(n=275, ts_inicial=1_700_000_000.0)
    ts_pos = velas[-1][0] + 90_000.0

    for mid in esperados:
        carregado = qxgb.carregar_modelo_serializado(mid)
        assert carregado is not None, f"Artefato {mid} ausente ou inválido em {qxgb.MODELS_DIR_DEFAULT}"
        bst, meta = carregado
        assert meta["feature_names"] == list(qxgb.FEATURE_NAMES)
        assert meta["num_trees"] >= 12
        assert bst.num_boosted_rounds() >= 12

    for scr, simb, dir_op in (
        ("brazil", "PETR4", "COMPRA"),
        ("brazil", "VALE3", "VENDA"),
        ("crypto", "BTCUSDT", "VENDA"),
        ("cfd", "XAUUSD", "COMPRA"),
    ):
        pred = qxgb.prever_probabilidade_xgboost(
            velas=velas,
            intervalo="1d",
            screener=scr,
            simbolo=simb,
            direcao=dir_op,
            agora_utc_ts=ts_pos,
        )
        assert pred.disponivel is True
        assert 0.05 <= pred.prob_vitoria_calibrada <= 0.92
        assert pred.fator_chave_shap != ""

