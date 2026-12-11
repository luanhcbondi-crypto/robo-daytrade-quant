# Robô Magnata — Analista Quantitativo, Macroeconômico e Memória Causal 10Y (`xgb-quant-v2.0`)

Sistema quantitativo multi-mercado (B3, Mini-Índice/Mini-Dólar, Criptomoedas, BDRs, Metais e Forex) com validação temporal estrita (zero *look-ahead bias*), integrando:

1. **Leitura Técnica Convergente (`bot_daytrade.py`)**:
   - Coleta de `>= 260` velas reais OHLCV (`Yahoo Finance 10Y` ajustado por `adjclose` para dividendos/JCP na B3, `Binance Vision CDN` e `Stooq`), garantindo convergência real de `SMA(200)`, `EMA(9/21)`, `RSI(14)`, `ATR(14)` e `ADX(14)` pelo método RMA de Wilder.
   - Geometria coerente Long/Short validada por `validar_sanidade_sinal` e `resolver_plano_operacional_coerente`.

2. **Motor Macroeconômico Point-in-Time (`macro_engine.py`)**:
   - **Brasil (API SGS/BCB)**: Meta Selic diária (`432`) e IPCA acumulado 12m (`433`) com `release_lag = +15 dias` pós-fim do mês de referência (impede vazamento antes da divulgação oficial do IBGE).
   - **EUA & Liquidez Global (FRED / Yahoo)**: Fed Funds (`DFF`), Treasuries `10Y` e `2Y` (`DGS10`, `DGS2`), TIPS 10Y (`DFII10`), CPI YoY (`CPIAUCSL`, `lag = +15d`), `^VIX`, `DXY` e Benchmarks (`^BVSP`, `BTC-USD`, `^GSPC`).
   - **Calendário Monetário (COPOM / FOMC)**: Contenção automática `< 24h` antes da decisão oficial (redução de 50% na fração de Kelly).

3. **Machine Learning Real com XGBoost v2.0 (`quant_xgboost.py` + `treinar_xgboost_walkforward.py`)**:
   - **29 features estacionárias causais** (`21` técnicas normalizadas por `ATR` + `8` variáveis de regime macro/cross-asset) com `interaction_constraints` para bloquear subárvores `Macro × Macro` que memorizam datas.
   - **Purged & Embargoed Walk-Forward (5 folds cronológicos sem `shuffle`)**, calibração Out-of-Sample via Platt Scaling, explicabilidade nativa via TreeSHAP (`pred_contribs=True`), bloqueio de modelos diários em timeframes curtos (`5m`/`15m`/`30m`/`1h`) e gate de quarentena OOS (`MIN_OOS_ROC_AUC = 0.510`).
   - **10 artefatos binários nativos `.ubj` + `.meta.json`** em `models/` (`b3`, `cripto`, `bdrs`, `fx_metais` e `geral`, em `long` e `short`).

4. **Memória Histórica Causal de 10 Anos (`memoria_historica_10a.py` + `data/eventos_macro_10a.json`)**:
   - Calcula a taxa de acerto condicional do padrão técnico nos períodos dos últimos 10 anos sob o mesmo regime monetário atual.
   - Associa deterministicamente os maiores choques históricos fechados do ativo (`>= 2.0σ`) aos eventos econômicos/setoriais auditados e aos juros exatos da época, com trava anti-vazamento (`ts_evento <= ts_consulta`) e validador determinístico pós-LLM (`_validar_fidelidade_resposta_llm`).

## Execução de Testes e Re-Treinamento

```bash
pytest -v test_auditoria_quant_ml.py
python treinar_xgboost_walkforward.py
```
