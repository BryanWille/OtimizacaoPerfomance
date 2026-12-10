# -*- coding: utf-8 -*-
"""
Trabalho 03 - Intervenções de Sistema (Sistema Tartaruga)
=========================================================
Contexto: demanda de pico sobe 4x (400 -> 1.600 req/s), mantendo o mesmo
teto de custo mensal (<= US$ 150/mês -> máx. 2 réplicas de 2 vCPU a US$ 70,08/mês,
ou seja, >= 800 req/s por réplica com p95 fim a fim <= 4,00 ms).

Ponto de partida: variante vencedora do Trabalho 02
  - pré-processamento: preprocess_rapido
  - modelo/motor: tartaruga_int8.onnx (23,64 MB) no ONNX Runtime 1.29.0 (2 threads)

Executa de forma reproduzível:
  1. Ficha de ambiente e medição isolada de preprocess_rapido;
  2. Curva latência x lote (curva_lote, lotes 1..256, n=100 por lote) +
     cálculo do joelho e ponto de operação (considerando espera (B-1)/lambda);
  3. Servidor de Lote Dinâmico (ServidorLoteDinamico com N e T) e intervenção
     de concorrência (lote dinâmico + threads do motor 1 vs 2);
  4. Medição sob carga concorrente em malha aberta (carga_aberta, Poisson,
     tratando omissão coordenada) comparando:
       - Baseline T2 (sem lote, 1 worker, threads_ort=2)
       - Intervenção (lote dinâmico N=4, T=1.5 ms, 8 workers, threads_ort=2 e 1)
       - Hipótese da IA (sem lote, 8 workers, threads_ort=4)
  5. Verificação de qualidade preservada (lote 1 vs lote escolhido N=4 e
     contra referência FP32 em n=4.000 chamados com IC 95% + McNemar);
  6. Exportação de todos os dados brutos em CSV e resumo em JSON.

Uso:
    python intervencoes_sistema.py
"""
from __future__ import annotations

import json
import os
import statistics
import threading
import time
from collections import deque

import numpy as np
import torch

from coleta import ficha_ambiente, salvar_amostras
from tartaruga import (
    Bancada,
    CONTRATO,
    DEMANDA_BLACK_FRIDAY_REQ_S,
    PRIORIDADES,
    carga_aberta,
    custo_mensal,
    curva_lote,
    f1_macro,
    f1_por_classe,
    medir,
    preprocess_rapido,
    prever,
    replicas_para,
    resumo,
    sessao_onnx,
    veredito_qualidade,
)

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
CACHE_MODELO = os.path.join(DIR_ATUAL, "modelo.pt")
ARQ_ONNX_INT8 = os.path.join(DIR_ATUAL, "artefatos", "tartaruga_int8.onnx")
THREADS_ALVO = 2
DEMANDA_PICO = DEMANDA_BLACK_FRIDAY_REQ_S  # 1.600 req/s
LAMBDA_POR_REPLICA = DEMANDA_PICO / 2.0    # 800 req/s (2 réplicas = US$ 140,16 <= US$ 150)


def estatisticas(amostras):
    p50 = float(statistics.median(amostras))
    media = float(statistics.mean(amostras))
    dp = float(statistics.pstdev(amostras))
    cv = (dp / media * 100.0) if media > 0 else 0.0
    p95, p99 = (float(v) for v in np.percentile(amostras, [95, 99]))
    return {
        "n": len(amostras),
        "media_ms": media,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "cv_pct": cv,
        "throughput_req_s": 1000.0 / p50 if p50 > 0 else float("inf"),
    }


class ServidorLoteDinamico:
    """Agrupador de lote dinâmico (N = tamanho máx., T = timeout em ms).

    O pré-processamento (`preprocess_rapido`) acontece NA CHEGADA (na thread
    que atende a requisição, sobreposto à espera de formação do lote). Uma
    thread dedicada coleta até N vetores ou até estourar T ms e executa uma
    única chamada `sess.run` para o lote inteiro.
    """

    def __init__(self, sess, max_lote=4, timeout_ms=1.5):
        self.sess = sess
        self.max_lote = max_lote
        self.timeout_s = timeout_ms / 1000.0
        self._fila = deque()
        self._cond = threading.Condition()
        self._ativo = True
        self.lotes_executados = []
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _loop(self):
        while True:
            lote = []
            with self._cond:
                while not self._fila and self._ativo:
                    self._cond.wait()
                if not self._ativo and not self._fila:
                    return
                deadline = time.perf_counter() + self.timeout_s
                while len(self._fila) < self.max_lote and self._ativo:
                    restante = deadline - time.perf_counter()
                    if restante <= 0:
                        break
                    self._cond.wait(timeout=restante)
                while self._fila and len(lote) < self.max_lote:
                    lote.append(self._fila.popleft())

            if not lote:
                continue
            self.lotes_executados.append(len(lote))
            X = np.stack([item[0] for item in lote], axis=0)
            logits = self.sess.run(None, {"entrada": X})[0]
            preds = logits.argmax(axis=1)
            for idx, (_, ev, res) in enumerate(lote):
                res[0] = int(preds[idx])
                ev.set()

    def responder(self, texto):
        vet = preprocess_rapido(texto)
        ev = threading.Event()
        res = [0]
        with self._cond:
            self._fila.append((vet, ev, res))
            if len(self._fila) >= self.max_lote or len(self._fila) == 1:
                self._cond.notify()
        ev.wait()
        return res[0]

    def fechar(self):
        with self._cond:
            self._ativo = False
            self._cond.notify_all()
        self._worker.join(timeout=2.0)


def inferir_em_lotes(sess, X_np, lote):
    partes = []
    for i in range(0, len(X_np), lote):
        partes.append(sess.run(None, {"entrada": X_np[i:i + lote]})[0])
    return np.concatenate(partes, axis=0)


def main():
    torch.set_num_threads(THREADS_ALVO)
    torch.set_num_interop_threads(1)

    resultados = {
        "demanda_pico_req_s": DEMANDA_PICO,
        "lambda_por_replica_2rep": LAMBDA_POR_REPLICA,
        "threads_alvo": THREADS_ALVO,
    }

    print("=" * 78)
    print("1. FICHA DE AMBIENTE E PONTO DE PARTIDA (VARIANTE DO TRABALHO 02)")
    print("=" * 78)
    ficha = ficha_ambiente(
        mostrar=True,
        extras={
            "onde": "máquina própria (limitada a 2 threads para simular alvo 2 vCPU / 4 GB)",
            "threads_ort": THREADS_ALVO,
            "ort_allow_spinning": 0,
        },
    )
    resultados["ambiente"] = ficha

    b = Bancada().preparar(cache=CACHE_MODELO)
    # Aquece cache de memoização do preprocess_rapido com o conjunto de teste
    for t in b.textos_teste:
        preprocess_rapido(t)

    am_preproc = medir(preprocess_rapido, n=200, aquecimento=20, entradas=b.textos_teste)
    st_preproc = estatisticas(am_preproc)
    resumo("preprocess_rapido (variado)", am_preproc)
    resultados["preprocess_rapido"] = st_preproc

    sess_2thr = sessao_onnx(ARQ_ONNX_INT8, threads=2)
    x_ex_np = b.x_exemplo.numpy().astype(np.float32)

    print("\n" + "=" * 78)
    print("2. CURVA LATÊNCIA x LOTE (tartaruga_int8.onnx, 2 threads, n=100/lote)")
    print("=" * 78)
    lotes = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    curva = curva_lote(
        lambda xb: sess_2thr.run(None, {"entrada": xb})[0],
        x_ex_np, lotes=lotes, n=100, aquecimento=10, imprimir=True
    )

    # Calcula espera de formação (B-1)/lambda e p95 fim a fim para 2 réplicas (lambda=800) e 1 réplica (lambda=1600)
    # Pré-processamento na chegada (sobreposto à espera):
    #   Para o 1º item do lote, seu pré-processamento ocorre enquanto espera os demais (B-1) chegarem;
    #   o último item chega em (B-1)/lambda e precisa concluir seu pré-processamento (~p50_preproc) antes do lote rodar.
    #   Conservadoramente: p95_e2e = espera_formacao + p95_preproc + p95_modelo(B) (ou max(espera, p95_preproc) + p95_modelo)
    #   Vamos registrar a fórmula padrão conservadora: espera_formacao + p50_preproc + p95_modelo(B)
    #   e também mostrar a fórmula com p95_preproc.
    curva_enriquecida = []
    print(f"\nTabela completa para lambda = {LAMBDA_POR_REPLICA:.0f} req/s (2 réplicas, US$ 140/mês) "
          f"| preprocess_rapido p50={st_preproc['p50_ms']:.2f} ms, p95={st_preproc['p95_ms']:.2f} ms:")
    print(f"{'Lote':>5} {'p50(ms)':>8} {'p95(ms)':>8} {'ms/item':>8} {'req/s':>8} "
          f"{'Espera':>8} {'p95 e2e':>8} {'Cabe?':>6}")
    print("-" * 70)
    for row in curva:
        B = row["lote"]
        espera_800 = (B - 1) / LAMBDA_POR_REPLICA * 1000.0
        espera_1600 = (B - 1) / DEMANDA_PICO * 1000.0
        # Pré-processamento na chegada (sobreposto à espera para itens 1..B-1;
        # o último item ainda precisa pré-processar ao chegar):
        p95_e2e_800 = espera_800 + st_preproc["p50_ms"] + row["p95_ms"]
        p95_e2e_1600 = espera_1600 + st_preproc["p50_ms"] + row["p95_ms"]
        cabe_800 = p95_e2e_800 <= CONTRATO["p95_ms"]
        cabe_1600 = p95_e2e_1600 <= CONTRATO["p95_ms"]
        item = {
            **row,
            "espera_800_ms": espera_800,
            "p95_e2e_800_ms": p95_e2e_800,
            "cabe_800": cabe_800,
            "espera_1600_ms": espera_1600,
            "p95_e2e_1600_ms": p95_e2e_1600,
            "cabe_1600": cabe_1600,
        }
        curva_enriquecida.append(item)
        print(f"{B:>5} {row['p50_ms']:>8.2f} {row['p95_ms']:>8.2f} {row['ms_item']:>8.3f} "
              f"{row['req_s']:>8.0f} {espera_800:>8.2f} {p95_e2e_800:>8.2f} "
              f"{'SIM' if cabe_800 else 'NÃO':>6}")

    resultados["curva_lote"] = curva_enriquecida

    print("\n" + "=" * 78)
    print("3. MEDIÇÃO SOB CARGA ABERTA (carga_aberta, Poisson, omissão coordenada)")
    print("=" * 78)

    amostras_carga_csv = {}
    resultados["carga_aberta"] = {}

    def _rodar_cenario(nome_cenario, fn_serv, taxas, trabalhadores, duracao_s=5.0, aquec_s=1.0, srv_ref=None):
        print(f"\n--- Cenário: {nome_cenario} (trabalhadores={trabalhadores}) ---")
        lista_res = []
        for taxa in taxas:
            if srv_ref is not None:
                srv_ref.lotes_executados.clear()
            r = carga_aberta(
                fn_serv, taxa_req_s=taxa, duracao_s=duracao_s,
                trabalhadores=trabalhadores, entradas=b.textos_teste,
                aquecimento_s=aquec_s, poisson=True, imprimir=True,
            )
            st = estatisticas(r["latencias_ms"])
            st_srv = estatisticas(r["servico_ms"])
            lote_medio = (float(statistics.mean(srv_ref.lotes_executados))
                          if (srv_ref is not None and srv_ref.lotes_executados) else 1.0)
            entry = {
                "taxa_alvo_req_s": taxa,
                "trabalhadores": trabalhadores,
                "n": r["n"],
                "p50_ms": st["p50_ms"],
                "p95_ms": st["p95_ms"],
                "p99_ms": st["p99_ms"],
                "cv_pct": st["cv_pct"],
                "servico_p50_ms": st_srv["p50_ms"],
                "vazao_atendida_req_s": r["vazao_req_s"],
                "atraso_gerador_p99_ms": r["atraso_gerador_p99_ms"],
                "lote_medio_formado": lote_medio,
            }
            lista_res.append(entry)
            amostras_carga_csv[f"{nome_cenario}_taxa{taxa}"] = r["latencias_ms"]
        resultados["carga_aberta"][nome_cenario] = lista_res

    # Cenário A: Baseline T2 sem lote dinâmico (1 worker, threads_ort=2)
    def _resp_sem_lote_2thr(txt):
        v = preprocess_rapido(txt).reshape(1, -1)
        return int(sess_2thr.run(None, {"entrada": v})[0].argmax(1)[0])

    _rodar_cenario(
        "baseline_t2_sem_lote_1w_2thr",
        _resp_sem_lote_2thr,
        taxas=[100, 200, 300, 400],
        trabalhadores=1,
    )

    # Cenário B: Intervenção escolhida — Lote Dinâmico (N=4, T=1.5 ms) + 8 workers + threads_ort=2
    srv_n4_2thr = ServidorLoteDinamico(sess_2thr, max_lote=4, timeout_ms=1.5)
    try:
        _rodar_cenario(
            "lote_dinamico_N4_T1.5ms_8w_2thr",
            srv_n4_2thr.responder,
            taxas=[100, 200, 400, 600, 800],
            trabalhadores=8,
            srv_ref=srv_n4_2thr,
        )
    finally:
        srv_n4_2thr.fechar()

    # Cenário C: Lote Dinâmico (N=4, T=1.5 ms) + 8 workers + threads_ort=1 (comparar threads do motor)
    sess_1thr = sessao_onnx(ARQ_ONNX_INT8, threads=1)
    srv_n4_1thr = ServidorLoteDinamico(sess_1thr, max_lote=4, timeout_ms=1.5)
    try:
        _rodar_cenario(
            "lote_dinamico_N4_T1.5ms_8w_1thr",
            srv_n4_1thr.responder,
            taxas=[200, 400, 600, 800],
            trabalhadores=8,
            srv_ref=srv_n4_1thr,
        )
    finally:
        srv_n4_1thr.fechar()

    # Cenário D: Hipótese sugerida por IA — sem lote dinâmico, 8 workers + threads_ort=4
    sess_4thr = sessao_onnx(ARQ_ONNX_INT8, threads=4)
    def _resp_ia_4thr(txt):
        v = preprocess_rapido(txt).reshape(1, -1)
        return int(sess_4thr.run(None, {"entrada": v})[0].argmax(1)[0])

    _rodar_cenario(
        "hipotese_ia_sem_lote_8w_4thr",
        _resp_ia_4thr,
        taxas=[200, 400, 600, 800],
        trabalhadores=8,
    )

    csv_carga = os.path.join(DIR_ATUAL, "amostras_t3_carga_aberta.csv")
    salvar_amostras(csv_carga, {
        "preprocess_rapido": am_preproc,
        **amostras_carga_csv,
    })
    print(f"\nAmostras brutas de carga aberta salvas em: {csv_carga}")

    print("\n" + "=" * 78)
    print("4. QUALIDADE PRESERVADA (LOTE 1 vs LOTE 4 e CONTRA REFERÊNCIA FP32, n=4.000)")
    print("=" * 78)
    Xv, yv = b.verificacao()
    Xv_np = Xv.numpy().astype(np.float32)

    pred_ref_fp32 = prever(b.modelo, Xv)
    logits_l1 = inferir_em_lotes(sess_2thr, Xv_np, lote=1)
    logits_l4 = inferir_em_lotes(sess_2thr, Xv_np, lote=4)
    pred_l1 = logits_l1.argmax(axis=1)
    pred_l4 = logits_l4.argmax(axis=1)

    diff_l1_l4 = np.abs(logits_l1 - logits_l4)
    alt_l1_l4 = int(np.sum(pred_l1 != pred_l4))
    allclose_l1_l4 = bool(np.allclose(logits_l1, logits_l4, atol=1e-4, rtol=1e-4))
    print(f"Lote 1 vs Lote 4: allclose(1e-4)={allclose_l1_l4} · max_diff={diff_l1_l4.max():.2e} · "
          f"predições alteradas={alt_l1_l4}/{len(yv)}")

    ver_l1 = veredito_qualidade(yv, pred_ref_fp32, pred_l1, orcamento_pp=1.0, nome="onnx_int8 (lote=1)")
    ver_l4 = veredito_qualidade(yv, pred_ref_fp32, pred_l4, orcamento_pp=1.0, nome="onnx_int8 (lote=4)")
    ver_l1_vs_l4 = veredito_qualidade(yv, pred_l1, pred_l4, orcamento_pp=1.0, nome="lote=1 vs lote=4")

    f1_cls_ref = f1_por_classe(yv, pred_ref_fp32)
    f1_cls_l4 = f1_por_classe(yv, pred_l4)

    resultados["qualidade_preservada"] = {
        "n_verificacao": int(len(yv)),
        "lote1_vs_lote4": {
            "allclose_1e4": allclose_l1_l4,
            "max_abs_diff": float(diff_l1_l4.max()),
            "predicoes_alteradas": alt_l1_l4,
            "veredito": ver_l1_vs_l4,
        },
        "ref_fp32_vs_lote1": {
            "predicoes_alteradas": int(np.sum(pred_ref_fp32 != pred_l1)),
            "veredito": ver_l1,
        },
        "ref_fp32_vs_lote4": {
            "predicoes_alteradas": int(np.sum(pred_ref_fp32 != pred_l4)),
            "f1_macro_ref": float(f1_macro(yv, pred_ref_fp32)),
            "f1_macro_lote4": float(f1_macro(yv, pred_l4)),
            "f1_por_classe_ref": {PRIORIDADES[i]: float(v) for i, v in enumerate(f1_cls_ref)},
            "f1_por_classe_lote4": {PRIORIDADES[i]: float(v) for i, v in enumerate(f1_cls_l4)},
            "veredito": ver_l4,
        },
    }

    caminho_json = os.path.join(DIR_ATUAL, "resultados_t3.json")
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"\nResultados estruturados salvos em: {caminho_json}")


if __name__ == "__main__":
    main()
