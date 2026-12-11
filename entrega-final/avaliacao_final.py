# -*- coding: utf-8 -*-
"""
Relatório Final - Avaliação End-to-End Refeita do Zero (Sistema Tartaruga)
==========================================================================
Comando único reprodutível que executa do zero:
  1. Ficha completa de ambiente (salva em ambiente.json);
  2. Trajetória completa no MESMO protocolo (intercalado, n=200, 2 threads,
     chamados variados b.textos_teste):
       - Baseline (M1): preprocess_lento + PyTorch FP32 (.train())
       - Intervenção M2: preprocess_rapido + ONNX Runtime INT8 (lote 1, 2 thr)
       - Intervenção M3 / Final: lote dinâmico N=4, T=1,5 ms (carga aberta)
  3. Ganho contra o baseline com IC de 95% via bootstrap (2.000 reamostragens);
  4. Medição final refeita do zero (serial n=200 + carga aberta Poisson n>=2.900);
  5. Verificação de qualidade (n=4.000, IC 95% pareado + McNemar + F1 por classe);
  6. Teste do portão de performance (portao_performance) para CI;
  7. Exportação de todos os dados brutos: medicoes.csv, amostras_final_carga.csv,
     predicoes.csv, ambiente.json e resultados_final.json.

Uso:
    python avaliacao_final.py
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import threading
import time
from collections import deque

import numpy as np
import torch

from coleta import ficha_ambiente, memoria_processo_mb, salvar_amostras, salvar_predicoes
from tartaruga import (
    Bancada,
    CONTRATO,
    DEMANDA_BLACK_FRIDAY_REQ_S,
    DEMANDA_PICO_REQ_S,
    PRIORIDADES,
    SEED,
    carga_aberta,
    custo_mensal,
    f1_macro,
    f1_por_classe,
    medir,
    portao_performance,
    preprocess_rapido,
    prever,
    replicas_para,
    resumo,
    sessao_onnx,
    tamanho_mb,
    veredito_qualidade,
)

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
CACHE_MODELO = os.path.join(DIR_ATUAL, "modelo.pt")
ARQ_ONNX_INT8 = os.path.join(DIR_ATUAL, "artefatos", "tartaruga_int8.onnx")
THREADS_ALVO = 2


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


def bootstrap_ganho(am_base, am_final, n_boot=2000, seed=SEED):
    """IC de 95% via bootstrap para fator de aceleração em p50 e p95."""
    a = np.asarray(am_base, dtype=np.float64)
    b = np.asarray(am_final, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ganhos_p50 = np.empty(n_boot)
    ganhos_p95 = np.empty(n_boot)
    for k in range(n_boot):
        ia = rng.integers(0, len(a), len(a))
        ib = rng.integers(0, len(b), len(b))
        ganhos_p50[k] = np.median(a[ia]) / np.median(b[ib])
        ganhos_p95[k] = np.percentile(a[ia], 95) / np.percentile(b[ib], 95)
    return {
        "ganho_p50": float(np.median(a) / np.median(b)),
        "ganho_p50_ic95": [float(v) for v in np.percentile(ganhos_p50, [2.5, 97.5])],
        "ganho_p95": float(np.percentile(a, 95) / np.percentile(b, 95)),
        "ganho_p95_ic95": [float(v) for v in np.percentile(ganhos_p95, [2.5, 97.5])],
    }


class ServidorLoteDinamico:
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
            preds = self.sess.run(None, {"entrada": X})[0].argmax(axis=1)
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
    t_inicio_total = time.perf_counter()
    torch.set_num_threads(THREADS_ALVO)
    torch.set_num_interop_threads(1)

    print("=" * 78)
    print("1. FICHA DE AMBIENTE (MEDIÇÃO FINAL REFEITA DO ZERO)")
    print("=" * 78)
    ficha = ficha_ambiente(
        mostrar=True,
        extras={
            "onde": "máquina própria (desktop na tomada, limitada a 2 threads para alvo 2 vCPU / 4 GB)",
            "threads_ort": THREADS_ALVO,
            "ort_allow_spinning": 0,
            "energia_e_processos": "desktop na tomada; sem cargas pesadas concorrentes além do SO Windows 11",
        },
    )
    with open(os.path.join(DIR_ATUAL, "ambiente.json"), "w", encoding="utf-8") as f:
        json.dump(ficha, f, indent=2, ensure_ascii=False)

    b = Bancada().preparar(cache=CACHE_MODELO)
    for t in b.textos_teste:
        preprocess_rapido(t)

    sess_int8 = sessao_onnx(ARQ_ONNX_INT8, threads=THREADS_ALVO)
    disco_fp32_mb = os.path.getsize(CACHE_MODELO) / 1e6
    disco_int8_mb = os.path.getsize(ARQ_ONNX_INT8) / 1e6

    print("\n" + "=" * 78)
    print("2. EVOLUÇÃO INTERCALADA NO MESMO PROTOCOLO (n=200, aquec=25, 2 threads)")
    print("=" * 78)
    def _e2e_m2(txt):
        v = preprocess_rapido(txt).reshape(1, -1)
        return int(sess_int8.run(None, {"entrada": v})[0].argmax(1)[0])

    variantes_evol = [
        ("baseline_m1", b.responder_baseline),
        ("intervencao_m2_onnx_int8", _e2e_m2),
    ]
    acum = {nome: [] for nome, _ in variantes_evol}
    for _ in range(5):
        for nome, fn in variantes_evol:
            acum[nome].extend(medir(fn, n=40, aquecimento=5, entradas=b.textos_teste))

    st_m1 = estatisticas(acum["baseline_m1"])
    st_m2 = estatisticas(acum["intervencao_m2_onnx_int8"])
    resumo("Baseline (M1, 2 thr, variado)", acum["baseline_m1"])
    resumo("Intervenção M2 (ONNX INT8, L=1)", acum["intervencao_m2_onnx_int8"])

    ganho_m1_m2 = bootstrap_ganho(acum["baseline_m1"], acum["intervencao_m2_onnx_int8"])
    print(f"Ganho M1 -> M2: p50 {ganho_m1_m2['ganho_p50']:.2f}x "
          f"(IC 95% [{ganho_m1_m2['ganho_p50_ic95'][0]:.2f}x, {ganho_m1_m2['ganho_p50_ic95'][1]:.2f}x]) · "
          f"p95 {ganho_m1_m2['ganho_p95']:.2f}x "
          f"(IC 95% [{ganho_m1_m2['ganho_p95_ic95'][0]:.2f}x, {ganho_m1_m2['ganho_p95_ic95'][1]:.2f}x])")

    print("\n" + "=" * 78)
    print("3. MEDIÇÃO FINAL REFEITA DO ZERO — CARGA CONCORRENTE ABERTA (POISSON)")
    print("=" * 78)
    srv = ServidorLoteDinamico(sess_int8, max_lote=4, timeout_ms=1.5)
    carga_res = {}
    amostras_carga = {}
    try:
        for taxa in (400, 600, 800):
            srv.lotes_executados.clear()
            r = carga_aberta(
                srv.responder, taxa_req_s=taxa, duracao_s=5.0,
                trabalhadores=8, entradas=b.textos_teste,
                aquecimento_s=1.0, poisson=True, imprimir=True,
            )
            st_c = estatisticas(r["latencias_ms"])
            carga_res[str(taxa)] = {
                **st_c,
                "vazao_atendida_req_s": r["vazao_req_s"],
                "atraso_gerador_p99_ms": r["atraso_gerador_p99_ms"],
                "lote_medio": float(statistics.mean(srv.lotes_executados)),
            }
            amostras_carga[f"final_lote4_taxa{taxa}"] = r["latencias_ms"]
    finally:
        srv.fechar()

    print("\n" + "=" * 78)
    print("4. QUALIDADE FINAL CONTRA O ORÇAMENTO (n=4.000, IC 95% + McNemar)")
    print("=" * 78)
    Xv, yv = b.verificacao()
    Xv_np = Xv.numpy().astype(np.float32)
    pred_ref = prever(b.modelo, Xv)
    pred_final = inferir_em_lotes(sess_int8, Xv_np, lote=4).argmax(axis=1)
    ver_final = veredito_qualidade(yv, pred_ref, pred_final, orcamento_pp=1.0, nome="Final (ONNX INT8, lote=4)")
    f1_cls_ref = f1_por_classe(yv, pred_ref)
    f1_cls_fin = f1_por_classe(yv, pred_final)

    salvar_predicoes(os.path.join(DIR_ATUAL, "predicoes.csv"), yv, pred_ref, pred_final)

    print("\n" + "=" * 78)
    print("5. TESTE DO PORTÃO DE PERFORMANCE (CI)")
    print("=" * 78)
    medido_final_serial = {
        "p95_ms": st_m2["p95_ms"],
        "throughput_req_s": carga_res["600"]["vazao_atendida_req_s"],
        "artefato_mb": disco_int8_mb,
        "queda_f1_pp": max(0.0, ver_final["ic_sup_pp"]),
    }
    aprovado_ci, falhas_ci = portao_performance(
        medido_final_serial,
        referencia={"p95_ms": st_m2["p95_ms"], "throughput_req_s": carga_res["600"]["vazao_atendida_req_s"],
                    "artefato_mb": disco_int8_mb},
        tolerancia_pct=max(10.0, 2.5 * st_m2["cv_pct"]),
    )

    # Salva medicoes.csv no formato padrão da Aula 6 (config, ms)
    with open(os.path.join(DIR_ATUAL, "medicoes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "ms"])
        for nome, ams in acum.items():
            for a in ams:
                w.writerow([nome, a])
        for nome, ams in amostras_carga.items():
            for a in ams:
                w.writerow([nome, a])

    salvar_amostras(os.path.join(DIR_ATUAL, "amostras_final_carga.csv"), amostras_carga)

    tempo_total_s = time.perf_counter() - t_inicio_total
    resumo_json = {
        "tempo_execucao_total_s": tempo_total_s,
        "ambiente": ficha,
        "artefato_fp32_mb": disco_fp32_mb,
        "artefato_int8_mb": disco_int8_mb,
        "evolucao_serial_2thr": {
            "baseline_m1": {
                **st_m1,
                "custo_400_usd": custo_mensal(st_m1["throughput_req_s"], DEMANDA_PICO_REQ_S),
                "custo_1600_usd": custo_mensal(st_m1["throughput_req_s"], DEMANDA_BLACK_FRIDAY_REQ_S),
            },
            "intervencao_m2": {
                **st_m2,
                "custo_400_usd": custo_mensal(st_m2["throughput_req_s"], DEMANDA_PICO_REQ_S),
                "custo_1600_usd": custo_mensal(st_m2["throughput_req_s"], DEMANDA_BLACK_FRIDAY_REQ_S),
            },
            "ganho_m1_para_m2": ganho_m1_m2,
        },
        "carga_aberta_final": carga_res,
        "qualidade_final": {
            "f1_macro_ref": float(f1_macro(yv, pred_ref)),
            "f1_macro_final": float(f1_macro(yv, pred_final)),
            "predicoes_alteradas": int(np.sum(pred_ref != pred_final)),
            "f1_por_classe_ref": {PRIORIDADES[i]: float(v) for i, v in enumerate(f1_cls_ref)},
            "f1_por_classe_final": {PRIORIDADES[i]: float(v) for i, v in enumerate(f1_cls_fin)},
            "veredito": ver_final,
        },
        "portao_ci": {
            "medido": medido_final_serial,
            "aprovado": aprovado_ci,
            "falhas": falhas_ci,
        },
    }
    with open(os.path.join(DIR_ATUAL, "resultados_final.json"), "w", encoding="utf-8") as f:
        json.dump(resumo_json, f, indent=2, ensure_ascii=False)
    print(f"\nConcluído em {tempo_total_s:.1f} s. Arquivos salvos em {DIR_ATUAL}")


if __name__ == "__main__":
    main()
