# -*- coding: utf-8 -*-
"""
Trabalho 02 - Intervenções no Modelo (Sistema Tartaruga)
========================================================
Contexto: cliente regulado on-premise, máquina modesta (2 vCPU, 4 GB RAM, sem GPU),
artefato <= 30 MB e queda de macro-F1 <= 1,00 p.p. (IC 95%, n = 4.000).

Mede de forma reproduzível e intercalada (com threads=2):
  1. Ponto de partida (baseline FP32 do Trabalho 01 em 2 threads + ficha de ambiente);
  2. Compressão:
     - Quantização dinâmica INT8 (PyTorch);
     - Pruning não estruturado 50% (PyTorch) — também testa hipótese da IA;
     - Pruning estruturado 50% + ajuste fino (PyTorch, 1 época, lr=1e-4);
     - Destilação de conhecimento (aluno h=512, 6 épocas, T=4.0, alfa=0.7);
  3. Formato e motor (ONNX opset 17 + ONNX Runtime 1.29.0, threads=2, spin=0):
     - ONNX FP32;
     - ONNX INT8 dinâmico (QInt8);
     - ONNX Destilado h=512 FP32;
     - ONNX Destilado h=512 INT8 dinâmico (QInt8);
  4. Equivalência numérica (np.allclose, max_abs_diff, predições alteradas);
  5. Memória isolada por variante em processo novo (memoria_processo_mb);
  6. Latência intercalada (n=200, aquecimento=25) só modelo e fim a fim;
  7. Não-regressão de qualidade (bootstrap pareado 95%, McNemar, F1 por classe P1..P4).

Uso:
    python intervencoes_modelo.py
"""
from __future__ import annotations

import copy
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic as ort_quantize_dynamic
import torch
import torch.nn as nn
from torch.ao import quantization as tq

from coleta import ficha_ambiente, salvar_amostras, salvar_predicoes
from tartaruga import (
    Bancada,
    CONTRATO,
    PRIORIDADES,
    avaliar_contrato,
    custo_mensal,
    destilar,
    f1_macro,
    f1_por_classe,
    medir,
    podar,
    podar_estruturado,
    preprocess_rapido,
    prever,
    replicas_para,
    resumo,
    sessao_onnx,
    tamanho_mb,
    treinar,
    veredito_qualidade,
)

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
DIR_ARTEFATOS = os.path.join(DIR_ATUAL, "artefatos")
CACHE_MODELO = os.path.join(DIR_ATUAL, "modelo.pt")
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


def comparar_intercalado(variantes, rodadas=5, n_por_rodada=40, aquecimento=5, entradas=None):
    """Mede lista de (nome, fn) intercalando as rodadas."""
    acumulado = {nome: [] for nome, _ in variantes}
    for _ in range(rodadas):
        for nome, fn in variantes:
            am = medir(fn, n=n_por_rodada, aquecimento=aquecimento, entradas=entradas)
            acumulado[nome].extend(am)
    return acumulado


def medir_memoria_isolada(modo, caminho, threads=THREADS_ALVO, hidden=2560):
    """Mede RSS e pico de memória em um processo limpo."""
    worker = os.path.join(DIR_ATUAL, "medir_memoria_worker.py")
    proc = subprocess.run(
        [sys.executable, worker, modo, caminho, str(threads), str(hidden)],
        capture_output=True, text=True, check=True, cwd=DIR_ATUAL
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def logits_torch(modelo, X, lote=256):
    modelo.eval()
    with torch.no_grad():
        return torch.cat([modelo(X[i:i + lote]) for i in range(0, len(X), lote)]).numpy()


def logits_onnx(sess, X_np, lote=256):
    partes = []
    for i in range(0, len(X_np), lote):
        partes.append(sess.run(None, {"entrada": X_np[i:i + lote]})[0])
    return np.concatenate(partes, axis=0)


def exportar_modelo_onnx(modelo, x_exemplo, caminho):
    modelo.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            modelo, x_exemplo, caminho,
            input_names=["entrada"], output_names=["logits"],
            dynamic_axes={"entrada": {0: "lote"}, "logits": {0: "lote"}},
            opset_version=17, dynamo=False,
        )
    m_onnx = onnx.load(caminho)
    onnx.checker.check_model(m_onnx)
    return {
        "ir_version": int(m_onnx.ir_version),
        "opset": int(m_onnx.opset_import[0].version),
        "n_nos": len(m_onnx.graph.node),
        "ops": [n.op_type for n in m_onnx.graph.node],
    }


def main():
    os.makedirs(DIR_ARTEFATOS, exist_ok=True)

    # Configura threads para simular máquina alvo modesta (2 vCPU)
    torch.set_num_threads(THREADS_ALVO)
    torch.set_num_interop_threads(1)

    resultados = {"threads_alvo": THREADS_ALVO}

    print("=" * 76)
    print("1. FICHA DE AMBIENTE (CONFIGURADO PARA ALVO DE 2 vCPU)")
    print("=" * 76)
    ficha = ficha_ambiente(
        mostrar=True,
        extras={
            "onde": "máquina própria (limitada a 2 threads para simular alvo 2 vCPU / 4 GB)",
            "threads_ort": THREADS_ALVO,
            "ort_allow_spinning": 0,
        },
    )
    resultados["ambiente"] = ficha

    print("\n" + "=" * 76)
    print("2. CARREGAMENTO DA REFERÊNCIA FIXA DO TRABALHO 01 (FP32)")
    print("=" * 76)
    b = Bancada().preparar(cache=CACHE_MODELO)
    Xv, yv = b.verificacao()
    Xv_np = Xv.numpy().astype(np.float32)
    x_ex_torch = b.x_exemplo
    x_ex_np = x_ex_torch.numpy().astype(np.float32)

    # Baseline fim a fim do Trabalho 01 re-medido em 2 threads
    print("\nBaseline Trabalho 01 re-medido com 2 threads (n=200, aquecimento=20):")
    am_base_rep = medir(lambda: b.responder_baseline(b.exemplo), n=200, aquecimento=20)
    am_base_var = medir(b.responder_baseline, n=200, aquecimento=20, entradas=b.textos_teste)
    resumo("baseline T1 (2 thr, repetido)", am_base_rep)
    resumo("baseline T1 (2 thr, variado)", am_base_var)
    resultados["ponto_de_partida_2thr"] = {
        "baseline_repetido": estatisticas(am_base_rep),
        "baseline_variado": estatisticas(am_base_var),
    }

    # Referência fixa de qualidade (n=4.000)
    logits_ref = logits_torch(b.modelo, Xv)
    pred_ref = logits_ref.argmax(axis=1)
    f1_ref = f1_macro(yv, pred_ref)
    f1_ref_cls = f1_por_classe(yv, pred_ref)
    print(f"\nReferência FP32 na verificação (n={len(yv)}): macro-F1 = {f1_ref:.4f}")
    for c, v in enumerate(f1_ref_cls):
        print(f"  {PRIORIDADES[c]}: {v:.4f}")

    resultados["referencia_qualidade"] = {
        "n_verificacao": int(len(yv)),
        "f1_macro": f1_ref,
        "f1_por_classe": {PRIORIDADES[i]: float(v) for i, v in enumerate(f1_ref_cls)},
    }

    print("\n" + "=" * 76)
    print("3. COMPRESSÃO E CONVERSÃO PARA ONNX")
    print("=" * 76)

    # 3.1 PyTorch INT8 dinâmico
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_pt_int8 = tq.quantize_dynamic(copy.deepcopy(b.modelo), {nn.Linear}, dtype=torch.qint8)
    tempo_pt_int8 = time.perf_counter() - t0
    arq_pt_int8 = os.path.join(DIR_ARTEFATOS, "tartaruga_pt_int8.pt")
    torch.save(m_pt_int8.state_dict(), arq_pt_int8)
    print(f"[OK] PyTorch INT8 dinâmico gerado em {tempo_pt_int8:.2f} s ({os.path.getsize(arq_pt_int8)/1e6:.2f} MB)")

    # 3.2 Pruning não estruturado 50% (também usado para Hipótese da IA)
    m_poda_ne50 = podar(b.modelo, 0.5)
    arq_poda_ne50 = os.path.join(DIR_ARTEFATOS, "tartaruga_poda_nao_est_50.pt")
    torch.save(m_poda_ne50.state_dict(), arq_poda_ne50)
    tam_poda_ne50_zlib = tamanho_mb(m_poda_ne50, comprimido=True)
    print(f"[OK] Pruning não estruturado 50%: disco={os.path.getsize(arq_poda_ne50)/1e6:.2f} MB "
          f"(zlib={tam_poda_ne50_zlib:.2f} MB)")

    # 3.3 Pruning estruturado 50% + ajuste fino (1 época, lr=1e-4)
    t0 = time.perf_counter()
    m_poda_e50 = podar_estruturado(b.modelo, 0.5)
    # Medir qualidade antes do ajuste fino para registro
    pred_poda_e50_sem_ft = logits_torch(m_poda_e50, Xv).argmax(axis=1)
    f1_poda_e50_sem_ft = f1_macro(yv, pred_poda_e50_sem_ft)
    treinar(m_poda_e50, b.X_treino, b.y_treino, epocas=1, lr=1e-4)
    tempo_poda_e50 = time.perf_counter() - t0
    arq_poda_e50 = os.path.join(DIR_ARTEFATOS, "tartaruga_poda_est_50_ft.pt")
    torch.save(m_poda_e50.state_dict(), arq_poda_e50)
    print(f"[OK] Pruning estruturado 50% + ajuste fino (1 ép) em {tempo_poda_e50:.1f} s "
          f"(F1 antes FT={f1_poda_e50_sem_ft:.4f}, disco={os.path.getsize(arq_poda_e50)/1e6:.2f} MB)")

    # 3.4 Destilação de conhecimento (aluno h=512, 6 épocas, T=4.0, alfa=0.7)
    t0 = time.perf_counter()
    m_dest512 = destilar(b.modelo, b.X_treino, b.y_treino, h=512, epocas=6, temperatura=4.0, alfa=0.7)
    tempo_dest512 = time.perf_counter() - t0
    arq_dest512 = os.path.join(DIR_ARTEFATOS, "tartaruga_destilado_h512.pt")
    torch.save(m_dest512.state_dict(), arq_dest512)
    print(f"[OK] Destilação (aluno h=512) em {tempo_dest512:.1f} s "
          f"(disco={os.path.getsize(arq_dest512)/1e6:.2f} MB)")

    # 3.5 Exportação ONNX FP32 + Quantização dinâmica ONNX INT8
    arq_onnx_fp32 = os.path.join(DIR_ARTEFATOS, "tartaruga_fp32.onnx")
    info_onnx_fp32 = exportar_modelo_onnx(b.modelo, x_ex_torch, arq_onnx_fp32)
    print(f"[OK] ONNX FP32 exportado: {os.path.getsize(arq_onnx_fp32)/1e6:.2f} MB | {info_onnx_fp32}")

    arq_onnx_int8 = os.path.join(DIR_ARTEFATOS, "tartaruga_int8.onnx")
    ort_quantize_dynamic(arq_onnx_fp32, arq_onnx_int8, weight_type=QuantType.QInt8)
    m_onnx_int8 = onnx.load(arq_onnx_int8)
    onnx.checker.check_model(m_onnx_int8)
    print(f"[OK] ONNX INT8 dinâmico (QInt8): {os.path.getsize(arq_onnx_int8)/1e6:.2f} MB | "
          f"nós={len(m_onnx_int8.graph.node)}")

    # 3.6 Combinação: Destilação h=512 -> ONNX FP32 e ONNX INT8
    arq_onnx_dest_fp32 = os.path.join(DIR_ARTEFATOS, "tartaruga_destilado_h512_fp32.onnx")
    info_onnx_dest = exportar_modelo_onnx(m_dest512, x_ex_torch, arq_onnx_dest_fp32)
    print(f"[OK] ONNX Destilado h=512 FP32: {os.path.getsize(arq_onnx_dest_fp32)/1e6:.2f} MB")

    arq_onnx_dest_int8 = os.path.join(DIR_ARTEFATOS, "tartaruga_destilado_h512_int8.onnx")
    ort_quantize_dynamic(arq_onnx_dest_fp32, arq_onnx_dest_int8, weight_type=QuantType.QInt8)
    onnx.checker.check_model(onnx.load(arq_onnx_dest_int8))
    print(f"[OK] ONNX Destilado h=512 INT8: {os.path.getsize(arq_onnx_dest_int8)/1e6:.2f} MB")

    # Sessões ONNX Runtime configuradas para 2 threads e allow_spinning=0
    sess_onnx_fp32 = sessao_onnx(arq_onnx_fp32, threads=THREADS_ALVO)
    sess_onnx_int8 = sessao_onnx(arq_onnx_int8, threads=THREADS_ALVO)
    sess_onnx_dest_fp32 = sessao_onnx(arq_onnx_dest_fp32, threads=THREADS_ALVO)
    sess_onnx_dest_int8 = sessao_onnx(arq_onnx_dest_int8, threads=THREADS_ALVO)

    # Catálogo das variantes
    catalogo = [
        ("pt_fp32_ref", "torch_fp32", CACHE_MODELO, 2560,
         lambda: logits_torch(b.modelo, Xv),
         lambda: b.modelo(x_ex_torch)),
        ("pt_int8_dinamico", "torch_int8", arq_pt_int8, 2560,
         lambda: logits_torch(m_pt_int8, Xv),
         lambda: m_pt_int8(x_ex_torch)),
        ("pt_poda_nao_est_50", "torch_fp32", arq_poda_ne50, 2560,
         lambda: logits_torch(m_poda_ne50, Xv),
         lambda: m_poda_ne50(x_ex_torch)),
        ("pt_poda_est_50_ft", "torch_fp32", arq_poda_e50, 1280,
         lambda: logits_torch(m_poda_e50, Xv),
         lambda: m_poda_e50(x_ex_torch)),
        ("pt_destilado_h512", "torch_fp32", arq_dest512, 512,
         lambda: logits_torch(m_dest512, Xv),
         lambda: m_dest512(x_ex_torch)),
        ("onnx_fp32", "onnx", arq_onnx_fp32, 2560,
         lambda: logits_onnx(sess_onnx_fp32, Xv_np),
         lambda: sess_onnx_fp32.run(None, {"entrada": x_ex_np})[0]),
        ("onnx_int8_dinamico", "onnx", arq_onnx_int8, 2560,
         lambda: logits_onnx(sess_onnx_int8, Xv_np),
         lambda: sess_onnx_int8.run(None, {"entrada": x_ex_np})[0]),
        ("onnx_destilado_h512_fp32", "onnx", arq_onnx_dest_fp32, 512,
         lambda: logits_onnx(sess_onnx_dest_fp32, Xv_np),
         lambda: sess_onnx_dest_fp32.run(None, {"entrada": x_ex_np})[0]),
        ("onnx_destilado_h512_int8", "onnx", arq_onnx_dest_int8, 512,
         lambda: logits_onnx(sess_onnx_dest_int8, Xv_np),
         lambda: sess_onnx_dest_int8.run(None, {"entrada": x_ex_np})[0]),
    ]

    print("\n" + "=" * 76)
    print("4. EQUIVALÊNCIA, QUALIDADE (n=4.000) E MEMÓRIA ISOLADA POR VARIANTE")
    print("=" * 76)

    resultados["variantes"] = {}
    for nome, modo_mem, caminho_arq, hidden, fn_logits, _ in catalogo:
        lg = fn_logits()
        pred = lg.argmax(axis=1)
        alteradas = int(np.sum(pred != pred_ref))
        diff = np.abs(logits_ref - lg)
        max_diff = float(diff.max())
        mean_diff = float(diff.mean())
        allclose_1e5 = bool(np.allclose(logits_ref, lg, atol=1e-5, rtol=1e-4))
        allclose_1e1 = bool(np.allclose(logits_ref, lg, atol=1e-1, rtol=1e-2))

        f1_v = f1_macro(yv, pred)
        f1_cls = f1_por_classe(yv, pred)
        ver = veredito_qualidade(yv, pred_ref, pred, orcamento_pp=1.0, nome=nome, imprimir=True)

        disco_mb = os.path.getsize(caminho_arq) / 1e6
        mem = medir_memoria_isolada(modo_mem, caminho_arq, threads=THREADS_ALVO, hidden=hidden)
        print(f"  disco={disco_mb:.2f} MB · RSS={mem['rss_mb']:.1f} MB · pico={mem['pico_mb']:.1f} MB · "
              f"alteradas={alteradas}/{len(yv)} · max_diff={max_diff:.2e} · "
              f"allclose(1e-5)={allclose_1e5}\n")

        if nome != "pt_fp32_ref":
            salvar_predicoes(
                os.path.join(DIR_ARTEFATOS, f"predicoes_{nome}.csv"),
                yv, pred_ref, pred
            )

        resultados["variantes"][nome] = {
            "caminho": os.path.basename(caminho_arq),
            "disco_mb": disco_mb,
            "memoria": mem,
            "equivalencia": {
                "max_abs_diff": max_diff,
                "mean_abs_diff": mean_diff,
                "allclose_atol_1e5": allclose_1e5,
                "allclose_atol_1e1": allclose_1e1,
                "predicoes_alteradas": alteradas,
                "pct_alteradas": alteradas / len(yv) * 100.0,
            },
            "qualidade": {
                "f1_macro": f1_v,
                "f1_por_classe": {PRIORIDADES[i]: float(v) for i, v in enumerate(f1_cls)},
                "veredito": ver,
            },
        }

    # Extras informativos
    resultados["extras"] = {
        "poda_nao_est_50_zlib_mb": tam_poda_ne50_zlib,
        "poda_est_50_f1_antes_ft": f1_poda_e50_sem_ft,
        "onnx_fp32_info": info_onnx_fp32,
        "onnx_destilado_info": info_onnx_dest,
    }

    print("\n" + "=" * 76)
    print("5. GANHO MEDIDO — INTERCALADO SÓ MODELO (n=200, aquec=25, threads=2)")
    print("=" * 76)
    b.modelo.eval()
    m_pt_int8.eval()
    m_poda_ne50.eval()
    m_poda_e50.eval()
    m_dest512.eval()

    def _wrap_torch(m):
        def _f():
            with torch.no_grad():
                return m(x_ex_torch)
        return _f

    variantes_lat = [
        ("pt_fp32_ref", _wrap_torch(b.modelo)),
        ("pt_int8_dinamico", _wrap_torch(m_pt_int8)),
        ("pt_poda_nao_est_50", _wrap_torch(m_poda_ne50)),
        ("pt_poda_est_50_ft", _wrap_torch(m_poda_e50)),
        ("pt_destilado_h512", _wrap_torch(m_dest512)),
        ("onnx_fp32", lambda: sess_onnx_fp32.run(None, {"entrada": x_ex_np})[0]),
        ("onnx_int8_dinamico", lambda: sess_onnx_int8.run(None, {"entrada": x_ex_np})[0]),
        ("onnx_destilado_h512_fp32", lambda: sess_onnx_dest_fp32.run(None, {"entrada": x_ex_np})[0]),
        ("onnx_destilado_h512_int8", lambda: sess_onnx_dest_int8.run(None, {"entrada": x_ex_np})[0]),
    ]

    am_modelos = comparar_intercalado(variantes_lat, rodadas=5, n_por_rodada=40, aquecimento=5)
    for nome, _ in variantes_lat:
        resumo(nome, am_modelos[nome])
        resultados["variantes"][nome]["latencia_modelo_2thr"] = estatisticas(am_modelos[nome])

    csv_modelos = os.path.join(DIR_ATUAL, "amostras_t2_modelos.csv")
    salvar_amostras(csv_modelos, am_modelos)
    print(f"\nAmostras só-modelo salvas em: {csv_modelos}")

    print("\n" + "=" * 76)
    print("6. FIM A FIM COM PREPROCESS_RAPIDO (chamados variados, n=200, threads=2)")
    print("=" * 76)
    # Aquece cache de n-gramas do preprocess_rapido antes da medição
    for t in b.textos_teste[:50]:
        preprocess_rapido(t)

    def _e2e_torch(m):
        def _f(txt):
            v = preprocess_rapido(txt)
            x = torch.from_numpy(v).unsqueeze(0)
            with torch.no_grad():
                return int(m(x).argmax(1).item())
        return _f

    def _e2e_onnx(sess):
        def _f(txt):
            v = preprocess_rapido(txt).reshape(1, -1)
            return int(sess.run(None, {"entrada": v})[0].argmax(1)[0])
        return _f

    variantes_e2e = [
        ("e2e_pt_fp32_rapido", _e2e_torch(b.modelo)),
        ("e2e_onnx_fp32_rapido", _e2e_onnx(sess_onnx_fp32)),
        ("e2e_onnx_int8_rapido", _e2e_onnx(sess_onnx_int8)),
        ("e2e_onnx_dest_fp32_rapido", _e2e_onnx(sess_onnx_dest_fp32)),
        ("e2e_onnx_dest_int8_rapido", _e2e_onnx(sess_onnx_dest_int8)),
    ]
    am_e2e = comparar_intercalado(
        variantes_e2e, rodadas=5, n_por_rodada=40, aquecimento=5, entradas=b.textos_teste
    )
    resultados["fim_a_fim_rapido_2thr"] = {}
    for nome, _ in variantes_e2e:
        resumo(nome, am_e2e[nome])
        st = estatisticas(am_e2e[nome])
        resultados["fim_a_fim_rapido_2thr"][nome] = {
            **st,
            "replicas_pico": replicas_para(st["throughput_req_s"]),
            "custo_mensal_usd": custo_mensal(st["throughput_req_s"]),
        }

    csv_e2e = os.path.join(DIR_ATUAL, "amostras_t2_fim_a_fim.csv")
    salvar_amostras(csv_e2e, {
        "baseline_t1_2thr_repetido": am_base_rep,
        "baseline_t1_2thr_variado": am_base_var,
        **am_e2e,
    })
    print(f"Amostras fim a fim salvas em: {csv_e2e}")

    caminho_json = os.path.join(DIR_ATUAL, "resultados_t2.json")
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"Resultados estruturados salvos em: {caminho_json}")


if __name__ == "__main__":
    main()
