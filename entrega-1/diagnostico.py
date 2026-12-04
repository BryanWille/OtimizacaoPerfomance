# -*- coding: utf-8 -*-
"""
Trabalho 01 - Diagnóstico de Performance (Sistema Tartaruga)
============================================================
Script reprodutível para coletar:
  1. Ficha completa de ambiente e uso de memória do processo;
  2. Baseline de latência (chamado repetido e chamados variados, n=200),
     throughput (1 réplica = 1000 / p50), qualidade (macro-F1 e F1 por classe
     no teste e na verificação) e tamanho do artefato em disco;
  3. Profiling determinístico (cProfile / pstats) e medição de overhead do cProfile;
  4. Decomposição por componente (cronômetro intercalado) e teto de Amdahl;
  5. Verificação por segundo método: ablação/simulação (mock de pré-processamento
     e mock do modelo) + decomposição interna das subetapas do preprocess_lento;
  6. Teste experimental de hipóteses de IA (medição com timeit vs p50/p95 e
     diagnóstico do gargalo previsto pela IA vs medido).

Uso:
    python diagnostico.py
"""
from __future__ import annotations

import cProfile
import io
import json
import os
import pstats
import re
import statistics
import time
import timeit
import hashlib

import numpy as np
import torch

from coleta import ficha_ambiente, memoria_processo_mb, salvar_amostras
from tartaruga import (
    Bancada,
    CONTRATO,
    DEMANDA_PICO_REQ_S,
    HASH_DIM,
    PRIORIDADES,
    STOPWORDS,
    avaliar_contrato,
    custo_mensal,
    custo_por_1k,
    f1_macro,
    f1_por_classe,
    medir,
    preprocess_lento,
    prever,
    replicas_para,
    resumo,
    tamanho_mb,
)

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
CACHE_MODELO = os.path.join(DIR_ATUAL, "modelo.pt")


def comparar_intercalado(variantes, rodadas=5, n_por_rodada=40, aquecimento=4):
    """Mede variantes de forma intercalada (A, B, C, ..., A, B, C, ...).

    Evita que variações térmicas ou de carga do SO afetem apenas uma variante.
    """
    acumulado = {nome: [] for nome, _ in variantes}
    for _ in range(rodadas):
        for nome, fn in variantes:
            amostras = medir(fn, n=n_por_rodada, aquecimento=aquecimento)
            acumulado[nome].extend(amostras)
    return acumulado


def estatisticas(amostras):
    """Calcula estatísticas completas de uma lista de latências (ms)."""
    p50 = float(statistics.median(amostras))
    media = float(statistics.mean(amostras))
    dp = float(statistics.pstdev(amostras))
    cv = (dp / media * 100.0) if media > 0 else 0.0
    p95, p99 = (float(v) for v in np.percentile(amostras, [95, 99]))
    return {
        "n": len(amostras),
        "media_ms": media,
        "dp_ms": dp,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "min_ms": float(min(amostras)),
        "max_ms": float(max(amostras)),
        "cv_pct": cv,
        "throughput_req_s": 1000.0 / p50 if p50 > 0 else float("inf"),
    }


def decompor_preprocess_lento(texto):
    """Mede cada subetapa interna do preprocess_lento sem alterar sua lógica."""
    t0 = time.perf_counter()
    t = texto.lower()
    t = re.compile(r"[^a-z0-9 ]").sub(" ", t)
    t = re.compile(r"\s+").sub(" ", t).strip()
    t1 = time.perf_counter()

    filtradas = []
    for p in t.split(" "):
        if p not in STOPWORDS:
            filtradas.append(p)
    t2 = time.perf_counter()

    limpo = ""
    for p in filtradas:
        limpo = limpo + p + " "
    limpo = limpo.strip()
    t3 = time.perf_counter()

    vet = [0.0] * HASH_DIM
    for n in (3, 4, 5):
        for i in range(len(limpo) - n + 1):
            gram = limpo[i:i + n]
            h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
            vet[h % HASH_DIM] += 1.0
    t4 = time.perf_counter()

    norma = sum(v * v for v in vet) ** 0.5
    if norma > 0:
        vet = [v / norma for v in vet]
    t5 = time.perf_counter()

    return {
        "regex_e_lower_ms": (t1 - t0) * 1000.0,
        "stopwords_lista_ms": (t2 - t1) * 1000.0,
        "concatenacao_str_ms": (t3 - t2) * 1000.0,
        "ngramas_md5_ms": (t4 - t3) * 1000.0,
        "norma_l2_python_ms": (t5 - t4) * 1000.0,
        "total_ms": (t5 - t0) * 1000.0,
    }


def main():
    resultados = {}

    print("=" * 72)
    print("1. FICHA DE AMBIENTE")
    print("=" * 72)
    ficha = ficha_ambiente(mostrar=True, extras={"onde": "máquina própria"})
    resultados["ambiente"] = ficha

    print("\n" + "=" * 72)
    print("2. PREPARAÇÃO DA BANCADA TARTARUGA")
    print("=" * 72)
    b = Bancada().preparar(cache=CACHE_MODELO)
    mem_apos_preparo = memoria_processo_mb()
    print(f"Memória do processo após preparo: RSS={mem_apos_preparo['rss_mb']:.1f} MB, "
          f"Pico={mem_apos_preparo['pico_mb']:.1f} MB")
    resultados["memoria_processo"] = mem_apos_preparo

    # Estatísticas dos textos
    comprimentos_teste = [len(t) for t in b.textos_teste]
    resultados["dados"] = {
        "n_treino": len(b.X_treino),
        "n_teste": len(b.X_teste),
        "len_exemplo": len(b.exemplo),
        "len_teste_media": float(np.mean(comprimentos_teste)),
        "len_teste_p50": float(np.median(comprimentos_teste)),
        "len_teste_p95": float(np.percentile(comprimentos_teste, 95)),
        "len_teste_min": int(min(comprimentos_teste)),
        "len_teste_max": int(max(comprimentos_teste)),
    }

    # Qualidade e artefato baseline
    pred_teste = prever(b.modelo, b.X_teste)
    f1_teste = f1_macro(b.y_teste.numpy(), pred_teste)
    f1_teste_classes = f1_por_classe(b.y_teste.numpy(), pred_teste)

    X_verif, y_verif = b.verificacao()
    pred_verif = prever(b.modelo, X_verif)
    f1_verif = f1_macro(y_verif, pred_verif)
    f1_verif_classes = f1_por_classe(y_verif, pred_verif)

    tam_mb = tamanho_mb(b.modelo, comprimido=False)
    tam_comp_mb = tamanho_mb(b.modelo, comprimido=True)
    n_params = sum(p.numel() for p in b.modelo.parameters())

    print(f"\nQualidade baseline (teste, n={len(b.X_teste)}): macro-F1 = {f1_teste:.4f}")
    for c, v in enumerate(f1_teste_classes):
        print(f"  {PRIORIDADES[c]}: F1 = {v:.4f}")
    print(f"Qualidade baseline (verificação, n={len(y_verif)}): macro-F1 = {f1_verif:.4f}")
    for c, v in enumerate(f1_verif_classes):
        print(f"  {PRIORIDADES[c]}: F1 = {v:.4f}")
    print(f"Artefato em disco (state_dict fp32): {tam_mb:.2f} MB "
          f"(comprimido zlib: {tam_comp_mb:.2f} MB, {n_params / 1e6:.2f}M parâmetros)")

    resultados["qualidade_e_artefato"] = {
        "n_parametros": n_params,
        "artefato_mb": tam_mb,
        "artefato_comprimido_mb": tam_comp_mb,
        "f1_macro_teste": f1_teste,
        "f1_por_classe_teste": {PRIORIDADES[i]: float(v) for i, v in enumerate(f1_teste_classes)},
        "f1_macro_verificacao": f1_verif,
        "f1_por_classe_verificacao": {PRIORIDADES[i]: float(v) for i, v in enumerate(f1_verif_classes)},
        "n_verificacao": int(len(y_verif)),
    }

    print("\n" + "=" * 72)
    print("3. BASELINE (n=200, aquecimento=20)")
    print("=" * 72)
    n_base = 200
    aquec_base = 20

    am_rep = medir(lambda: b.responder_baseline(b.exemplo), n=n_base, aquecimento=aquec_base)
    am_var = medir(b.responder_baseline, n=n_base, aquecimento=aquec_base, entradas=b.textos_teste)

    st_rep = estatisticas(am_rep)
    st_var = estatisticas(am_var)

    resumo("baseline (repetido: b.exemplo)", am_rep)
    print(f"  throughput (1 réplica): {st_rep['throughput_req_s']:.2f} req/s · "
          f"réplicas pico (400 req/s): {replicas_para(st_rep['throughput_req_s'])} · "
          f"custo mensal: US$ {custo_mensal(st_rep['throughput_req_s']):,.2f}")

    resumo("baseline (variado: textos_teste)", am_var)
    print(f"  throughput (1 réplica): {st_var['throughput_req_s']:.2f} req/s · "
          f"réplicas pico (400 req/s): {replicas_para(st_var['throughput_req_s'])} · "
          f"custo mensal: US$ {custo_mensal(st_var['throughput_req_s']):,.2f}")

    print("\nAvaliação contra o contrato (chamados variados):")
    atende_var = avaliar_contrato(
        p95_ms=st_var["p95_ms"],
        throughput=st_var["throughput_req_s"],
        artefato_mb=tam_mb,
        queda_f1_pp=0.0,
    )

    print("\nAvaliação contra o contrato (chamado repetido b.exemplo):")
    atende_rep = avaliar_contrato(
        p95_ms=st_rep["p95_ms"],
        throughput=st_rep["throughput_req_s"],
        artefato_mb=tam_mb,
        queda_f1_pp=0.0,
    )

    resultados["baseline"] = {
        "n": n_base,
        "aquecimento": aquec_base,
        "repetido": {
            **st_rep,
            "replicas_pico": replicas_para(st_rep["throughput_req_s"]),
            "custo_mensal_usd": custo_mensal(st_rep["throughput_req_s"]),
            "custo_por_1k_usd": custo_por_1k(st_rep["throughput_req_s"]),
            "atende_contrato": atende_rep,
        },
        "variado": {
            **st_var,
            "replicas_pico": replicas_para(st_var["throughput_req_s"]),
            "custo_mensal_usd": custo_mensal(st_var["throughput_req_s"]),
            "custo_por_1k_usd": custo_por_1k(st_var["throughput_req_s"]),
            "atende_contrato": atende_var,
        },
    }

    caminho_csv_base = os.path.join(DIR_ATUAL, "amostras_baseline.csv")
    salvar_amostras(caminho_csv_base, {
        "baseline_repetido": am_rep,
        "baseline_variado": am_var,
    })
    print(f"\nAmostras brutas do baseline salvas em: {caminho_csv_base}")

    print("\n" + "=" * 72)
    print("4. PROFILING POR COMPONENTE (CRONÔMETRO INTERCALADO) E TETO DE AMDAHL")
    print("=" * 72)
    vet_ex = preprocess_lento(b.exemplo)
    x_ex = torch.tensor([vet_ex], dtype=torch.float32)
    b.modelo.train()
    logits_ex = b.modelo(x_ex)

    def _so_modelo_train():
        b.modelo.train()
        return b.modelo(x_ex)

    def _so_modelo_eval():
        b.modelo.eval()
        with torch.no_grad():
            return b.modelo(x_ex)

    variantes_comp = [
        ("servico_fim_a_fim", lambda: b.responder_baseline(b.exemplo)),
        ("preprocess_lento", lambda: preprocess_lento(b.exemplo)),
        ("conversao_tensor", lambda: torch.tensor([vet_ex], dtype=torch.float32)),
        ("modelo_train_forward", _so_modelo_train),
        ("pos_processamento_argmax", lambda: int(logits_ex.argmax(1).item())),
        ("modelo_eval_no_grad", _so_modelo_eval),
    ]
    am_comp = comparar_intercalado(variantes_comp, rodadas=5, n_por_rodada=40, aquecimento=4)
    st_comp = {k: estatisticas(v) for k, v in am_comp.items()}

    p50_total = st_comp["servico_fim_a_fim"]["p50_ms"]
    componentes_principais = [
        "preprocess_lento",
        "conversao_tensor",
        "modelo_train_forward",
        "pos_processamento_argmax",
    ]
    tabela_amdahl = []
    soma_p50 = 0.0
    print(f"{'Componente':<28} {'p50 (ms)':>10} {'CV (%)':>8} {'Fração p':>10} {'Teto 1/(1-p)':>14}")
    print("-" * 74)
    for nome in componentes_principais:
        t_ms = st_comp[nome]["p50_ms"]
        soma_p50 += t_ms
        p = min(t_ms / p50_total, 0.9999)
        teto = 1.0 / (1.0 - p)
        tabela_amdahl.append({
            "componente": nome,
            "p50_ms": t_ms,
            "p95_ms": st_comp[nome]["p95_ms"],
            "cv_pct": st_comp[nome]["cv_pct"],
            "fracao_p": p,
            "teto_amdahl": teto,
        })
        print(f"{nome:<28} {t_ms:10.3f} {st_comp[nome]['cv_pct']:8.1f} {p:10.4f} {teto:13.2f}x")
    print("-" * 74)
    print(f"{'Soma dos componentes':<28} {soma_p50:10.3f}")
    print(f"{'Serviço fim a fim (medido)':<28} {p50_total:10.3f} (diferença: {p50_total - soma_p50:+.3f} ms)")
    print(f"Comparação modelo: train()={st_comp['modelo_train_forward']['p50_ms']:.3f} ms vs "
          f"eval()+no_grad()={st_comp['modelo_eval_no_grad']['p50_ms']:.3f} ms")

    resultados["profiling_componentes"] = {
        "total_fim_a_fim_p50_ms": p50_total,
        "soma_componentes_p50_ms": soma_p50,
        "componentes": tabela_amdahl,
        "modelo_eval_no_grad_p50_ms": st_comp["modelo_eval_no_grad"]["p50_ms"],
    }

    print("\n" + "=" * 72)
    print("5. PROFILING DETERMINÍSTICO (cProfile / pstats) E OVERHEAD DO PROFILER")
    print("=" * 72)
    # Aquecimento antes de perfilar
    for _ in range(10):
        b.responder_baseline(b.exemplo)

    n_prof = 50
    perfil = cProfile.Profile()
    perfil.enable()
    for _ in range(n_prof):
        b.responder_baseline(b.exemplo)
    perfil.disable()

    buf_tot = io.StringIO()
    pstats.Stats(perfil, stream=buf_tot).sort_stats("tottime").print_stats(12)
    txt_tottime = buf_tot.getvalue()
    print("--- Top 12 por tottime ---")
    print(txt_tottime)

    buf_cum = io.StringIO()
    pstats.Stats(perfil, stream=buf_cum).sort_stats("cumtime").print_stats(10)
    txt_cumtime = buf_cum.getvalue()
    print("--- Top 10 por cumtime ---")
    print(txt_cumtime)

    # Extrai frações do cProfile
    st_prof = pstats.Stats(perfil)
    total_tt = st_prof.total_tt
    funcoes_cprofile = []
    for (arquivo, linha, func), (cc, nc, tt, ct, _) in st_prof.stats.items():
        funcoes_cprofile.append({
            "funcao": func,
            "arquivo": os.path.basename(arquivo),
            "chamadas": nc,
            "tottime_s": tt,
            "cumtime_s": ct,
            "tottime_ms_por_req": tt / n_prof * 1000.0,
            "cumtime_ms_por_req": ct / n_prof * 1000.0,
            "fracao_tottime": tt / total_tt if total_tt > 0 else 0.0,
            "fracao_cumtime": ct / total_tt if total_tt > 0 else 0.0,
        })
    funcoes_cprofile.sort(key=lambda d: d["tottime_s"], reverse=True)

    # Medição do overhead do próprio cProfile
    def _sob_cprofile():
        pr = cProfile.Profile()
        pr.enable()
        b.responder_baseline(b.exemplo)
        pr.disable()

    am_ovh = comparar_intercalado([
        ("sem_cprofile", lambda: b.responder_baseline(b.exemplo)),
        ("com_cprofile", _sob_cprofile),
    ], rodadas=4, n_por_rodada=15, aquecimento=3)
    st_sem_cp = estatisticas(am_ovh["sem_cprofile"])
    st_com_cp = estatisticas(am_ovh["com_cprofile"])
    fator_ovh = st_com_cp["p50_ms"] / st_sem_cp["p50_ms"]
    print(f"Overhead do cProfile: sem={st_sem_cp['p50_ms']:.2f} ms vs com={st_com_cp['p50_ms']:.2f} ms "
          f"({fator_ovh:.2f}x mais lento sob profiler)")

    resultados["cprofile"] = {
        "n_chamadas_perfiladas": n_prof,
        "total_tt_s": total_tt,
        "ms_por_req_sob_cprofile": total_tt / n_prof * 1000.0,
        "top_tottime": funcoes_cprofile[:10],
        "overhead_sem_cprofile_p50_ms": st_sem_cp["p50_ms"],
        "overhead_com_cprofile_p50_ms": st_com_cp["p50_ms"],
        "overhead_fator": fator_ovh,
    }

    print("\n" + "=" * 72)
    print("6. VERIFICAÇÃO POR SEGUNDO MÉTODO: ABLAÇÃO (MOCK) + SUBETAPAS INTERNAS")
    print("=" * 72)
    def _mock_sem_preprocess():
        x = torch.tensor([vet_ex], dtype=torch.float32)
        b.modelo.train()
        logits = b.modelo(x)
        return int(logits.argmax(1).item())

    def _mock_sem_modelo():
        vet = preprocess_lento(b.exemplo)
        _ = torch.tensor([vet], dtype=torch.float32)
        return int(logits_ex.argmax(1).item())

    am_abl = comparar_intercalado([
        ("baseline_completo", lambda: b.responder_baseline(b.exemplo)),
        ("ablacao_sem_preprocess", _mock_sem_preprocess),
        ("ablacao_sem_modelo", _mock_sem_modelo),
    ], rodadas=5, n_por_rodada=40, aquecimento=4)

    st_abl_full = estatisticas(am_abl["baseline_completo"])
    st_abl_no_pre = estatisticas(am_abl["ablacao_sem_preprocess"])
    st_abl_no_mod = estatisticas(am_abl["ablacao_sem_modelo"])

    speedup_sem_pre = st_abl_full["p50_ms"] / st_abl_no_pre["p50_ms"]
    speedup_sem_mod = st_abl_full["p50_ms"] / st_abl_no_mod["p50_ms"]
    frac_implied_pre = 1.0 - (st_abl_no_pre["p50_ms"] / st_abl_full["p50_ms"])
    frac_implied_mod = 1.0 - (st_abl_no_mod["p50_ms"] / st_abl_full["p50_ms"])

    print(f"Baseline completo:             p50={st_abl_full['p50_ms']:.3f} ms  p95={st_abl_full['p95_ms']:.3f} ms  CV={st_abl_full['cv_pct']:.1f}%")
    print(f"Ablação sem pré-processamento: p50={st_abl_no_pre['p50_ms']:.3f} ms  p95={st_abl_no_pre['p95_ms']:.3f} ms  CV={st_abl_no_pre['cv_pct']:.1f}%  "
          f"(ganho real: {speedup_sem_pre:.2f}x · fração implícita: {frac_implied_pre*100:.1f}%)")
    print(f"Ablação sem modelo MLP:        p50={st_abl_no_mod['p50_ms']:.3f} ms  p95={st_abl_no_mod['p95_ms']:.3f} ms  CV={st_abl_no_mod['cv_pct']:.1f}%  "
          f"(ganho real: {speedup_sem_mod:.2f}x · fração implícita: {frac_implied_mod*100:.1f}%)")

    # Decomposição interna do preprocess_lento sem cProfile
    for _ in range(10):
        decompor_preprocess_lento(b.exemplo)
    sub_amostras = [decompor_preprocess_lento(b.exemplo) for _ in range(100)]
    chaves_sub = ["regex_e_lower_ms", "stopwords_lista_ms", "concatenacao_str_ms",
                  "ngramas_md5_ms", "norma_l2_python_ms", "total_ms"]
    sub_resumo = {}
    tot_sub_p50 = float(statistics.median([d["total_ms"] for d in sub_amostras]))
    print("\nSubetapas internas de preprocess_lento (n=100, sem cProfile):")
    for ch in chaves_sub:
        vals = [d[ch] for d in sub_amostras]
        med = float(statistics.median(vals))
        frac = med / tot_sub_p50 if tot_sub_p50 > 0 else 0.0
        sub_resumo[ch] = {"p50_ms": med, "fracao_do_preprocess": frac}
        print(f"  {ch:<22} p50={med:8.3f} ms ({frac*100:5.1f}% do preprocess)")

    resultados["verificacao_segundo_metodo"] = {
        "ablacao": {
            "baseline_completo": st_abl_full,
            "sem_preprocess": st_abl_no_pre,
            "sem_modelo": st_abl_no_mod,
            "ganho_real_sem_preprocess": speedup_sem_pre,
            "ganho_real_sem_modelo": speedup_sem_mod,
            "fracao_implicita_preprocess": frac_implied_pre,
            "fracao_implicita_modelo": frac_implied_mod,
        },
        "subetapas_preprocess_lento": sub_resumo,
    }

    print("\n" + "=" * 72)
    print("7. TESTE DA HIPÓTESE DA IA")
    print("=" * 72)
    # Hipótese A: timeit.timeit(fn, number=100) / 100 para medir latência
    # Testado tanto com chamado repetido quanto com chamados variados
    t_timeit_rep_ms = timeit.timeit(lambda: b.responder_baseline(b.exemplo), number=100) / 100.0 * 1000.0
    idx_var = [0]
    def _prox_variado():
        txt = b.textos_teste[idx_var[0] % len(b.textos_teste)]
        idx_var[0] += 1
        return b.responder_baseline(txt)
    t_timeit_var_ms = timeit.timeit(_prox_variado, number=100) / 100.0 * 1000.0

    diff_rep_p50 = (t_timeit_rep_ms - st_rep["p50_ms"]) / st_rep["p50_ms"] * 100.0
    diff_rep_p95 = (t_timeit_rep_ms - st_rep["p95_ms"]) / st_rep["p95_ms"] * 100.0
    diff_var_p50 = (t_timeit_var_ms - st_var["p50_ms"]) / st_var["p50_ms"] * 100.0
    diff_var_p95 = (t_timeit_var_ms - st_var["p95_ms"]) / st_var["p95_ms"] * 100.0

    print(f"timeit (repetido, n=100): {t_timeit_rep_ms:.2f} ms vs p50={st_rep['p50_ms']:.2f} ms ({diff_rep_p50:+.1f}%) e p95={st_rep['p95_ms']:.2f} ms ({diff_rep_p95:+.1f}%)")
    print(f"timeit (variado,  n=100): {t_timeit_var_ms:.2f} ms vs p50={st_var['p50_ms']:.2f} ms ({diff_var_p50:+.1f}%) e p95={st_var['p95_ms']:.2f} ms ({diff_var_p95:+.1f}%)")

    # Hipótese B: IA prevendo que remover .train() (trocar para eval + no_grad)
    # e/ou otimizar o modelo MLP de 23.6M parâmetros resolveria a maior parte da latência
    def _baseline_com_eval():
        vet = preprocess_lento(b.exemplo)
        x = torch.tensor([vet], dtype=torch.float32)
        b.modelo.eval()
        with torch.no_grad():
            logits = b.modelo(x)
        return int(logits.argmax(1).item())

    am_ia = comparar_intercalado([
        ("baseline_train", lambda: b.responder_baseline(b.exemplo)),
        ("baseline_eval_no_grad", _baseline_com_eval),
    ], rodadas=4, n_por_rodada=25, aquecimento=4)
    st_ia_train = estatisticas(am_ia["baseline_train"])
    st_ia_eval = estatisticas(am_ia["baseline_eval_no_grad"])
    reducao_eval_pct = (1.0 - st_ia_eval["p50_ms"] / st_ia_train["p50_ms"]) * 100.0
    print(f"Trocar apenas train() -> eval()+no_grad() fim a fim: "
          f"{st_ia_train['p50_ms']:.2f} ms -> {st_ia_eval['p50_ms']:.2f} ms ({reducao_eval_pct:+.1f}%)")

    resultados["hipotese_ia"] = {
        "timeit_repetido_ms": t_timeit_rep_ms,
        "timeit_variado_ms": t_timeit_var_ms,
        "diff_timeit_rep_vs_p50_pct": diff_rep_p50,
        "diff_timeit_rep_vs_p95_pct": diff_rep_p95,
        "diff_timeit_var_vs_p50_pct": diff_var_p50,
        "diff_timeit_var_vs_p95_pct": diff_var_p95,
        "fim_a_fim_train_p50_ms": st_ia_train["p50_ms"],
        "fim_a_fim_eval_no_grad_p50_ms": st_ia_eval["p50_ms"],
        "reducao_apenas_eval_pct": reducao_eval_pct,
    }

    # Salva CSV adicional com todas as amostras de profiling e ablação
    caminho_csv_prof = os.path.join(DIR_ATUAL, "amostras_profiling_ablacao.csv")
    salvar_amostras(caminho_csv_prof, {
        **am_comp,
        **am_abl,
        "overhead_sem_cprofile": am_ovh["sem_cprofile"],
        "overhead_com_cprofile": am_ovh["com_cprofile"],
        "ia_baseline_train": am_ia["baseline_train"],
        "ia_baseline_eval_no_grad": am_ia["baseline_eval_no_grad"],
    })
    print(f"Amostras de profiling/ablação salvas em: {caminho_csv_prof}")

    caminho_json = os.path.join(DIR_ATUAL, "resultados_diagnostico.json")
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"Resumo estruturado salvo em: {caminho_json}")


if __name__ == "__main__":
    main()
