# -*- coding: utf-8 -*-
"""Gera Relatorio_03_Intervencoes_Sistema.docx no formato do template do Trabalho 03."""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
SAIDA_DOCX = os.path.join(DIR_ATUAL, "Relatorio_03_Intervencoes_Sistema.docx")

COR_PRIMARIA = RGBColor(0x1B, 0x4F, 0x72)
COR_HEADER_HEX = "1B4F72"
COR_ZEBRA_HEX = "F2F6FA"


def _set_cell_bg(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr_cells[i].text = ""
        p = hdr_cells[i].paragraphs[0]
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _set_cell_bg(hdr_cells[i], COR_HEADER_HEX)

    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = ""
            p = cells[c_idx].paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(8.5)
            if r_idx % 2 == 1:
                _set_cell_bg(cells[c_idx], COR_ZEBRA_HEX)
    doc.add_paragraph("")


def _add_h1(doc, text):
    p = doc.add_heading(text, level=1)
    for r in p.runs:
        r.font.color.rgb = COR_PRIMARIA
    return p


def _add_h2(doc, text):
    p = doc.add_heading(text, level=2)
    for r in p.runs:
        r.font.color.rgb = COR_PRIMARIA
    return p


def _add_kv(doc, label, value):
    p = doc.add_paragraph()
    r1 = p.add_run(label)
    r1.bold = True
    p.add_run(value)
    return p


def main():
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.0)

    titulo = doc.add_heading("Relatório 03 - Intervenções de sistema", level=0)
    for r in titulo.runs:
        r.font.color.rgb = COR_PRIMARIA

    _add_table(doc, ["Campo", "Preencher"], [
        ["Grupo (até 3 nomes)", "[Preencher com os nomes dos integrantes]"],
        ["Repositório ou zip", "[Preencher com a URL do repositório ou nome do arquivo .zip]"],
        ["Data", "10/12/2026"],
    ])

    # 0. Síntese
    _add_h1(doc, "0. Síntese para o cliente")
    doc.add_paragraph(
        "Com a demanda de pico multiplicada por 4x (400 -> 1.600 req/s) e o mesmo teto de custo (≤ US$ 150/mês, permitindo "
        "no máximo 2 réplicas de 2 vCPU a US$ 70,08/mês = US$ 140,16/mês), cada réplica precisa sustentar ≥ 800 req/s com "
        "p95 ≤ 4,00 ms."
    )
    doc.add_paragraph(
        "Implementamos um servidor de lote dinâmico (ServidorLoteDinamico, N = 4, T = 1,5 ms) com pré-processamento na "
        "chegada, 8 workers concorrentes e ajuste de threads do ONNX Runtime (2 vs. 1). Sob carga aberta (carga_aberta, "
        "Poisson), a vazão máxima de uma réplica saltou de 392 req/s (baseline T2 sem lote, p95 = 59,86 ms a 400 req/s) "
        "para 705 req/s (+80%), sustentando 599 req/s estáveis (p50 = 10,73 ms, p95 = 24,25 ms) com qualidade 100% "
        "preservada (DENTRO do orçamento, queda máx. +0,05 p.p. no IC 95%). Contudo, mantendo preprocess_rapido em Python "
        "puro (1 processo sob GIL) e timer de 15,6 ms do Windows, o sistema cumpre Artefato (23,64 MB) e Qualidade (+0,05 p.p.), "
        "mas ainda não fecha p95 ≤ 4,00 ms sob carga aberta nem 800 req/s com folga por réplica — exigindo implantação em "
        "Linux com 2 processos worker por réplica ou migração para preprocess_numba."
    )

    # 1. Ponto de partida
    _add_h1(doc, "1. Ponto de partida")
    _add_table(doc, ["Variante do Trabalho 02", "p95 (ms)", "req/s", "Qualidade (pior caso)", "Demanda de pico"], [
        ["preprocess_rapido + tartaruga_int8.onnx (ORT 1.29.0, 2 thr)",
         "4,95 (e2e T2) / 1,77 (modelo B=1)",
         "297 (e2e T2) / 1.323 (modelo B=1)",
         "+0,05 p.p. (IC 95% [-0,15, +0,05], n=4.000) — DENTRO",
         "1.600 req/s (≥ 800 req/s/réplica em 2 réplicas ≤ US$ 150/mês)"],
    ])

    _add_h2(doc, "Ficha de ambiente")
    _add_table(doc, ["Item", "Valor"], [
        ["Onde foi medido (máquina própria ou Colab)", "Máquina própria (desktop local, limitada a 2 threads para simular alvo 2 vCPU / 4 GB)"],
        ["CPU (modelo, núcleos lógicos)", "12th Gen Intel(R) Core(TM) i5-12400F — 6 núcleos físicos, 12 lógicos (2500 MHz base; SIMD: SSE42, AVX, F16C, FMA3, AVX2)"],
        ["Memória RAM", "23,8 GB total (alvo on-premise: 4 GB; ONNX INT8 usa 95,8 MB RSS / 104,6 MB pico)"],
        ["Sistema operacional", "Windows-11-10.0.26300-SP0"],
        ["Python", "3.13.14"],
        ["PyTorch / NumPy / Numba / ONNX Runtime", "PyTorch 2.15.0 / NumPy 2.5.5 / Numba 0.68.1 / ONNX 1.23.2 / ONNX Runtime 1.29.0 / psutil 7.2.2"],
        ["Threads configurados", "threads_torch = 2, threads_interop_torch = 1, threads_ort = 2, ort_allow_spinning = 0"],
    ])

    # 2. Lote e ponto de operação
    _add_h1(doc, "2. Lote e ponto de operação")
    doc.add_paragraph(
        "Curva medida via curva_lote em tartaruga_int8.onnx (2 threads, n = 100 por lote, 10 aquecimentos). "
        "Pré-processamento (preprocess_rapido: p50 = 0,88 ms, p95 = 1,32 ms) acontece na chegada (sobreposto à espera de "
        "formação para os itens 1..B-1; o último item ainda executa o pré-processamento ao chegar). Espera = (B - 1) / λ "
        "com λ = 800 req/s por réplica (2 réplicas = US$ 140/mês); p95 fim a fim = espera + p50_preproc + p95_modelo(B)."
    )
    _add_table(doc, ["Lote", "p50 (ms)", "p95 (ms)", "ms/item", "req/s", "Espera de formação (ms)", "p95 fim a fim", "Cabe?"], [
        ["1", "0,76", "1,77", "0,756", "1.323", "0,00", "2,65", "SIM"],
        ["2", "0,84", "2,05", "0,422", "2.372", "1,25", "4,18 (3,56 a λ=1600)", "NÃO (SIM λ=1600)"],
        ["4", "0,97", "2,28", "0,242", "4.131", "3,75", "6,90", "NÃO"],
        ["8", "2,07", "4,17", "0,259", "3.860", "8,75", "13,79", "NÃO"],
        ["16", "1,75", "3,47", "0,110", "9.120", "18,75", "23,09", "NÃO"],
        ["32", "2,63", "4,82", "0,082", "12.167", "38,75", "44,45", "NÃO"],
        ["64", "5,05", "7,30", "0,079", "12.668", "78,75", "86,93", "NÃO"],
        ["128", "9,14", "12,20", "0,071", "14.009", "158,75", "171,82", "NÃO"],
        ["256", "17,32", "21,15", "0,068", "14.782", "318,75", "340,77", "NÃO"],
    ])
    _add_kv(
        doc,
        "Joelho (definição numérica): ",
        "B = 32 — maior lote em que dobrar B ainda reduz ms/item em ≥ 15%. De B=1 para B=32, ms/item cai 9,2x "
        "(0,756 -> 0,082 ms/item); de B=32 para B=64 cai apenas 3,7% (0,082 -> 0,079 ms/item) enquanto p95 cresce "
        "linearmente (4,82 -> 7,30 ms), marcando a transição memory-bound -> compute-bound."
    )
    _add_kv(
        doc,
        "Ponto de operação e justificativa: ",
        "Analiticamente a λ=800 req/s, B=1 é o único lote estático ≤ 4,00 ms (2,65 ms), mas satura sob carga concorrente "
        "em ~392 req/s. Adotamos lote dinâmico com N = 4 e T = 1,5 ms: T = 1,5 ms limita a espera pelo SLO (em carga baixa) "
        "enquanto N = 4 amortiza a leitura dos 23,64 MB de pesos (0,242 ms/item; 4.131 req/s no modelo) sob carga alta."
    )

    # 3. Intervenção escolhida
    _add_h1(doc, "3. Intervenção escolhida")
    _add_kv(
        doc,
        "Intervenção: ",
        "Servidor de lote dinâmico (ServidorLoteDinamico, N = 4, T = 1,5 ms, 8 workers concorrentes) combinado ao ajuste "
        "de threads do motor ONNX Runtime (intra_op_num_threads = 2 vs. 1), com pré-processamento na chegada."
    )
    _add_kv(
        doc,
        "Efeito medido: ",
        "A vazão máxima sob carga aberta subiu +80% frente ao baseline T2 sem lote (392 -> 705 req/s), reduzindo p95 a "
        "400 req/s em 3,5x (59,86 -> 16,81 ms) e sustentando 599 req/s estáveis (p50 = 10,73 ms, p95 = 24,25 ms). Reduzir "
        "para threads_ort = 1 derrubou o teto para 585 req/s (p95 = 270,50 ms a 600 req/s). No Windows, a granularidade "
        "de ~15,6 ms do Condition.wait elevou o piso de latência em taxas baixas (11,57 ms a 100 req/s -> 8,48 ms a 400 req/s)."
    )
    _add_kv(
        doc,
        "Limite explicado (Little ou Amdahl): ",
        "Pela Lei de Amdahl + GIL, preprocess_rapido (0,88 ms em Python puro segurando o GIL) impõe teto teórico de "
        "1000/0,88 ≈ 1.136 req/s em 1 processo (teto empírico medido: ~705 req/s com overhead de fila/gerador), mesmo "
        "com o modelo em lote 4 suportando 4.131 req/s. Pela Lei de Little (L = λ × W), a 600 req/s (W = 10,73 ms) há "
        "L ≈ 6,4 requisições simultâneas (estável nos 8 workers); a 800 req/s (ρ > 100%) a fila cresce sem limite (p95 = 898 ms)."
    )

    # 4. Medição sob carga
    _add_h1(doc, "4. Medição sob carga")
    _add_kv(
        doc,
        "Gerador (aberto/fechado, taxa ou clientes, onde rodou): ",
        "Malha aberta (carga_aberta de tartaruga.py), chegadas de Poisson, rodando na mesma máquina (ThreadPoolExecutor, "
        "aquecimento = 1,0 s, duração = 5,0 s por taxa, entradas = b.textos_teste). Dados brutos em amostras_t3_carga_aberta.csv."
    )
    _add_table(doc, ["Cenário / Taxa", "n", "p50 (ms)", "p95 (ms)", "p99 (ms)", "CV (%)", "req/s"], [
        ["Baseline sem lote (1w, 2thr) — 100 req/s", "489", "3,24", "6,89", "9,18", "41,4", "98"],
        ["Baseline sem lote (1w, 2thr) — 200 req/s", "981", "4,51", "18,96", "26,11", "81,7", "196"],
        ["Baseline sem lote (1w, 2thr) — 400 req/s", "1.961", "11,69", "59,86", "74,74", "94,1", "392"],
        ["Lote din. N=4, T=1,5ms (8w, 2thr) — 100 req/s", "489", "11,57", "19,74", "21,73", "44,7", "98"],
        ["Lote din. N=4, T=1,5ms (8w, 2thr) — 200 req/s", "981", "9,60", "18,43", "21,22", "47,1", "196"],
        ["Lote din. N=4, T=1,5ms (8w, 2thr) — 400 req/s", "1.961", "8,48", "16,81", "19,92", "45,9", "393"],
        ["Lote din. N=4, T=1,5ms (8w, 2thr) — 600 req/s", "2.992", "10,73", "24,25", "29,02", "50,7", "599"],
        ["Lote din. N=4, T=1,5ms (8w, 2thr) — 800 req/s", "4.078", "503,07", "897,84", "943,47", "43,6", "705"],
        ["Lote din. N=4, T=1,5ms (8w, 1thr) — 600 req/s", "2.992", "161,26", "270,50", "290,44", "33,9", "580"],
    ])
    _add_kv(
        doc,
        "Omissão coordenada: ",
        "Tratada nativamente pelo gerador carga_aberta, que calcula a latência desde o horário agendado de chegada (não "
        "desde o início do atendimento) e monitora o atraso do próprio gerador (atraso_gerador_p99 de 1,5 a 5,3 ms na "
        "configuração de 2 threads, validando que o gargalo medido é do serviço)."
    )
    _add_kv(
        doc,
        "Utilização alvo (folga): ",
        "≤ 70%–75% da capacidade de saturação (705 req/s), ou seja, ~500–530 req/s por processo para manter folga contra "
        "rajadas de Poisson sem explosão de fila."
    )

    # 5. Qualidade preservada
    _add_h1(doc, "5. Qualidade preservada")
    _add_table(doc, ["Comparação (n = 4.000)", "Predições alteradas", "Queda (p.p.) e IC 95%", "Veredito"], [
        ["onnx_int8 (lote=1) vs. onnx_int8 (lote=4)", "6 / 4.000 (0,15%)", "+0,08 [-0,02, +0,20] (McNemar p=0,375)", "DENTRO"],
        ["ref FP32 vs. onnx_int8 (lote=1)", "6 / 4.000 (0,15%)", "-0,10 [-0,23, +0,00] (McNemar p=0,219)", "DENTRO"],
        ["ref FP32 vs. onnx_int8 (lote=4) [final]", "4 / 4.000 (0,10%)", "-0,03 [-0,13, +0,05] (McNemar p=1,000)", "DENTRO"],
    ])
    doc.add_paragraph(
        "As 6 divergências entre lote=1 e lote=4 (max_diff = 0,232) decorrem da quantização dinâmica de ativações "
        "(DynamicQuantizeLinear) calculada sobre o tensor do lote inteiro. A qualidade final (macro-F1 = 0,9125; P1 = 0,9179, "
        "P2 = 0,9026, P3 = 0,9281, P4 = 0,9016) permanece 100% DENTRO do orçamento (sem retreino)."
    )

    # 6. Hipótese sugerida por IA
    _add_h1(doc, "6. Hipótese sugerida por IA")
    _add_kv(doc, "Registrado em (data, ferramenta/modelo): ", "10/12/2026 — Gemini (Google Antigravity).")
    _add_kv(
        doc,
        "Prompt: ",
        "\"Para atender o pico de 1.600 req/s em 2 réplicas de 2 vCPU (800 req/s por réplica) no Tartaruga "
        "(preprocess_rapido + tartaruga_int8.onnx), basta servir com ThreadPoolExecutor(max_workers=8) sem batching e "
        "subir intra_op_num_threads do ONNX Runtime para 4?\""
    )
    _add_kv(
        doc,
        "Resposta (trecho relevante): ",
        "\"Sim. 8 threads no servidor com intra_op_num_threads=4 no ONNX Runtime processam requisições em paralelo e "
        "aceleram a inferência individual, atingindo ~800 req/s por réplica sem a complexidade de lote dinâmico.\""
    )
    _add_table(doc, ["Afirmação mensurável", "Previsão", "Medido (sem lote, 8w, 4thr)", "Veredito"], [
        ["Sustenta 800 req/s por réplica", "~800 req/s estáveis", "Saturou em 598 req/s; a 800 req/s colapsou (p50=1.354 ms, p95=1.962 ms)", "REFUTADA"],
        ["Supera/iguala lote dinâmico a 600 req/s", "p95 menor sem lote", "p95 = 50,81 ms / p99 = 86,15 ms vs. 24,25 / 29,02 ms no lote dinâmico", "REFUTADA"],
        ["4 threads ORT melhora latência sob carga", "Menor fila e latência", "Causou oversubscription e contenção de GIL (atraso gerador p99 até 39,5 ms)", "REFUTADA"],
    ])
    _add_kv(
        doc,
        "Conclusão: ",
        "Refutada. Sem batching, cada chamada lê os 23,64 MB de pesos separadamente e 8×4 threads causam forte "
        "contenção de CPU/GIL, entregando menor vazão (598 vs. 705 req/s) e mais que o dobro de p95/p99 a 600 req/s."
    )

    # 7. Recomendação
    _add_h1(doc, "7. Recomendação")
    _add_table(doc, ["Dimensão", "Alvo (Black Friday 4x)", "Medido (1 processo, Windows)", "Cumpre?"], [
        ["Latência p95 (ms)", "≤ 4,00 ms", "2,65 ms (B=1 analítico) / 16,81–24,25 ms (carga 400–600 req/s)", "NÃO"],
        ["Throughput (req/s)", "≥ 1.600 (≥ 800/réplica em 2 réplicas)", "705 req/s pico (~500 req/s com folga 70% por processo)", "NÃO"],
        ["Qualidade (queda de F1, pior caso do IC)", "≤ 1,00 p.p. (IC 95%, n=4.000)", "+0,05 p.p. (queda -0,03 p.p., McNemar p=1,000)", "SIM"],
        ["Artefato (MB)", "≤ 30,00 MB", "23,64 MB (RAM: 95,8 MB RSS / 104,6 MB pico)", "SIM"],
    ])
    _add_kv(
        doc,
        "Configuração final: ",
        "tartaruga_int8.onnx (23,64 MB) no ONNX Runtime 1.29.0 (intra_op_num_threads=2, inter_op_num_threads=1, "
        "allow_spinning=0) + lote dinâmico (N = 4, T = 1,5 ms) com pré-processamento na chegada. Para cumprir integralmente "
        "1.600 req/s em ≤ US$ 150/mês (2 réplicas de 2 vCPU) e p95 ≤ 4,00 ms em produção, recomenda-se implantar em Linux "
        "(timer sub-milissegundo) com 2 processos worker por réplica (~384 MB RAM total) ou migrar o pré-processamento "
        "para preprocess_numba (com retreino e nova verificação de F1)."
    )
    _add_kv(
        doc,
        "Premissas: ",
        "Instância de 2 vCPU a US$ 0,096/h (US$ 70,08/mês -> máx. 2 réplicas para teto de US$ 150/mês); cache de "
        "memoização aquecido; textos sem acentos; operação com folga ≤ 70%–75% de utilização."
    )
    _add_kv(
        doc,
        "O que ficou de fora e por quê: ",
        "Servidor HTTP multiprocesso em Linux, retreino com preprocess_numba e busca automática com Optuna ficaram de "
        "fora para manter o escopo enxuto e rigorosamente comparável no mesmo ambiente dos Trabalhos 01 e 02, sem alterar "
        "o hash de features."
    )

    doc.save(SAIDA_DOCX)
    print(f"DOCX gerado com sucesso: {SAIDA_DOCX}")


if __name__ == "__main__":
    main()
