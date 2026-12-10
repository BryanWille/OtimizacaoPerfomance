# -*- coding: utf-8 -*-
"""Gera Relatorio_02_Intervencoes_Modelo.docx no formato do template do Trabalho 02."""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
SAIDA_DOCX = os.path.join(DIR_ATUAL, "Relatorio_02_Intervencoes_Modelo.docx")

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
        r.font.size = Pt(9.0)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _set_cell_bg(hdr_cells[i], COR_HEADER_HEX)

    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = ""
            p = cells[c_idx].paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(9.0)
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
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.0)

    titulo = doc.add_heading("Relatório 02 - Intervenções no modelo", level=0)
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
        "Avaliamos quatro técnicas de compressão (quantização dinâmica INT8, pruning não estruturado 50%, pruning estruturado "
        "50% com ajuste fino e destilação para aluno h=512) combinadas à migração de motor para ONNX Runtime 1.29.0 sob a "
        "restrição da máquina on-premise alvo (2 threads, simulando 2 vCPU / 4 GB RAM, sem GPU)."
    )
    doc.add_paragraph(
        "A variante recomendada para o Trabalho 03 é onnx_int8_dinamico (tartaruga_int8.onnx): reduz o artefato em disco de "
        "94,45 MB para 23,64 MB (4,0x menor, dentro do teto de ≤ 30,00 MB), corta a memória do processo de 396,0 MB para "
        "95,8 MB RSS / 104,6 MB pico (4,1x menor, cabendo com folga em 4 GB RAM) e acelera a inferência do modelo em 4,26x "
        "(p50 de 7,12 ms para 1,67 ms; p95 = 3,27 ms; 600 req/s). Na verificação de qualidade (n = 4.000, IC 95%), obteve "
        "veredito DENTRO do orçamento (queda de -0,05 p.p., IC [-0,15, +0,05] p.p., McNemar p = 0,625, apenas 4/4.000 "
        "predições alteradas, P1 preservada em 0,9169). Já a destilação h=512 (onnx_destilado_h512_int8, 2,64 MB, 0,07 ms) "
        "saiu INCONCLUSIVO (queda de +1,34 p.p., IC [+0,84, +1,86], -1,43 p.p. em P1) e foi descartada sob o orçamento atual."
    )

    # 1. Ponto de partida
    _add_h1(doc, "1. Ponto de partida")
    doc.add_paragraph(
        "Partimos dos mesmos pesos FP32 do Trabalho 01 (modelo.pt, 23,61 M parâmetros, 94,45 MB), re-medidos com 2 threads "
        "(torch.set_num_threads(2), threads_ort=2, allow_spinning=0) para refletir a máquina alvo on-premise de 2 vCPU / 4 GB."
    )
    _add_table(doc, ["Variante", "n", "Aquec.", "p50 (ms)", "p95 (ms)", "CV (%)", "req/s"], [
        ["baseline T1 (Trabalho 01, 6 thr, variado)", "200", "20", "15,96", "19,63", "15,9", "62,65"],
        ["baseline T1 (re-medido, 2 thr, variado)", "200", "20", "11,39", "13,76", "14,3", "87,80"],
        ["baseline T1 (re-medido, 2 thr, repetido)", "200", "20", "13,20", "14,95", "7,5", "75,78"],
        ["pt_fp32_ref (só modelo, 2 thr, intercalado)", "200", "25", "7,12", "9,35", "17,5", "140,47"],
    ])

    _add_h2(doc, "Ficha de ambiente")
    _add_table(doc, ["Item", "Valor"], [
        ["Onde foi medido (máquina própria ou Colab)", "Máquina própria (desktop local, limitada a 2 threads para simular alvo 2 vCPU / 4 GB)"],
        ["CPU (modelo, núcleos lógicos)", "12th Gen Intel(R) Core(TM) i5-12400F — 6 núcleos físicos, 12 lógicos (2500 MHz base; SIMD: SSE42, AVX, F16C, FMA3, AVX2)"],
        ["Memória RAM", "23,8 GB total (alvo on-premise: 4 GB; uso medido por variante em processo isolado)"],
        ["Sistema operacional", "Windows-11-10.0.26300-SP0"],
        ["Python", "3.13.14"],
        ["PyTorch / NumPy / Numba / ONNX Runtime", "PyTorch 2.15.0 / NumPy 2.5.5 / Numba 0.68.1 / ONNX 1.23.2 / ONNX Runtime 1.29.0 / psutil 7.2.2"],
        ["Threads configurados", "threads_torch = 2, threads_interop_torch = 1, threads_ort = 2, ort_allow_spinning = 0"],
    ])

    _add_h2(doc, "Orçamento de qualidade")
    _add_table(doc, ["Queda máxima", "Tamanho do conjunto", "Confiança"], [
        ["≤ 1,00 p.p. de macro-F1 (ref. FP32 = 0,9123)", "4.000 chamados (b.verificacao(), seed=43)", "95% (bootstrap pareado 2.000x + McNemar)"],
    ])
    _add_kv(
        doc,
        "Por que esse tamanho de conjunto: ",
        "A largura do IC cai com 1/sqrt(n). Com os 800 chamados de teste, o IC de 95% tem ~2,5 p.p. de largura — maior que o "
        "próprio orçamento de 1,00 p.p., tornando qualquer alteração inconclusiva. Com 4.000 chamados inéditos (seed=43), a "
        "largura cai para ~1,0 p.p., permitindo distinguir variantes dentro e fora do orçamento com 95% de confiança."
    )

    # 2. Compressão
    _add_h1(doc, "2. Compressão")
    doc.add_paragraph(
        "Memória medida via memoria_processo_mb() em processo novo e isolado (medir_memoria_worker.py) para cada variante."
    )
    _add_table(doc, ["Variante", "Parâmetros", "Motivo (gargalo e contrato do M1)", "Disco (MB)", "Memória (MB)"], [
        ["pt_fp32_ref", "MLP 23,61 M params (h=2560), FP32", "Referência do M1; viola ≤ 30 MB e é memory-bound", "94,45", "RSS 396,0 / Pico 396,0"],
        ["pt_int8_dinamico", "tq.quantize_dynamic({nn.Linear}, qint8)", "Ataca banda de memória (4x menos bytes) e ≤ 30 MB sem retreino", "23,64", "RSS 422,0 / Pico 491,4"],
        ["pt_poda_nao_est_50", "podar(0.5) — L1 não estruturado 50%", "Testar redução real em CPU sem kernel esparso (hipótese IA)", "94,45 (zlib 52,20)", "RSS 397,0 / Pico 397,0"],
        ["pt_poda_est_50_ft", "podar_estruturado(0.5) (h=1280) + 1 ép FT lr=1e-4", "Remove neurônios inteiros para encolher matrizes densas", "34,12", "RSS 276,5 / Pico 276,5"],
        ["pt_destilado_h512", "destilar(h=512, 6 ép, T=4.0, alfa=0.7)", "Aluno 9x menor (2,63 M params) para folga extrema em disco/CPU", "10,50", "RSS 229,0 / Pico 229,0"],
        ["onnx_int8_dinamico", "ONNX opset 17 + ORT quantize_dynamic(QInt8)", "Combina INT8 (≤ 30 MB) + runtime C++ leve para 4 GB RAM", "23,64", "RSS 95,8 / Pico 104,6"],
        ["onnx_destilado_h512_int8", "Aluno h=512 + ONNX opset 17 + QInt8", "Combinação máxima de compressão e motor", "2,64", "RSS 66,8 / Pico 66,8"],
    ])

    # 3. Formato ou motor
    _add_h1(doc, "3. Formato ou motor")
    _add_kv(
        doc,
        "Conversão, versões e opções: ",
        "Exportado para ONNX (onnx 1.23.2, ir_version=8, opset_version=17, dynamo=False, dynamic_axes no eixo de lote), "
        "validado com onnx.checker.check_model (7 nós Gemm/Relu em FP32; 27 nós em INT8 dinâmico). Executado no ONNX Runtime "
        "1.29.0 (CPUExecutionProvider) com intra_op_num_threads=2, inter_op_num_threads=1 e session.intra_op.allow_spinning=0. "
        "Equivalência conferida contra o PyTorch FP32 nos 4.000 chamados de verificação."
    )
    _add_table(doc, ["Variante", "Tolerância", "np.allclose", "Predições alteradas"], [
        ["onnx_fp32", "atol=1e-5, rtol=1e-4 (max_diff=1,91e-6)", "True", "0 / 4.000 (0,00%)"],
        ["onnx_int8_dinamico", "atol=1e-5 (max_diff=1,76e-1, mean=2,68e-2)", "False (esperado em INT8)", "4 / 4.000 (0,10%)"],
        ["pt_int8_dinamico", "atol=1e-5 (max_diff=3,29e-1, mean=5,49e-2)", "False (esperado em INT8)", "11 / 4.000 (0,28%)"],
        ["onnx_destilado_h512_fp32", "atol=1e-5 (max_diff=2,66e+0, mean=4,28e-1)", "False (modelo distinto)", "109 / 4.000 (2,73%)"],
        ["onnx_destilado_h512_int8", "atol=1e-5 (max_diff=2,73e+0, mean=4,30e-1)", "False (modelo distinto + INT8)", "111 / 4.000 (2,78%)"],
    ])

    # 4. Ganho medido
    _add_h1(doc, "4. Ganho medido")
    doc.add_paragraph(
        "Medição intercalada (5 rodadas × 40 amostras = 200 amostras, 25 aquecimentos) com 2 threads (alvo 2 vCPU). "
        "Primeira tabela: só o modelo (b.x_exemplo); segunda tabela: fim a fim com preprocess_rapido em chamados variados."
    )
    _add_table(doc, ["Variante (só modelo, 2 threads)", "n", "Aquec.", "p50 (ms)", "p95 (ms)", "CV (%)", "req/s"], [
        ["pt_fp32_ref (referência)", "200", "25", "7,12", "9,35", "17,5", "140"],
        ["pt_poda_nao_est_50", "200", "25", "6,89", "8,94", "17,9", "145"],
        ["onnx_fp32", "200", "25", "8,60", "10,78", "16,1", "116"],
        ["pt_int8_dinamico", "200", "25", "2,41", "3,83", "31,3", "415"],
        ["pt_poda_est_50_ft", "200", "25", "2,39", "3,83", "32,6", "419"],
        ["onnx_int8_dinamico (ESCOLHIDA)", "200", "25", "1,67", "3,27", "44,8", "600"],
        ["pt_destilado_h512", "200", "25", "0,30", "0,81", "61,3", "3.358"],
        ["onnx_destilado_h512_fp32", "200", "25", "0,25", "0,78", "67,1", "4.056"],
        ["onnx_destilado_h512_int8", "200", "25", "0,07", "0,12", "35,2", "14.782"],
    ])
    _add_table(doc, ["Variante (fim a fim + preprocess_rapido, variados)", "n", "Aquec.", "p50 (ms)", "p95 (ms)", "CV (%)", "req/s"], [
        ["e2e_pt_fp32_rapido", "200", "25", "8,74", "12,39", "21,6", "114"],
        ["e2e_onnx_fp32_rapido", "200", "25", "10,03", "14,52", "21,2", "100"],
        ["e2e_onnx_int8_rapido (ESCOLHIDA)", "200", "25", "3,37", "4,95", "22,6", "297"],
        ["e2e_onnx_dest_fp32_rapido", "200", "25", "2,22", "3,63", "30,1", "450"],
        ["e2e_onnx_dest_int8_rapido", "200", "25", "1,26", "2,21", "30,7", "791"],
    ])

    # 5. Não-regressão de qualidade
    _add_h1(doc, "5. Não-regressão de qualidade")
    _add_table(doc, ["Variante", "F1 ref.", "F1 variante", "Queda (p.p.) e IC 95%", "McNemar p", "Alteradas", "Veredito"], [
        ["onnx_fp32", "0,9123", "0,9123", "+0,00 [+0,00, +0,00]", "1,000", "0", "DENTRO"],
        ["onnx_int8_dinamico", "0,9123", "0,9128", "-0,05 [-0,15, +0,05]", "0,625", "4", "DENTRO"],
        ["pt_int8_dinamico", "0,9123", "0,9131", "-0,08 [-0,23, +0,07]", "0,508", "11", "DENTRO"],
        ["pt_poda_nao_est_50", "0,9123", "0,9135", "-0,13 [-0,25, -0,03]", "0,062", "5", "DENTRO"],
        ["pt_poda_est_50_ft", "0,9123", "0,9158", "-0,35 [-0,83, +0,13]", "0,175", "101", "DENTRO"],
        ["pt_destilado_h512", "0,9123", "0,9001", "+1,21 [+0,71, +1,70]", "< 0,001", "109", "INCONCLUSIVO"],
        ["onnx_destilado_h512_fp32", "0,9123", "0,9001", "+1,21 [+0,71, +1,70]", "< 0,001", "109", "INCONCLUSIVO"],
        ["onnx_destilado_h512_int8", "0,9123", "0,8989", "+1,34 [+0,84, +1,86]", "< 0,001", "111", "INCONCLUSIVO"],
    ])
    _add_h2(doc, "Por classe")
    _add_table(doc, ["Classe", "F1 ref. (pt_fp32_ref)", "F1 variante (onnx_int8_dinamico)", "F1 descartada (onnx_destilado_h512_int8)"], [
        ["P1 · crítico", "0,9174", "0,9169 (-0,05 p.p.)", "0,9031 (-1,43 p.p.)"],
        ["P2 · alto", "0,9022", "0,9036 (+0,14 p.p.)", "0,8843 (-1,79 p.p.)"],
        ["P3 · médio", "0,9281", "0,9281 (0,00 p.p.)", "0,9246 (-0,35 p.p.)"],
        ["P4 · baixo", "0,9013", "0,9026 (+0,12 p.p.)", "0,8833 (-1,80 p.p.)"],
    ])

    # 6. Hipótese da IA
    _add_h1(doc, "6. Hipótese da IA")
    _add_kv(doc, "Registrado em (data, ferramenta/modelo): ", "10/12/2026 — Gemini (Google Antigravity).")
    _add_kv(
        doc,
        "Prompt: ",
        "\"Tenho um MLP PyTorch (TartarugaNet, 23,6M parâmetros, 94,45 MB em FP32) rodando em CPU com 2 threads e preciso "
        "reduzir o artefato em disco e dobrar a velocidade de inferência sem retreinar. Aplicar pruning não estruturado de "
        "50% com torch.nn.utils.prune.global_unstructured(..., L1Unstructured, amount=0.5) e prune.remove resolve?\""
    )
    _add_kv(
        doc,
        "Resposta (trecho relevante): ",
        "\"Sim, o pruning global L1 não estruturado de 50% remove metade dos pesos de menor magnitude das camadas nn.Linear "
        "sem retreino, reduzindo o tamanho salvo em ~50% e acelerando a inferência em CPU em ~2x com perda mínima de acurácia.\""
    )
    _add_table(doc, ["Afirmação mensurável", "Previsão", "Medido (pt_poda_nao_est_50)", "Veredito"], [
        ["Reduz o tamanho do artefato em disco em ~50%", "~47 MB em disco", "94,45 MB (0% redução cru; 52,20 MB só com zlib, ainda > 30 MB)", "REFUTADA"],
        ["Acelera a inferência em CPU em ~2x", "~2,0x (7,12 ms -> ~3,5 ms)", "6,89 ms vs. 7,12 ms (1,03x, dentro do ruído de CV 17,9%)", "REFUTADA"],
        ["Perda mínima de qualidade sem retreino", "Queda ≤ 1,00 p.p.", "Queda -0,13 p.p. (IC [-0,25, -0,03], 5/4.000 alteradas) — DENTRO", "CONFIRMADA"],
    ])
    _add_kv(
        doc,
        "Conclusão: ",
        "Não funcionou para performance nem para disco. O pruning não estruturado zera pesos mantendo tensores densos em "
        "disco e na RAM (397,0 MB), sem kernel esparso em CPU — ganho de apenas 1,03x."
    )

    # 7. Decisão para o Trabalho 03
    _add_h1(doc, "7. Decisão para o Trabalho 03")
    _add_kv(
        doc,
        "Variante escolhida: ",
        "onnx_int8_dinamico (artefatos/tartaruga_int8.onnx no ONNX Runtime 1.29.0, intra_op_num_threads=2, inter_op_num_threads=1, allow_spinning=0)."
    )
    _add_kv(
        doc,
        "Ganho, veredito e risco: ",
        "Reduz disco em 4,0x (94,45 -> 23,64 MB, cumpre ≤ 30 MB), reduz RAM em 4,1x (396,0 -> 95,8 MB RSS / 104,6 MB pico, "
        "ideal para 4 GB on-premise) e acelera o modelo em 4,26x (7,12 -> 1,67 ms p50; 3,27 ms p95; 600 req/s). Veredito "
        "DENTRO do orçamento (queda máx. +0,05 p.p. a 95% de confiança, McNemar p=0,625, 4/4.000 alteradas, P1=0,9169). "
        "Risco baixo (sem retreino). Para usar onnx_destilado_h512_int8 (2,64 MB, 0,07 ms), o cliente teria de aceitar "
        "ampliar o orçamento de qualidade para ≥ 2,00 p.p. (incluindo -1,43 p.p. em P1) ou financiar retreinamento de aluno maior."
    )
    _add_kv(
        doc,
        "O que a medição não permite afirmar: ",
        "(1) Comportamento sob carga concorrente aberta (fila, omissão coordenada, GIL e p99 sob 400 req/s), que será medido "
        "no Trabalho 03; (2) fechamento completo do p95 fim a fim ≤ 4,00 ms (atual 4,95 ms com preprocess_rapido), que "
        "dependerá de otimização do pré-processamento/lote no Trabalho 03; (3) desempenho absoluto no servidor on-premise "
        "real do cliente (CPU/cache distintos do i5-12400F limitado a 2 threads)."
    )

    doc.save(SAIDA_DOCX)
    print(f"DOCX gerado com sucesso: {SAIDA_DOCX}")


if __name__ == "__main__":
    main()
