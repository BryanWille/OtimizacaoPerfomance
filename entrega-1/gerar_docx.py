# -*- coding: utf-8 -*-
"""Gera Relatorio_01_Diagnostico.docx no formato exato do template da disciplina."""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
SAIDA_DOCX = os.path.join(DIR_ATUAL, "Relatorio_01_Diagnostico.docx")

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
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _set_cell_bg(hdr_cells[i], COR_HEADER_HEX)

    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = ""
            p = cells[c_idx].paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(9.5)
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

    # Margens
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    titulo = doc.add_heading("Relatório 01 - Diagnóstico", level=0)
    for r in titulo.runs:
        r.font.color.rgb = COR_PRIMARIA

    _add_table(doc, ["Campo", "Preencher"], [
        ["Grupo (até 3 nomes)", "[Preencher com os nomes dos integrantes]"],
        ["Repositório público ou zip", "[Preencher com a URL do repositório ou nome do arquivo .zip]"],
        ["Data", "03/12/2026"],
    ])

    # 0. Síntese
    _add_h1(doc, "0. Síntese para o cliente")
    doc.add_paragraph(
        "O sistema NÃO cumpre o contrato. Em medições reproduzíveis (n = 200, 20 aquecimentos) na máquina de bancada, "
        "o Tartaruga em produção viola quatro das cinco dimensões acordadas com o fornecedor: latência p95 de 19,63 ms "
        "em chamados variados (21,76 ms no repetido) contra alvo ≤ 4,00 ms (~5x acima); throughput serial de 1 réplica de "
        "63 req/s (55 req/s no repetido) contra ≥ 400 req/s (>6x abaixo); artefato em disco de 94,45 MB contra ≤ 30,00 MB "
        "(3,1x acima); e custo mensal no pico de US$ 491/mês (7 réplicas) contra ≤ US$ 150/mês (3,3x acima). "
        "A qualidade baseline atingiu macro-F1 = 0,9152 no teste (n = 800) e 0,9123 na verificação (n = 4.000)."
    )
    doc.add_paragraph(
        "Onde está o gargalo e com que evidência: o diagnóstico combinado por cronômetro intercalado, cProfile e "
        "verificação por ablação (mock) comprova que o gargalo é dividido quase igualmente entre dois componentes: "
        "(1) inferência da rede MLP TartarugaNet em FP32 (~42% a 54% do tempo; 7,67 ms isolado; remoção por ablação "
        "reduz p50 de 15,70 ms para 7,16 ms, ganho de 2,19x), limitada por banda de memória ao ler 94,45 MB de pesos por "
        "chamada; e (2) pré-processamento preprocess_lento (~37% a 48% do tempo; 6,81 ms isolado; remoção por ablação "
        "reduz p50 para 8,17 ms, ganho de 1,92x), com 83,0% desse tempo concentrado no laço de hashlib.md5 por n-grama "
        "(5.730 chamadas por requisição). Pela Lei de Amdahl, otimizar apenas um dos componentes limita o ganho a ~1,9x–2,2x, "
        "insuficiente para atingir ≤ 4,00 ms: será obrigatório atacar ambos nas próximas entregas."
    )

    # 1. Contrato
    _add_h1(doc, "1. Contrato")
    _add_table(doc, ["Dimensão", "Alvo", "Justificativa (necessidade do cliente)"], [
        ["Latência p95", "≤ 4,00 ms (fim a fim, no servidor)",
         "Triagem síncrona na abertura de chamados; a cauda (p95) controla a percepção de lentidão do atendente e evita acúmulo de fila em picos."],
        ["Throughput", "≥ 400 req/s (1 réplica, 1000/p50)",
         "Capacidade serial mínima de uma réplica para absorver a demanda de pico do cliente (400 req/s) sem multiplicar instâncias."],
        ["Custo mensal", "≤ US$ 150,00/mês (pico 400 req/s)",
         "Com instância de referência de 2 vCPU a US$ 0,096/h (730 h/mês ≈ US$ 70,08/réplica), o teto permite no máximo 2 réplicas para o pico."],
        ["Artefato em disco", "≤ 30,00 MB",
         "Viabilizar deploy rápido, menor cold start em contêineres e menor pressão de memória RAM em réplicas CPU."],
        ["Qualidade", "Queda de macro-F1 ≤ 1,00 p.p.",
         "Preservar a acurácia de priorização (especialmente chamados críticos P1), evitando que ganhos de velocidade degradem o atendimento."],
    ])
    _add_kv(
        doc,
        "Orçamento de qualidade (declarado antes de otimizar): ",
        "Queda máxima permitida de macro-F1 ≤ 1,00 p.p. em relação ao baseline FP32 (macro-F1 = 0,9123), avaliada pelo "
        "limite superior do intervalo de confiança pareado de 95% via bootstrap (2.000 reamostragens) e acompanhada do "
        "teste exato de McNemar (veredito_qualidade), no conjunto de verificação independente b.verificacao() com 4.000 "
        "chamados (seed = 43, nunca vistos no treino). Adicionalmente, monitorar o F1 da classe crítica P1 (baseline = 0,9174 "
        "na verificação; 0,9063 no teste) para impedir regressão oculta na média."
    )

    # 2. Baseline
    _add_h1(doc, "2. Baseline")
    _add_h2(doc, "Ficha de ambiente")
    _add_table(doc, ["Item", "Valor"], [
        ["Onde foi medido (máquina própria ou Colab)", "Máquina própria (desktop local)"],
        ["CPU (modelo, núcleos lógicos)", "12th Gen Intel(R) Core(TM) i5-12400F — 6 núcleos físicos, 12 núcleos lógicos (2500 MHz base; SIMD: SSE42, AVX, F16C, FMA3, AVX2)"],
        ["Memória RAM", "23,8 GB total (RSS do processo após preparo: 842,5 MB; pico: 953,2 MB)"],
        ["Sistema operacional", "Windows-11-10.0.26300-SP0"],
        ["Python", "3.13.14"],
        ["PyTorch / NumPy / Numba / ONNX Runtime", "PyTorch 2.15.0 / NumPy 2.5.5 / Numba 0.68.1 / ONNX 1.23.2 / ONNX Runtime 1.29.0 / psutil 7.2.2"],
        ["Threads configurados", "torch.get_num_threads() = 6, torch.get_num_interop_threads() = 6 (CPU ocupada inicial: 11,0%)"],
    ])

    _add_h2(doc, "Medições")
    _add_table(doc, ["Variante", "n", "Aquec.", "p50 (ms)", "p95 (ms)", "CV (%)", "req/s (1000/p50)"], [
        ["baseline_repetido (b.exemplo, 2.174 chars)", "200", "20", "18,30", "21,76", "13,6", "54,65 (≈ 55)"],
        ["baseline_variado (b.textos_teste, 911–2.566 chars)", "200", "20", "15,96", "19,63", "15,9", "62,65 (≈ 63)"],
    ])
    doc.add_paragraph(
        "Escolha das variantes: medimos tanto o chamado repetido (b.exemplo, 2.174 caracteres com log extenso) para isolar "
        "o ruído de máquina (CV = 13,6%) quanto chamados variados (b.textos_teste, mediana de 1.784 caracteres, 70% com log "
        "e 30% sem log) para capturar também a cauda vinda dos dados (CV = 15,9%), usada como referência para o contrato. "
        "Em ambas usamos n = 200 (acima do mínimo n ≥ 100 e alinhado à regra prática n ≥ 200 para p95) com 20 aquecimentos."
    )
    _add_table(doc, ["Dimensão (contrato — chamados variados)", "Medido", "Alvo", "Veredito"], [
        ["p95 fim a fim", "19,63 ms", "≤ 4,00 ms", "VIOLA"],
        ["Throughput (1 réplica)", "63 req/s", "≥ 400 req/s", "VIOLA"],
        ["Artefato em disco", "94,45 MB", "≤ 30,00 MB", "VIOLA"],
        ["Queda de macro-F1", "0,00 p.p.", "≤ 1,00 p.p.", "ATENDE"],
        ["Custo mensal (7 réplicas)", "US$ 491", "≤ US$ 150", "VIOLA"],
    ])
    _add_kv(doc, "Arquivo com todas as amostras: ", "amostras_baseline.csv (e amostras_profiling_ablacao.csv).")

    # 3. Suposição prévia
    _add_h1(doc, "3. Suposição prévia")
    _add_kv(
        doc,
        "Apostamos que o gargalo é: ",
        "A inferência da rede neural MLP (TartarugaNet) em CPU, rodando em precisão FP32 e em modo .train()."
    )
    _add_kv(
        doc,
        "Porque: ",
        "O modelo tem 23,61 milhões de parâmetros (94,45 MB em FP32), tornando a inferência de amostra única (lote 1) "
        "limitada pela banda de memória da CPU, além de responder_baseline chamar self.modelo.train() sem torch.no_grad(), "
        "construindo grafo de autograd a cada requisição. Esperávamos que o pré-processamento textual em Python fosse secundário (< 20%)."
    )

    # 4. Profiling e teto de Amdahl
    _add_h1(doc, "4. Profiling e teto de Amdahl")
    doc.add_paragraph(
        "Decomposição por componente via cronômetro intercalado (5 rodadas × 40 amostras = 200 amostras/componente em b.exemplo):"
    )
    _add_table(doc, ["Componente", "Tempo p50 (ms)", "Fração p", "Teto 1/(1-p)"], [
        ["modelo_train_forward (TartarugaNet FP32)", "7,67", "0,421 (42,1%)", "1,73x"],
        ["preprocess_lento (normalização + n-gramas MD5)", "6,81", "0,374 (37,4%)", "1,60x"],
        ["conversao_tensor (torch.tensor([vet]))", "0,14", "0,008 (0,8%)", "1,01x"],
        ["pos_processamento_argmax (argmax().item())", "0,004", "0,0002 (0,02%)", "1,00x"],
        ["Overhead de composição / localidade de cache / GC", "3,58", "0,197 (19,7%)", "—"],
        ["Serviço fim a fim (responder_baseline)", "18,20", "1,000 (100%)", "—"],
    ])
    doc.add_paragraph(
        "No cProfile (50 chamadas de responder_baseline(b.exemplo), 1.093.201 chamadas totais em 1,154 s = 23,08 ms/req): "
        "torch._C._nn.linear respondeu por 7,97 ms/req (34,5% tottime/cumtime em 200 chamadas), enquanto preprocess_lento "
        "somou 14,34 ms/req de cumtime (62,1%): 6,94 ms/req de tottime próprio (laço Python + int(..., 16)), 3,38 ms/req em "
        "hexdigest (286.500 chamadas), 2,13 ms/req em openssl_md5 (286.500 chamadas) e 0,83 ms/req em str.encode (286.500 chamadas). "
        "O overhead do próprio cProfile foi medido em 1,32x (18,18 ms sem profiler vs. 23,93 ms com profiler), distorcendo "
        "desproporcionalmente o preprocess_lento por causa do altíssimo número de chamadas curtas."
    )

    # 5. Verificação por segundo método
    _add_h1(doc, "5. Verificação por segundo método")
    _add_kv(
        doc,
        "Método: ",
        "Ablação/simulação de componentes (mock) medida de forma intercalada (5 rodadas × 40 amostras = 200 amostras/variante, "
        "sem cProfile), removendo alternadamente preprocess_lento (substituído por vetor pré-computado) e o modelo MLP "
        "(substituído por logits pré-computados), somada à cronometragem direta das subetapas internas de preprocess_lento (n = 100)."
    )
    _add_table(doc, ["Cenário (ablação intercalada, n = 200)", "p50 (ms)", "p95 (ms)", "CV (%)", "Ganho real", "Fração implícita p"], [
        ["baseline_completo", "15,70", "19,87", "14,4", "1,00x", "—"],
        ["ablacao_sem_preprocess (mock vetor pronto)", "8,17", "10,37", "16,9", "1,92x", "47,9%"],
        ["ablacao_sem_modelo (mock logits prontos)", "7,16", "9,61", "16,5", "2,19x", "54,4%"],
    ])
    _add_table(doc, ["Subetapa interna de preprocess_lento (n = 100, sem cProfile)", "p50 (ms)", "Fração do preprocess"], [
        ["Laço de n-gramas + hashlib.md5 + int(..., 16)", "4,96", "83,0%"],
        ["Filtragem de STOPWORDS em lista (4x repetida)", "0,51", "8,5%"],
        ["Norma L2 em Python puro", "0,24", "4,0%"],
        ["Concatenação de str em laço", "0,14", "2,3%"],
        ["lower() + re.compile(...).sub()", "0,09", "1,6%"],
    ])
    _add_kv(
        doc,
        "Confirma ou refuta? ",
        "Confirma a existência dos dois gargalos e corrige a distorção do cProfile. Sem o overhead de instrumentação do "
        "cProfile, a ablação mostra divisão quase meio a meio (~47,9% pré-processamento e ~54,4% modelo MLP; 8,17 + 7,16 = "
        "15,33 ms vs. 15,70 ms fim a fim, diferença de apenas 2,3%). Confirma também que o laço de MD5 domina 83,0% do "
        "pré-processamento e que eliminar isoladamente qualquer um dos dois componentes ainda viola o contrato (p95 de 9,61 ms ou 10,37 ms > 4,00 ms)."
    )

    # 6. Hipótese da IA
    _add_h1(doc, "6. Hipótese da IA")
    _add_kv(doc, "Registrado em (data, ferramenta/modelo): ", "03/12/2026 — Assistente de IA (LLM padrão de código).")
    _add_kv(
        doc,
        "Prompt: ",
        "\"Tenho uma função Python responder_baseline(texto) que faz pré-processamento de texto e roda um MLP PyTorch "
        "de 23,6M parâmetros em CPU no modo .train(). Como medir a latência dessa função para checar um SLA de p95 ≤ 4 ms "
        "e onde está o principal gargalo de performance?\""
    )
    _add_kv(
        doc,
        "Resposta (trecho relevante): ",
        "\"1. Use timeit.timeit(fn, number=100) / 100 * 1000 para obter a latência em ms. "
        "2. O gargalo dominante (>80%) está na inferência do MLP de 23,6M parâmetros em FP32 na CPU e no uso de model.train() "
        "sem torch.no_grad(); trocar para model.eval() + torch.no_grad() deve reduzir substancialmente a latência fim a fim.\""
    )
    _add_table(doc, ["Afirmação mensurável", "Previsão", "Medido", "Veredito"], [
        ["timeit.timeit(fn, number=100)/100 serve para checar SLA de p95",
         "Média do timeit próxima à latência contratual (p95)",
         "timeit = 12,92 ms (variado) e 14,02 ms (repetido) vs. p95 real de 19,63 ms (-34,2%) e 21,76 ms (-35,6%); omite CV, aquecimento e desliga GC",
         "REFUTADA"],
        ["MLP de 23,6M parâmetros domina >80% da latência fim a fim",
         "Fração do modelo > 80% (teto Amdahl > 5x)",
         "Modelo = 42,1%–54,4% (teto 1,73x–2,19x); preprocess_lento = 37,4%–47,9%",
         "REFUTADA"],
        ["Trocar model.train() por model.eval() + torch.no_grad() reduz substancialmente a latência",
         "Redução relevante na latência fim a fim",
         "Intercalado (n = 100): 13,50 ms -> 13,41 ms (+0,7%, dentro do ruído)",
         "REFUTADA"],
    ])
    _add_kv(
        doc,
        "Conclusão: ",
        "Todas as três sugestões da IA foram refutadas pela medição. O timeit subestima o p95 em ~34–36% (além de desligar o "
        "GC e ocultar a dispersão), trocar train() para eval()+no_grad() rende apenas ~0,7% porque o MLP em lote 1 é limitado "
        "por banda de memória (leitura de 94 MB de pesos) e não por autograd/Dropout/BatchNorm, e atacar apenas o modelo "
        "esbarra no teto de Amdahl (~2,19x) imposto pelo preprocess_lento."
    )

    # 7. Limitações e como reproduzir
    _add_h1(doc, "7. Limitações e como reproduzir")
    doc.add_paragraph(
        "Limitações: (1) Ruído de ambiente em desktop Windows (CV entre 13% e 19%) e leve deriva térmica/turbo após os 39,3 s "
        "de treino — mitigados por n = 200, 20 aquecimentos e medição intercalada entre variantes; (2) pré-processamento não "
        "trata acentos (limitação conhecida dos dados sintéticos); (3) throughput medido representa capacidade serial de 1 "
        "réplica (1000/p50), ficando carga concorrente aberta para a Entrega 3."
    )
    _add_kv(doc, "Comandos:", "")
    p_cmd = doc.add_paragraph()
    r_cmd = p_cmd.add_run(
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "pip install -r entrega-1\\requirements.txt   # ou requirements_freeze.txt\n"
        "python entrega-1\\diagnostico.py\n"
        "python entrega-1\\gerar_docx.py"
    )
    r_cmd.font.name = "Consolas"
    r_cmd.font.size = Pt(9.5)

    doc.save(SAIDA_DOCX)
    print(f"DOCX gerado com sucesso: {SAIDA_DOCX}")


if __name__ == "__main__":
    main()
