# Relatório 02 - Intervenções no modelo

| Campo | Preencher |
| --- | --- |
| **Grupo (até 3 nomes)** | *(Preencher com os nomes dos integrantes)* |
| **Repositório ou zip** | *(Preencher com a URL do repositório ou nome do arquivo .zip)* |
| **Data** | 10/12/2026 |

---

## 0. Síntese para o cliente

Avaliamos quatro técnicas de compressão (quantização dinâmica INT8, pruning não estruturado 50%, pruning estruturado 50% com ajuste fino e destilação para aluno `h=512`) combinadas à migração de motor para **ONNX Runtime 1.29.0** sob a restrição da máquina on-premise alvo (**2 threads**, simulando **2 vCPU / 4 GB RAM, sem GPU**).

- **Variante recomendada para o Trabalho 03:** **`onnx_int8_dinamico`** (`tartaruga_int8.onnx`, quantização dinâmica QInt8 no ONNX Runtime).
- **Ganhos medidos (2 threads, medição intercalada, n = 200):**
  - **Artefato em disco:** caiu de **94,45 MB** para **23,64 MB** (**4,0× menor**, cumprindo o limite de ≤ 30,00 MB).
  - **Memória do processo (processo isolado):** caiu de **396,0 MB** (PyTorch FP32) para **95,8 MB RSS / 104,6 MB pico** (**4,1× menor**, ocupando < 3% dos 4 GB RAM disponíveis on-premise).
  - **Latência só do modelo:** p50 caiu de **7,12 ms** (`pt_fp32_ref`) para **1,67 ms** (**4,26× mais rápido**, p95 = **3,27 ms**, capacidade serial de **600 req/s**).
  - **Fim a fim com `preprocess_rapido` (chamados variados, 2 threads):** p50 = **3,37 ms** (**297 req/s**, custo estimado de **US$ 140/mês** com 2 réplicas — já abaixo do teto de US$ 150/mês), com p95 = **4,95 ms** (faltando otimizações de sistema/lote no Trabalho 03 para fechar ≤ 4,00 ms e ≥ 400 req/s).
- **Qualidade (verificação fixa em n = 4.000 chamados, IC 95%):** **DENTRO do orçamento** — queda de **−0,05 p.p.** (IC 95% `[−0,15, +0,05]` p.p., McNemar `p = 0,625`, apenas **4/4.000** predições alteradas = 0,10%), preservando integralmente a classe crítica **P1** (`0,9174 → 0,9169`).
- **Por que não a destilação (`onnx_destilado_h512_int8`, 2,64 MB, 0,07 ms):** apesar de ser 100× mais rápida no modelo, apresentou queda de **+1,34 p.p.** (IC 95% `[+0,84, +1,86]` p.p., McNemar `p < 0,001`, queda de **−1,43 p.p.** em P1), saindo **INCONCLUSIVO** (cruzando o orçamento de 1,00 p.p.). Para adotá-la, o cliente precisaria ampliar o orçamento para ≥ 2,00 p.p. ou financiar um aluno maior (`h=768`/`1024`).

---

## 1. Ponto de partida

Utilizamos exatamente os **mesmos pesos FP32 treinados no Trabalho 01** (`modelo.pt`, 23,61 M parâmetros, 94,45 MB) na mesma máquina física, porém **limitando explicitamente o paralelismo para 2 threads** (`torch.set_num_threads(2)`, `torch.set_num_interop_threads(1)`, `threads_ort=2`, `allow_spinning=0`) para refletir a máquina alvo on-premise de **2 vCPU / 4 GB RAM**.

| Variante | n | Aquec. | p50 (ms) | p95 (ms) | CV (%) | req/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline T1` (Trabalho 01, 6 thr, variado) | 200 | 20 | 15,96 | 19,63 | 15,9 | 62,65 |
| `baseline T1` (re-medido, 2 thr, variado) | 200 | 20 | 11,39 | 13,76 | 14,3 | 87,80 |
| `baseline T1` (re-medido, 2 thr, repetido `b.exemplo`) | 200 | 20 | 13,20 | 14,95 | 7,5 | 75,78 |
| `pt_fp32_ref` (só modelo, 2 thr, intercalado) | 200 | 25 | 7,12 | 9,35 | 17,5 | 140,47 |

*(Nota: em 2 threads sem deriva térmica do treino inicial de 39 s do T1, o baseline apresentou menor contenção de threads em lote 1 e menor CV.)*

### Ficha de ambiente

| Item | Valor |
| --- | --- |
| **Onde foi medido (máquina própria ou Colab)** | Máquina própria (desktop local, limitada a 2 threads para simular alvo on-premise de 2 vCPU / 4 GB) |
| **CPU (modelo, núcleos lógicos)** | 12th Gen Intel(R) Core(TM) i5-12400F — 6 núcleos físicos, 12 lógicos (2500 MHz base; SIMD: SSE42, AVX, F16C, FMA3, AVX2) |
| **Memória RAM** | 23,8 GB total (alvo on-premise: 4 GB; uso medido em processo isolado por variante) |
| **Sistema operacional** | Windows-11-10.0.26300-SP0 |
| **Python** | 3.13.14 |
| **PyTorch / NumPy / Numba / ONNX Runtime** | PyTorch 2.15.0 / NumPy 2.5.5 / Numba 0.68.1 / ONNX 1.23.2 / ONNX Runtime 1.29.0 / psutil 7.2.2 |
| **Threads configurados** | `threads_torch = 2`, `threads_interop_torch = 1`, `threads_ort = 2`, `ort_allow_spinning = 0` |

### Orçamento de qualidade

| Queda máxima | Tamanho do conjunto | Confiança |
| --- | --- | --- |
| ≤ 1,00 p.p. de macro-F1 (frente ao FP32 original, F1 = 0,9123) | 4.000 chamados (`b.verificacao()`, `seed = 43`, inéditos) | 95% (bootstrap pareado com 2.000 reamostragens + McNemar) |

**Por que esse tamanho de conjunto:** a largura do intervalo de confiança (IC) cai proporcionalmente a $1/\sqrt{n}$. No conjunto de teste padrão de 800 chamados, o IC de 95% da diferença de macro-F1 tem largura de ~2,5 p.p. — maior que o orçamento inteiro de 1,00 p.p. —, o que tornaria praticamente qualquer otimização que altere predições **INCONCLUSIVA**. Aumentar o conjunto de verificação independente para **4.000 chamados** reduz a largura do IC para ~1,0 p.p., dando poder estatístico suficiente para distinguir com 95% de confiança variantes dentro e fora do orçamento, mantendo os pares de predições fixos chamado a chamado.

---

## 2. Compressão

Todas as medições de **Memória (MB)** foram coletadas via `memoria_processo_mb()` em **processo isolado** (`medir_memoria_worker.py`), carregando apenas a variante avaliada e executando uma inferência, para que o pico de RAM (`pico_mb`) não seja contaminado por outros modelos.

| Variante | Parâmetros | Motivo (gargalo e contrato do M1) | Disco (MB) | Memória (MB) |
| --- | --- | --- | ---: | ---: |
| `pt_fp32_ref` (referência) | MLP 23,61 M params (`h=2560`), FP32 | Linha de base do M1; viola disco (≤ 30 MB) e é *memory-bound* em lote 1 | 94,45 | RSS 396,0 / Pico 396,0 |
| `pt_int8_dinamico` | `tq.quantize_dynamic({nn.Linear}, dtype=torch.qint8)` | Ataca diretamente o gargalo *memory-bound* do M1 (4× menos bytes lidos por inferência e disco ≤ 30 MB, sem retreino) | 23,64 | RSS 422,0 / Pico 491,4 |
| `pt_poda_nao_est_50` | `podar(modelo, 0.5)` — L1 não estruturado global 50% | Testar se zerar 50% dos pesos reduz disco/latência em CPU sem kernel esparso (também testa hipótese da IA) | 94,45 *(zlib: 52,20)* | RSS 397,0 / Pico 397,0 |
| `pt_poda_est_50_ft` | `podar_estruturado(0.5)` (`h: 2560→1280`, 8,53 M params) + ajuste fino (1 época, `lr=1e-4` em `X_treino`) | Remove neurônios inteiros para encolher de fato as matrizes densas; ajuste fino recupera qualidade (F1 antes do FT = 0,9120) | 34,12 | RSS 276,5 / Pico 276,5 |
| `pt_destilado_h512` | `destilar(h=512, epocas=6, T=4.0, alfa=0.7)` em `X_treino` (2,63 M params) | Redução agressiva de parâmetros (9× menor) para folga extrema em disco (≤ 30 MB) e latência na CPU modesta | 10,50 | RSS 229,0 / Pico 229,0 |
| `onnx_int8_dinamico` | ONNX `opset 17` + `ort.quantization.quantize_dynamic(QInt8)` | Combina compressão INT8 (≤ 30 MB) com runtime C++ leve, reduzindo drasticamente RAM e latência para máquina de 4 GB | 23,64 | RSS 95,8 / Pico 104,6 |
| `onnx_destilado_h512_int8` | Aluno `h=512` + ONNX `opset 17` + `QInt8` | Combinação máxima de compressão + motor para testar o limite inferior de disco, RAM e latência | 2,64 | RSS 66,8 / Pico 66,8 |

> **Observação sobre memória no PyTorch vs. ONNX Runtime:** embora `pt_int8_dinamico` reduza o arquivo em disco de 94,45 MB para 23,64 MB, sua memória de processo no PyTorch **subiu** para 422,0 MB RSS / 491,4 MB pico devido ao overhead do runtime PyTorch e dos buffers de conversão de pesos empacotados. Ao migrar para **ONNX Runtime**, a mesma quantização INT8 caiu para **95,8 MB RSS / 104,6 MB pico** — economia de **4,7× em RAM** crucial para a máquina on-premise de 4 GB.

---

## 3. Formato ou motor

**Conversão, versões e opções:**
- **Formato:** ONNX (`onnx 1.23.2`), `ir_version = 8`, `opset_version = 17`, exportação via `torch.onnx.export(..., dynamo=False, input_names=["entrada"], output_names=["logits"], dynamic_axes={"entrada": {0: "lote"}, "logits": {0: "lote"}})`. Estrutura validada com `onnx.checker.check_model` (grafo FP32 com 7 nós: `Gemm → Relu → Gemm → Relu → Gemm → Relu → Gemm`; grafo INT8 dinâmico com 27 nós após inserção de `DynamicQuantizeLinear` e `MatMulInteger`).
- **Motor:** **ONNX Runtime 1.29.0** (`CPUExecutionProvider`) com opções explícitas (`sessao_onnx(..., threads=2)`): `intra_op_num_threads = 2`, `inter_op_num_threads = 1` e `session.intra_op.allow_spinning = "0"` (evita *spin-wait* e contenção de CPU).
- **Validação de equivalência:** logits de todas as variantes comparados contra o **PyTorch FP32 original** nos **4.000 chamados** de verificação (`b.verificacao()`).

| Variante | Tolerância | `np.allclose` | Predições alteradas |
| --- | --- | :---: | --- |
| `onnx_fp32` | `atol=1e-5, rtol=1e-4` (`max_diff = 1,91e-6`) | **True** | **0 / 4.000** (0,00%) |
| `onnx_int8_dinamico` | `atol=1e-5` (`max_diff = 1,76e-1`, `mean_diff = 2,68e-2`) | False *(esperado em INT8)* | **4 / 4.000** (0,10%) |
| `pt_int8_dinamico` | `atol=1e-5` (`max_diff = 3,29e-1`, `mean_diff = 5,49e-2`) | False *(esperado em INT8)* | **11 / 4.000** (0,28%) |
| `onnx_destilado_h512_fp32` | `atol=1e-5` (`max_diff = 2,66e+0`, `mean_diff = 4,28e-1`) | False *(modelo distinto)* | **109 / 4.000** (2,73%) |
| `onnx_destilado_h512_int8` | `atol=1e-5` (`max_diff = 2,73e+0`, `mean_diff = 4,30e-1`) | False *(modelo distinto + INT8)* | **111 / 4.000** (2,78%) |

---

## 4. Ganho medido

Todas as variantes foram medidas de forma **intercalada** (5 rodadas × 40 amostras = **n = 200**, 5 aquecimentos por rodada = 25 aquecimentos) com **2 threads** (`threads_torch = 2`, `threads_ort = 2`, `allow_spinning = 0`).

### 4.1 Só o modelo (isolando a intervenção no modelo, `b.x_exemplo`, 2 threads)

| Variante | n | Aquec. | p50 (ms) | p95 (ms) | CV (%) | req/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pt_fp32_ref` (referência) | 200 | 25 | 7,12 | 9,35 | 17,5 | 140 |
| `pt_poda_nao_est_50` | 200 | 25 | 6,89 | 8,94 | 17,9 | 145 |
| `onnx_fp32` | 200 | 25 | 8,60 | 10,78 | 16,1 | 116 |
| `pt_int8_dinamico` | 200 | 25 | 2,41 | 3,83 | 31,3 | 415 |
| `pt_poda_est_50_ft` | 200 | 25 | 2,39 | 3,83 | 32,6 | 419 |
| **`onnx_int8_dinamico`** | **200** | **25** | **1,67** | **3,27** | **44,8** | **600** |
| `pt_destilado_h512` | 200 | 25 | 0,30 | 0,81 | 61,3 | 3.358 |
| `onnx_destilado_h512_fp32` | 200 | 25 | 0,25 | 0,78 | 67,1 | 4.056 |
| `onnx_destilado_h512_int8` | 200 | 25 | 0,07 | 0,12 | 35,2 | 14.782 |

### 4.2 Impacto fim a fim com `preprocess_rapido` (chamados variados `b.textos_teste`, 2 threads, intercalado)

| Variante (fim a fim) | n | Aquec. | p50 (ms) | p95 (ms) | CV (%) | req/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e_pt_fp32_rapido` | 200 | 25 | 8,74 | 12,39 | 21,6 | 114 |
| `e2e_onnx_fp32_rapido` | 200 | 25 | 10,03 | 14,52 | 21,2 | 100 |
| **`e2e_onnx_int8_rapido`** | **200** | **25** | **3,37** | **4,95** | **22,6** | **297** |
| `e2e_onnx_dest_fp32_rapido` | 200 | 25 | 2,22 | 3,63 | 30,1 | 450 |
| `e2e_onnx_dest_int8_rapido` | 200 | 25 | 1,26 | 2,21 | 30,7 | 791 |

*(Nota sobre o CV mais alto nas variantes sub-milissegundo e de 1–2 ms: em tempos muito curtos no Windows, o jitter fixo de ~0,1–0,5 ms do escalonador do SO representa uma fração percentual maior da média, elevando o CV sem invalidar ganhos de 4× a 100×. Todas as amostras brutas estão em `amostras_t2_modelos.csv` e `amostras_t2_fim_a_fim.csv`.)*

---

## 5. Não-regressão de qualidade

Referência fixa: modelo FP32 original do Trabalho 01 (`pt_fp32_ref`, **macro-F1 = 0,9123**) no conjunto de verificação (`n = 4.000`, `seed = 43`). Orçamento: queda ≤ **1,00 p.p.** no limite superior do IC de 95% (bootstrap pareado, 2.000 reamostragens).

| Variante | F1 ref. | F1 variante | Queda (p.p.) e IC 95% | McNemar p | Alteradas | Veredito |
| --- | ---: | ---: | --- | ---: | ---: | :---: |
| `onnx_fp32` | 0,9123 | 0,9123 | +0,00 `[+0,00, +0,00]` | 1,000 | 0 | **DENTRO** |
| **`onnx_int8_dinamico`** | **0,9123** | **0,9128** | **−0,05 `[−0,15, +0,05]`** | **0,625** | **4** | **DENTRO** |
| `pt_int8_dinamico` | 0,9123 | 0,9131 | −0,08 `[−0,23, +0,07]` | 0,508 | 11 | **DENTRO** |
| `pt_poda_nao_est_50` | 0,9123 | 0,9135 | −0,13 `[−0,25, −0,03]` | 0,062 | 5 | **DENTRO** |
| `pt_poda_est_50_ft` | 0,9123 | 0,9158 | −0,35 `[−0,83, +0,13]` | 0,175 | 101 | **DENTRO** |
| `pt_destilado_h512` | 0,9123 | 0,9001 | +1,21 `[+0,71, +1,70]` | < 0,001 | 109 | **INCONCLUSIVO** |
| `onnx_destilado_h512_fp32` | 0,9123 | 0,9001 | +1,21 `[+0,71, +1,70]` | < 0,001 | 109 | **INCONCLUSIVO** |
| `onnx_destilado_h512_int8` | 0,9123 | 0,8989 | +1,34 `[+0,84, +1,86]` | < 0,001 | 111 | **INCONCLUSIVO** |

- **Frase de veredito da variante escolhida (`onnx_int8_dinamico`):** *DENTRO do orçamento: com 95% de confiança, a queda de F1 é de no máximo +0,05 p.p. (orçamento: 1,00 p.p.).*
- **Frase de veredito da variante descartada (`onnx_destilado_h512_int8`):** *INCONCLUSIVO: o IC de 95% da queda (+0,84 a +1,86 p.p.) cruza o orçamento de 1,00 p.p.* (com McNemar `p < 0,001`: 78 erros exclusivos do aluno vs. 25 da referência).

### Por classe (`f1_por_classe` em n = 4.000 — variante escolhida `onnx_int8_dinamico` vs. descartada `onnx_destilado_h512_int8`)

| Classe | F1 ref. (`pt_fp32_ref`) | F1 variante (`onnx_int8_dinamico`) | F1 descartada (`onnx_destilado_h512_int8`) |
| --- | ---: | ---: | ---: |
| **P1 · crítico** | 0,9174 | **0,9169** (−0,05 p.p.) | 0,9031 (−1,43 p.p.) |
| **P2 · alto** | 0,9022 | **0,9036** (+0,14 p.p.) | 0,8843 (−1,79 p.p.) |
| **P3 · médio** | 0,9281 | **0,9281** (0,00 p.p.) | 0,9246 (−0,35 p.p.) |
| **P4 · baixo** | 0,9013 | **0,9026** (+0,12 p.p.) | 0,8833 (−1,80 p.p.) |

O olhar por classe confirma que `onnx_int8_dinamico` não esconde nenhuma regressão em **P1 · crítico** (−0,05 p.p.), enquanto a destilação `h=512` degradou justamente P1 (−1,43 p.p.), P2 (−1,79 p.p.) e P4 (−1,80 p.p.).

---

## 6. Hipótese da IA

**Registrado em (data, ferramenta/modelo):** 10/12/2026 — Gemini (Google Antigravity).

**Prompt:**
> *"Tenho um MLP PyTorch (`TartarugaNet`, 23,6M parâmetros, 94,45 MB em FP32) rodando em CPU com 2 threads e preciso reduzir o artefato em disco e dobrar a velocidade de inferência sem retreinar o modelo. Aplicar pruning não estruturado de 50% com `torch.nn.utils.prune.global_unstructured(..., L1Unstructured, amount=0.5)` e `prune.remove` resolve?"*

**Resposta (trecho relevante):**
> *"Sim, o pruning global L1 não estruturado de 50% remove metade dos pesos de menor magnitude das camadas `nn.Linear` sem necessidade de retreino, reduzindo drasticamente o tamanho do modelo salvo (~50%) e acelerando a inferência em CPU em cerca de 2× com perda mínima de acurácia."*

| Afirmação mensurável | Previsão | Medido (`pt_poda_nao_est_50`) | Veredito |
| --- | --- | --- | :---: |
| Reduz o tamanho do artefato em disco em ~50% (~47 MB) | ~47 MB em disco | **94,45 MB** (0% de redução no `state_dict` denso; 52,20 MB apenas se comprimido com `zlib`, ainda > 30 MB) | **REFUTADA** |
| Acelera a inferência em CPU em ~2× (de 7,12 ms para ~3,5 ms) | ~2,0× mais rápido | **6,89 ms** vs. 7,12 ms (**1,03×**, dentro do ruído de CV 17,9%) | **REFUTADA** |
| Perda mínima de qualidade sem retreino | Queda ≤ 1,00 p.p. | Queda **−0,13 p.p.** (IC 95% `[−0,25, −0,03]`, 5/4.000 alteradas) — **DENTRO** | **CONFIRMADA** |

**Conclusão:** **Não funcionou para performance nem para disco.** Embora a qualidade tenha se mantido intacta, o pruning não estruturado apenas grava zeros em tensores que continuam **densos** em memória e em disco. Sem um kernel esparso de CPU (inexistente no `nn.Linear` padrão do PyTorch), a multiplicação de matrizes executa exatamente os mesmos FLOPs e lê os mesmos 94,45 MB de RAM (RSS 397,0 MB), resultando em ganho nulo de latência (1,03×). A hipótese da IA confundiu *esparsidade teórica* com *redução real de bytes e operações* — erro evitado apenas pela medição empírica.

---

## 7. Decisão para o Trabalho 03

**Variante escolhida:** **`onnx_int8_dinamico`** (`artefatos/tartaruga_int8.onnx` executado no **ONNX Runtime 1.29.0** com `intra_op_num_threads=2`, `inter_op_num_threads=1` e `allow_spinning=0`).

**Ganho, veredito e risco:**
- **Ganho:** reduz o modelo em disco de **94,45 MB → 23,64 MB** (cumpre ≤ 30 MB), corta a memória do processo de **396,0 MB → 95,8 MB RSS / 104,6 MB pico** (4,1× menor, ideal para 4 GB RAM on-premise) e acelera o modelo em **4,26×** (p50 de **7,12 ms → 1,67 ms**, p95 = **3,27 ms**, **600 req/s** só modelo). No fluxo fim a fim com `preprocess_rapido` (2 threads), já reduz o p50 de 11,39 ms → **3,37 ms** (custo mensal no pico cai para **US$ 140/mês**, já dentro de US$ 150).
- **Veredito de qualidade:** **DENTRO do orçamento** com ampla margem (queda máxima de +0,05 p.p. com 95% de confiança, McNemar `p = 0,625`, apenas 4/4.000 predições alteradas, F1 de P1 = 0,9169 vs. 0,9174).
- **Risco:** baixo. Não exige retreino nem mudança de arquitetura, preserva a distribuição de logits com erro médio de 0,027 e depende apenas do ONNX Runtime (motor único padrão de mercado).
- **Sobre as variantes que estouraram/cruzaram o orçamento (`pt_destilado_h512`, `onnx_destilado_h512_fp32` e `onnx_destilado_h512_int8`):** para adotar `onnx_destilado_h512_int8` (2,64 MB, 0,07 ms), o cliente teria de **aceitar formalmente ampliar o orçamento de qualidade** de 1,00 p.p. para **≥ 2,00 p.p.** (incluindo queda de −1,43 p.p. em chamados críticos P1) ou financiar um novo ciclo de destilação com aluno maior (ex.: `h=768` ou `1024`) para revalidação no conjunto de 4.000 chamados.

**O que a medição não permite afirmar:**
1. **Desempenho sob carga concorrente real (malha aberta):** todas as medições foram seriais (1 requisição por vez); o comportamento de fila, omissão coordenada, disputa pelo GIL no pré-processamento e p99 sob 400 req/s (e cenários de pico) serão medidos no **Trabalho 03**.
2. **Ganho do pré-processamento compilado (Numba/FNV-1a) e micro-batching:** no fluxo fim a fim com `preprocess_rapido`, o p95 ficou em **4,95 ms** (> 4,00 ms) porque o pré-processamento em Python ainda consome ~1,7 ms; otimizações de sistema, pré-processamento e lote ficam para o Trabalho 03.
3. **Diferenças de hardware real on-premise:** embora tenhamos limitado a 2 threads, a frequência/cache/largura de banda do i5-12400F difere de uma VM on-premise real de 2 vCPU, exigindo revalidação final no servidor do cliente.

---

### Arquivos entregues na pasta `entrega-2/` e como reproduzir

- Código: `intervencoes_modelo.py`, `medir_memoria_worker.py`, `tartaruga.py`, `coleta.py`, `requirements.txt`, `requirements_freeze.txt`.
- Dados brutos: `amostras_t2_modelos.csv`, `amostras_t2_fim_a_fim.csv`, `resultados_t2.json`, e predições em `artefatos/predicoes_*.csv`.
- Artefatos: `modelo.pt` (referência T1) e `artefatos/tartaruga_int8.onnx` (variante escolhida, 23,64 MB).

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r entrega-2\requirements.txt
python entrega-2\intervencoes_modelo.py
```
