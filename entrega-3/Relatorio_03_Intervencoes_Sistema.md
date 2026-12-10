# Relatório 03 - Intervenções de sistema

| Campo | Preencher |
| --- | --- |
| **Grupo (até 3 nomes)** | *(Preencher com os nomes dos integrantes)* |
| **Repositório ou zip** | *(Preencher com a URL do repositório ou nome do arquivo .zip)* |
| **Data** | 10/12/2026 |

---

## 0. Síntese para o cliente

Com a demanda de pico multiplicada por 4× (**400 → 1.600 req/s**) e o mesmo teto de custo (**≤ US$ 150/mês**, o que permite no máximo **2 réplicas** de 2 vCPU a US$ 70,08/mês = US$ 140,16/mês), cada réplica precisa sustentar **≥ 800 req/s** com **p95 ≤ 4,00 ms**.

- **O que a intervenção de sistema ganhou:** implementamos um servidor de **lote dinâmico** (`ServidorLoteDinamico`, `N = 4`, `T = 1,5 ms`) com pré-processamento na chegada (sobreposto à espera), 8 workers concorrentes e ajuste de paralelismo do motor (`intra_op_num_threads = 2` vs. `1`). Sob carga concorrente em malha aberta (`carga_aberta`, Poisson), a vazão máxima de uma réplica saltou de **392 req/s** (baseline T2 sem lote, já com `p95 = 59,86 ms` a 400 req/s) para **705 req/s** (**+80%**), sustentando **599 req/s** estáveis (`p50 = 10,73 ms`, `p95 = 24,25 ms`, `p99 = 29,02 ms`) e preservando integralmente a qualidade (**DENTRO do orçamento**, queda máxima de **+0,05 p.p.** no IC 95%).
- **Veredito honesto frente ao novo contrato de 1.600 req/s:** mantendo `preprocess_rapido` em Python puro (1 processo, sob GIL) e rodando no Windows (timer de sistema de ~15,6 ms que infla timeouts curtos do `Condition.wait`), o sistema **cumpre Artefato (23,64 MB ≤ 30 MB) e Qualidade (+0,05 p.p. ≤ 1,00 p.p.)**, mas **ainda não fecha p95 ≤ 4,00 ms sob carga aberta nem 800 req/s com folga por réplica** (satura em 705 req/s devido ao GIL no `preprocess_rapido` de 0,88 ms).
- **Caminho recomendado para produção:** manter `tartaruga_int8.onnx` + ONNX Runtime (`threads = 2`) com lote dinâmico em **Linux** (timer sub-milissegundo) e **2 processos worker por réplica** (ou migração do pré-processamento para `preprocess_numba` com retreino + revalidação de F1), removendo o teto serial do GIL para atingir ≥ 800 req/s por réplica dentro de US$ 140/mês.

---

## 1. Ponto de partida

Partimos exatamente da variante vencedora do Trabalho 02: **`preprocess_rapido`** (cache de memoização aquecido, `p50 = 0,88 ms`, `p95 = 1,32 ms` em chamados variados) + **`tartaruga_int8.onnx`** (23,64 MB, RSS 95,8 MB) no **ONNX Runtime 1.29.0** com `intra_op_num_threads = 2`, `inter_op_num_threads = 1` e `allow_spinning = 0`.

| Variante do Trabalho 02 | p95 (ms) | req/s | Qualidade (pior caso) | Demanda de pico |
| --- | ---: | ---: | --- | --- |
| `preprocess_rapido` + `tartaruga_int8.onnx` (ORT 1.29.0, 2 threads) | 4,95 (fim a fim, T2) / 1,77 (só modelo, lote 1) | 297 (fim a fim, T2) / 1.323 (só modelo, lote 1) | Queda máx. **+0,05 p.p.** (IC 95% `[−0,15, +0,05]`, $n = 4.000$) — **DENTRO** | **1.600 req/s** (4× o pico inicial; ≥ 800 req/s por réplica em 2 réplicas para custo ≤ US$ 150/mês) |

### Ficha de ambiente

| Item | Valor |
| --- | --- |
| **Onde foi medido (máquina própria ou Colab)** | Máquina própria (desktop local, limitada a 2 threads para simular alvo on-premise 2 vCPU / 4 GB) |
| **CPU (modelo, núcleos lógicos)** | 12th Gen Intel(R) Core(TM) i5-12400F — 6 núcleos físicos, 12 lógicos (2500 MHz base; SIMD: SSE42, AVX, F16C, FMA3, AVX2) |
| **Memória RAM** | 23,8 GB total (alvo on-premise: 4 GB; processo ONNX INT8 usa 95,8 MB RSS / 104,6 MB pico) |
| **Sistema operacional** | Windows-11-10.0.26300-SP0 |
| **Python** | 3.13.14 |
| **PyTorch / NumPy / Numba / ONNX Runtime** | PyTorch 2.15.0 / NumPy 2.5.5 / Numba 0.68.1 / ONNX 1.23.2 / ONNX Runtime 1.29.0 / psutil 7.2.2 |
| **Threads configurados** | `threads_torch = 2`, `threads_interop_torch = 1`, `threads_ort = 2`, `ort_allow_spinning = 0` |

---

## 2. Lote e ponto de operação

Curva medida com `curva_lote` sobre `tartaruga_int8.onnx` (ONNX Runtime, 2 threads, `n = 100` por lote, 10 aquecimentos).

**Regra de composição fim a fim:** o pré-processamento (`preprocess_rapido`, `p50 = 0,88 ms`, `p95 = 1,32 ms`) ocorre **na chegada** de cada requisição (sobreposto à espera de formação do lote para os itens `1..B−1`; o último item chega após a espera `(B − 1) / λ` e precisa concluir seu pré-processamento antes da inferência em lote). Assim, para a taxa de chegada por réplica **λ = 800 req/s** (2 réplicas para 1.600 req/s dentro de US$ 150/mês):

$$\text{espera}(B) = \frac{B - 1}{\lambda} \times 1000 \text{ ms}, \qquad \text{p95}_{\text{fim a fim}}(B) = \text{espera}(B) + \text{p50}_{\text{preproc}} + \text{p95}_{\text{modelo}}(B)$$

| Lote ($B$) | p50 (ms) | p95 (ms) | ms/item | req/s | Espera de formação (ms, $\lambda = 800$) | p95 fim a fim (ms) | Cabe (≤ 4,00 ms)? |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **1** | 0,76 | 1,77 | 0,756 | 1.323 | 0,00 | **2,65** | **SIM** |
| **2** | 0,84 | 2,05 | 0,422 | 2.372 | 1,25 | 4,18 *(3,56 a λ=1600)* | NÃO *(SIM a λ=1600)* |
| **4** | 0,97 | 2,28 | 0,242 | 4.131 | 3,75 | 6,90 | NÃO |
| **8** | 2,07 | 4,17 | 0,259 | 3.860 | 8,75 | 13,79 | NÃO |
| **16** | 1,75 | 3,47 | 0,110 | 9.120 | 18,75 | 23,09 | NÃO |
| **32** | 2,63 | 4,82 | 0,082 | 12.167 | 38,75 | 44,45 | NÃO |
| **64** | 5,05 | 7,30 | 0,079 | 12.668 | 78,75 | 86,93 | NÃO |
| **128** | 9,14 | 12,20 | 0,071 | 14.009 | 158,75 | 171,82 | NÃO |
| **256** | 17,32 | 21,15 | 0,068 | 14.782 | 318,75 | 340,77 | NÃO |

**Joelho (definição numérica):** **`B = 32`**. Definimos o joelho como o maior lote em que dobrar $B$ ainda entrega ganho marginal ≥ 15% em `ms/item`: de `B = 1` até `B = 32`, o custo por item cai **9,2×** (`0,756 → 0,082 ms/item`, pois os 23,64 MB de pesos INT8 passam a ser amortizados por todo o lote). A partir de `B = 32 → 64`, o ganho em `ms/item` despenca para apenas **3,7%** (`0,082 → 0,079 ms/item`) enquanto a latência p95 cresce linearmente (`4,82 → 7,30 → 12,20 → 21,15 ms`), marcando a transição de *memory-bound* para *compute-bound*.

**Ponto de operação e justificativa:**
- Analiticamente sob $\lambda = 800\text{ req/s}$, **`B = 1`** é o único lote estático cujo `p95` fim a fim cabe em `≤ 4,00 ms` (`2,65 ms`), mas **em carga concorrente real sem lote** a fila explode já a 300–400 req/s (Seção 4).
- Por isso, configuramos **lote dinâmico com `N = 4` e `T = 1,5 ms`**: `T = 1,5 ms` é justificado pelo SLO (`T + p50_preproc + p95_modelo(4) = 1,50 + 0,88 + 2,28 = 4,66 ms`, ou `3,92 ms` em `B = 2`), limitando a espera quando o tráfego é baixo e amortizando a leitura dos pesos (`0,242 ms/item`, **4.131 req/s** no modelo) quando o tráfego sobe.

---

## 3. Intervenção escolhida

**Intervenção:** **Servidor de Lote Dinâmico (`ServidorLoteDinamico`, `N = 4`, `T = 1,5 ms`, 8 workers) + ajuste do paralelismo intra-op do ONNX Runtime (`intra_op_num_threads = 2` vs. `1`)**, mantendo o pré-processamento `preprocess_rapido` na chegada.

**Efeito medido (sob carga aberta Poisson, `carga_aberta`):**
- Frente ao **baseline T2 sem lote** (`1 worker, 2 threads`), que saturou em **392 req/s** com `p95 = 59,86 ms` e `p99 = 74,74 ms` a 400 req/s, o lote dinâmico (`N = 4, T = 1,5 ms, 8 workers, 2 threads`) sustentou **599 req/s** com `p50 = 10,73 ms`, `p95 = 24,25 ms` e `p99 = 29,02 ms` (redução de **3,5×** no p95 a 400 req/s: `59,86 → 16,81 ms`), atingindo vazão de pico de **705 req/s** (**+80%** sobre o baseline).
- Reduzir `intra_op_num_threads` de `2` para `1` **piorou drasticamente** a saturação: a 600 req/s o p95 saltou de **24,25 ms para 270,50 ms** e a vazão máxima caiu de **705 para 585 req/s**, provando que o ONNX Runtime (que solta o GIL em C++) aproveita os 2 núcleos ao processar o lote.
- *Efeito de plataforma observado (Windows):* em taxas baixas (100–200 req/s), o `p50` ficou em 9,6–11,6 ms (acima dos `T = 1,5 ms` configurados) devido à granularidade padrão do timer do Windows (~15,6 ms no `Condition.wait(timeout=...)`); ao subir para 400 req/s, o lote encheu para `3,52` itens antes do timeout e o `p50` **caiu** para `8,48 ms`.

**Limite explicado (Lei de Little e Lei de Amdahl):**
- **Lei de Amdahl + GIL:** embora o modelo em lote 4 suporte **4.131 req/s** (`0,242 ms/item`), o `preprocess_rapido` (`p50 = 0,88 ms`) roda em Python puro **segurando o GIL**. Pela Lei de Amdahl, essa parcela serial em Python impõe um teto teórico absoluto de $1000 / 0,88 \approx 1.136\text{ req/s}$ em 1 processo — e somada à coordenação de threads, fila e gerador no mesmo processo, impõe o teto empírico medido de **~705 req/s**.
- **Lei de Little ($L = \lambda \times W$):** a 600 req/s com `W_p50 = 10,73 ms`, o sistema mantém $L = 600 \times 0,01073 \approx 6,4$ requisições em voo (estável dentro dos 8 workers). A 800 req/s ($\lambda > \mu_{\max} = 705\text{ req/s}$, utilização $\rho > 100\%$), a fila cresce sem limite e `p95` explode para **897,84 ms**.

---

## 4. Medição sob carga

**Gerador:** `carga_aberta` do `tartaruga.py` — **gerador de malha aberta** com chegadas de **Poisson** (`poisson=True`), rodando localmente no mesmo processo em `ThreadPoolExecutor` sobre `b.textos_teste` em rodízio, com `aquecimento_s = 1,0 s` e `duracao_s = 5,0 s` por taxa (`n` variando de **489 a 4.078** requisições por taxa). Amostras brutas em `amostras_t3_carga_aberta.csv`.

### 4.1 Baseline T2 (sem lote dinâmico, 1 worker, `threads_ort = 2`)

| Taxa alvo | n | p50 (ms) | p95 (ms) | p99 (ms) | CV (%) | Vazão atendida (req/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 req/s | 489 | 3,24 | 6,89 | 9,18 | 41,4 | 98 |
| 200 req/s | 981 | 4,51 | 18,96 | 26,11 | 81,7 | 196 |
| 300 req/s | 1.431 | 4,87 | 33,49 | 91,14 | 158,9 | 287 |
| 400 req/s | 1.961 | 11,69 | 59,86 | 74,74 | 94,1 | 392 |

### 4.2 Intervenção escolhida: Lote Dinâmico (`N = 4`, `T = 1,5 ms`, 8 workers, `threads_ort = 2`)

| Taxa alvo | n | p50 (ms) | p95 (ms) | p99 (ms) | CV (%) | Vazão atendida (req/s) | Lote médio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 req/s | 489 | 11,57 | 19,74 | 21,73 | 44,7 | 98 | 2,02 |
| 200 req/s | 981 | 9,60 | 18,43 | 21,22 | 47,1 | 196 | 2,87 |
| 400 req/s | 1.961 | 8,48 | 16,81 | 19,92 | 45,9 | 393 | 3,52 |
| **600 req/s** | **2.992** | **10,73** | **24,25** | **29,02** | **50,7** | **599** | **3,84** |
| 800 req/s *(saturado)* | 4.078 | 503,07 | 897,84 | 943,47 | 43,6 | **705** | 4,00 |

### 4.3 Comparação de threads do motor (`N = 4`, `T = 1,5 ms`, 8 workers, `threads_ort = 1`)

| Taxa alvo | n | p50 (ms) | p95 (ms) | p99 (ms) | CV (%) | Vazão atendida (req/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 req/s | 981 | 10,55 | 20,32 | 22,76 | 45,6 | 196 |
| 400 req/s | 1.961 | 10,23 | 22,65 | 37,95 | 55,6 | 393 |
| 600 req/s *(saturado)* | 2.992 | 161,26 | 270,50 | 290,44 | 33,9 | 580 |
| 800 req/s *(saturado)* | 4.078 | 1.398,97 | 2.264,36 | 2.322,05 | 43,0 | 585 |

**Omissão coordenada:** tratada nativamente pelo gerador `carga_aberta`, que agenda todas as chegadas de Poisson previamente e mede a latência de cada pedido a partir do **instante em que ele deveria ter chegado** (e não quando começou a ser atendido), registrando também o `atraso_gerador_p99_ms` (que permaneceu entre 1,5 e 5,3 ms na intervenção de `2 threads`, confirmando que a explosão a 800 req/s é fila real do serviço, não do gerador).

**Utilização alvo (folga):** **≤ 70%–75%** da capacidade de saturação (`705 req/s`), o que corresponde a operar com folga em até **~500–530 req/s por processo** (acima de ~85% — como em 600 → 800 req/s — a fila cresce hiperbolicamente conforme $\rho / (1 - \rho)$).

---

## 5. Qualidade preservada

Verificação executada nos **4.000 chamados** independentes de `b.verificacao()` (`seed = 43`), comparando `tartaruga_int8.onnx` em **lote 1 vs. lote 4** e contra a **referência fixa FP32** do Trabalho 01 (`macro-F1 = 0,9123`).

| Comparação | Predições alteradas | Queda (p.p.) e IC 95% | Veredito |
| --- | ---: | --- | :---: |
| `onnx_int8 (lote=1)` vs. `onnx_int8 (lote=4)` | **6 / 4.000** (0,15%) | +0,08 `[−0,02, +0,20]` (McNemar `p = 0,375`) | **DENTRO** |
| `ref FP32` vs. `onnx_int8 (lote=1)` | **6 / 4.000** (0,15%) | −0,10 `[−0,23, +0,00]` (McNemar `p = 0,219`) | **DENTRO** |
| **`ref FP32` vs. `onnx_int8 (lote=4)` (config. final)** | **4 / 4.000** (0,10%) | **−0,03 `[−0,13, +0,05]`** (McNemar `p = 1,000`) | **DENTRO** |

- **Por que houve 6 divergências entre `lote = 1` e `lote = 4` (`max_diff = 0,232`):** o grafo INT8 dinâmico usa `DynamicQuantizeLinear`, que calcula a escala de quantização das ativações sobre o tensor `[B, dim]` do lote inteiro. Apesar dessa variação numérica esperada entre `B = 1` e `B = 4`, a qualidade final em `lote = 4` (**macro-F1 = 0,9125**) ficou **DENTRO do orçamento** (pior caso do IC 95%: **+0,05 p.p.** ≤ 1,00 p.p.), preservando todas as classes: **P1 = 0,9179** (ref. 0,9174), **P2 = 0,9026** (0,9022), **P3 = 0,9281** (0,9281), **P4 = 0,9016** (0,9013). Não houve retreino.

---

## 6. Hipótese sugerida por IA

**Registrado em (data, ferramenta/modelo):** 10/12/2026 — Gemini (Google Antigravity).

**Prompt:**
> *"Para atender o pico de 1.600 req/s em 2 réplicas de 2 vCPU (800 req/s por réplica) no Tartaruga (`preprocess_rapido` em Python + `tartaruga_int8.onnx`), basta servir com `ThreadPoolExecutor(max_workers=8)` sem batching e subir `intra_op_num_threads` do ONNX Runtime para 4?"*

**Resposta (trecho relevante):**
> *"Sim. Aumentar para 8 threads no servidor e configurar `intra_op_num_threads=4` no ONNX Runtime permite processar múltiplas requisições em paralelo e acelerar cada inferência individual, elevando a vazão para ~800 req/s por réplica sem a complexidade de implementar lote dinâmico."*

| Afirmação mensurável | Previsão | Medido (`hipotese_ia_sem_lote_8w_4thr`) | Veredito |
| --- | --- | --- | :---: |
| Sustenta 800 req/s por réplica com latência estável | ~800 req/s dentro de 4 ms | Saturou em **598 req/s**; a 800 req/s colapsou para **p50 = 1.354 ms / p95 = 1.962 ms** | **REFUTADA** |
| Supera ou iguala o lote dinâmico a 600 req/s sem complexidade extra | p95 menor que com lote | A 600 req/s: **p95 = 50,81 ms, p99 = 86,15 ms** (vs. **24,25 ms / 29,02 ms** com lote dinâmico `N=4, 2 threads`) | **REFUTADA** |
| `intra_op_num_threads = 4` em 2 vCPU melhora a latência sob concorrência | Menor latência e menos fila | Gerou **oversubscription** (8 workers × 4 threads ORT disputando CPU) + disputa pelo GIL (`atraso_gerador_p99` subiu para 18,6–39,5 ms) | **REFUTADA** |

**Conclusão:** **Refutada.** Sem batching, cada requisição lê os 23,64 MB de pesos INT8 individualmente e 8 workers × 4 threads do ORT causam contenção severa de CPU e GIL, saturando em 598 req/s (menos que os 705 req/s do lote dinâmico com apenas 2 threads) e com p95/p99 mais que o dobro piores a 600 req/s.

---

## 7. Recomendação

Quadro **Contrato × Resultado medido** (cenário medido em bancada: 1 processo Python com `preprocess_rapido` + `tartaruga_int8.onnx` + `ServidorLoteDinamico(N=4, T=1,5 ms)`, `threads_ort = 2`, 8 workers):

| Dimensão | Alvo (Black Friday 4×) | Medido (1 réplica / processo) | Cumpre? |
| --- | --- | --- | :---: |
| **Latência p95 (ms)** | ≤ 4,00 ms | 2,65 ms (lote 1 analítico) / **16,81–24,25 ms** (carga aberta 400–600 req/s no Windows) | **NÃO** *(sob carga no Windows)* |
| **Throughput (req/s)** | ≥ 1.600 req/s (≥ 800/réplica em 2 réplicas) | **705 req/s** pico (**~500 req/s** com folga de 70%) por processo | **NÃO** *(exigiria 3–4 réplicas = US$ 210–280 > US$ 150)* |
| **Qualidade (queda de F1, pior caso do IC)** | ≤ 1,00 p.p. (IC 95%, $n = 4.000$) | **+0,05 p.p.** (queda pontual −0,03 p.p., McNemar `p = 1,000`) | **SIM** |
| **Artefato (MB)** | ≤ 30,00 MB | **23,64 MB** (RAM: 95,8 MB RSS / 104,6 MB pico) | **SIM** |

**Configuração final recomendada:**
- **Modelo e motor:** `artefatos/tartaruga_int8.onnx` (23,64 MB) no ONNX Runtime 1.29.0 (`intra_op_num_threads = 2`, `inter_op_num_threads = 1`, `allow_spinning = 0`) com **lote dinâmico (`N = 4`, `T = 1,5 ms`)** e pré-processamento na chegada.
- **Para fechar 100% do contrato de 1.600 req/s em ≤ US$ 150/mês (2 réplicas de 2 vCPU):** implantar em **Linux** (eliminando o piso de ~10–15 ms do timer do Windows) e remover o gargalo serial do GIL no pré-processamento executando **2 processos worker por réplica** (totalizando 4 processos × ~96 MB = ~384 MB de RAM, < 10% dos 4 GB disponíveis) **ou** migrando para **`preprocess_numba`** (FNV-1a compilado, ~0,15 ms por chamado, exigindo retreino e nova validação de F1 no conjunto de 4.000 chamados).

**Premissas:**
- Instância de referência de 2 vCPU a US$ 0,096/h (730 h/mês = US$ 70,08/réplica → máximo de 2 réplicas para teto de US$ 150/mês).
- Cache de memoização do `preprocess_rapido` aquecido e dados sem acentos (limitação conhecida da bancada).
- Utilização alvo de 70–75% para absorver rajadas de Poisson sem explosão de fila.

**O que ficou de fora e por quê:**
- **Servidor HTTP multiprocesso em Linux e `preprocess_numba`:** mantivemos o escopo enxuto (uma intervenção bem medida no mesmo ambiente Windows dos Trabalhos 01 e 02, sem retreino que mudasse o hash de features), deixando a implantação multiprocesso em contêiner Linux e/ou retreino com Numba como próximo passo imediato para produção.
- **Busca com Optuna (opcional):** priorizamos a exploração sistemática e interpretável da curva de lote completa (1 a 256) e dos perfis de carga aberta com 1, 2 e 4 threads.

---

### Arquivos entregues na pasta `entrega-3/` e como reproduzir

- Código: `intervencoes_sistema.py`, `tartaruga.py`, `coleta.py`, `requirements.txt`, `requirements_freeze.txt`.
- Dados brutos: `amostras_t3_carga_aberta.csv` e `resultados_t3.json`.
- Artefatos: `modelo.pt` e `artefatos/tartaruga_int8.onnx`.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r entrega-3\requirements.txt
python entrega-3\intervencoes_sistema.py
```
