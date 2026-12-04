# Relatório 01 - Diagnóstico

| Campo | Preencher |
| --- | --- |
| **Grupo (até 3 nomes)** | *(Preencher com os nomes dos integrantes)* |
| **Repositório público ou zip** | *(Preencher com a URL do repositório ou nome do arquivo .zip)* |
| **Data** | 03/12/2026 |

---

## 0. Síntese para o cliente

**O sistema NÃO cumpre o contrato.** Em medições reproduzíveis ($n = 200$, 20 aquecimentos) na máquina de bancada, o Tartaruga em produção viola **quatro das cinco dimensões** acordadas com o fornecedor:

- **Latência p95 fim a fim:** **19,63 ms** em chamados variados (**21,76 ms** no chamado repetido `b.exemplo`), quase **5× acima** do limite contratual de ≤ 4,00 ms.
- **Throughput (1 réplica, serial `1000/p50`):** **63 req/s** em chamados variados (**55 req/s** no repetido), mais de **6× abaixo** do mínimo de ≥ 400 req/s.
- **Artefato em disco:** **94,45 MB** (`state_dict` FP32, 23,61 M parâmetros), **3,1× acima** do teto de ≤ 30,00 MB.
- **Custo mensal no pico (400 req/s):** exige **7 réplicas** (**US$ 491/mês** em chamados variados; 8 réplicas / **US$ 561/mês** no repetido), **3,3× acima** do orçamento de ≤ US$ 150/mês.
- **Qualidade (referência baseline):** macro-F1 de **0,9152** no teste ($n = 800$) e **0,9123** no conjunto de verificação ($n = 4.000$), usada como linha de base (queda de 0,00 p.p.).

**Onde está o gargalo e com que evidência:** o diagnóstico por cronômetro intercalado, `cProfile` e confirmação por ablação (mock de componentes) mostra que **o gargalo é dividido quase igualmente entre dois componentes**:

1. **Inferência da rede MLP (`TartarugaNet`, `torch._C._nn.linear`):** representa **~42% a 54%** do tempo total (p50 isolado de 7,67 ms; remoção por ablação reduz p50 de 15,70 ms para 7,16 ms, ganho de 2,19×), pois cada inferência com lote 1 lê 94,45 MB de pesos FP32 da memória (limitado por banda de memória).
2. **Pré-processamento em Python (`preprocess_lento`):** representa **~37% a 48%** do tempo total (p50 isolado de 6,81 ms; remoção por ablação reduz p50 de 15,70 ms para 8,17 ms, ganho de 1,92×), sendo **83,0%** desse tempo concentrado no laço de cálculo de `hashlib.md5` por n-grama (5.730 chamadas de `md5`/`hexdigest`/`encode` por chamado).

Pela **Lei de Amdahl**, otimizar apenas um dos dois componentes impõe um teto de ganho de ~1,9× a 2,2× — **matematicamente insuficiente** para sair de ~20 ms e atingir ≤ 4 ms. Cumprir o contrato exigirá atacar **ambos** nas próximas entregas (pré-processamento e compressão/runtime do modelo).

---

## 1. Contrato

| Dimensão | Alvo | Justificativa (necessidade do cliente) |
| --- | --- | --- |
| **Latência p95** | ≤ 4,00 ms (fim a fim, no servidor) | Triagem síncrona na abertura de chamados; a cauda (p95) controla a percepção de lentidão do atendente e impede acúmulo de fila em picos. |
| **Throughput** | ≥ 400 req/s (1 réplica, `1000 / p50`) | Capacidade serial mínima de uma réplica para absorver a demanda de pico do cliente (400 req/s) sem multiplicar instâncias. |
| **Custo mensal** | ≤ US$ 150,00/mês (no pico de 400 req/s) | Com instância de referência de 2 vCPU a US$ 0,096/h (730 h/mês ≈ US$ 70,08/réplica), o teto permite no máximo 2 réplicas para sustentar o pico. |
| **Artefato em disco** | ≤ 30,00 MB | Viabilizar deploy rápido, baixo tempo de *cold start* em contêineres e menor pressão de memória RAM em réplicas de CPU. |
| **Qualidade** | Queda de macro-F1 ≤ 1,00 p.p. | Preservar a acurácia de priorização (especialmente chamados críticos P1), evitando que ganhos de velocidade degradem o atendimento. |

**Orçamento de qualidade (declarado antes de otimizar):**

- **Métrica principal:** queda de **macro-F1 ≤ 1,00 ponto percentual (p.p.)** em relação ao modelo baseline FP32 (**macro-F1 = 0,9123**), avaliada pelo limite superior do **intervalo de confiança pareado de 95% via bootstrap** (2.000 reamostragens) e acompanhada do **teste exato de McNemar** (`veredito_qualidade`).
- **Conjunto de verificação:** `b.verificacao()` com **4.000 chamados** sintéticos independentes (`seed = 43`, nunca vistos no treino), pois com apenas 800 chamados de teste o IC de 95% tem largura ~2,5 p.p. (maior que o próprio orçamento, tornando comparações inconclusivas).
- **Guarda por classe:** acompanhar também o F1 individual de **P1 · crítico** (baseline = **0,9174** na verificação; **0,9063** no teste) para garantir que uma variação pequena na média não esconda regressão em incidentes críticos.

---

## 2. Baseline

### Ficha de ambiente

| Item | Valor |
| --- | --- |
| **Onde foi medido (máquina própria ou Colab)** | Máquina própria (desktop local) |
| **CPU (modelo, núcleos lógicos)** | 12th Gen Intel(R) Core(TM) i5-12400F — 6 núcleos físicos, 12 núcleos lógicos (freq. base reportada 2500 MHz; SIMD: SSE42, AVX, F16C, FMA3, AVX2) |
| **Memória RAM** | 23,8 GB total (RSS do processo após preparo: 842,5 MB; pico: 953,2 MB) |
| **Sistema operacional** | Windows-11-10.0.26300-SP0 |
| **Python** | 3.13.14 |
| **PyTorch / NumPy / Numba / ONNX Runtime** | PyTorch 2.15.0 / NumPy 2.5.5 / Numba 0.68.1 / ONNX 1.23.2 / ONNX Runtime 1.29.0 / psutil 7.2.2 |
| **Threads configurados** | `torch.get_num_threads() = 6`, `torch.get_num_interop_threads() = 6` (CPU ocupada no início: 11,0%) |

### Medições

| Variante | n | Aquec. | p50 (ms) | p95 (ms) | CV (%) | req/s (1000/p50) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_repetido` (`b.exemplo`, 2.174 chars) | 200 | 20 | 18,30 | 21,76 | 13,6 | 54,65 (≈ 55) |
| `baseline_variado` (`b.textos_teste`, 911–2.566 chars) | 200 | 20 | 15,96 | 19,63 | 15,9 | 62,65 (≈ 63) |

**Por que medimos as duas variantes (repetido vs. variado):**

- **`baseline_repetido` (`b.exemplo`):** isola o **ruído da máquina** (escalonador do SO, coleta de lixo do Python, variação térmica/turbo da CPU), pois o texto de entrada é constante (2.174 caracteres, contendo bloco de log). Apresentou CV menor (**13,6%**), porém latência absoluta mais alta porque `b.exemplo` é mais longo que a mediana do conjunto de teste (1.784 caracteres).
- **`baseline_variado` (`b.textos_teste`):** mede simultaneamente o ruído de máquina **e a cauda induzida pelos dados** (70% dos chamados contêm logs extensos e 30% são curtos, variando de 911 a 2.566 caracteres, com p95 de comprimento em 2.321 caracteres). Por isso o CV sobe para **15,9%**, mas esta variante representa fielmente o tráfego real de produção para o veredito contratual.
- Usamos **$n = 200$** (acima do mínimo de 100 exigido e alinhado à regra prática $n \ge 200$ para estimativa estável de p95) com **20 chamadas de aquecimento** descartadas.

**Veredito contra o contrato (chamados variados):**

| Dimensão | Medido | Alvo | Veredito |
| --- | ---: | ---: | :---: |
| p95 fim a fim | 19,63 ms | ≤ 4,00 ms | **VIOLA** |
| Throughput (1 réplica) | 63 req/s | ≥ 400 req/s | **VIOLA** |
| Artefato em disco | 94,45 MB | ≤ 30,00 MB | **VIOLA** |
| Queda de macro-F1 | 0,00 p.p. | ≤ 1,00 p.p. | **ATENDE** |
| Custo mensal (7 réplicas) | US$ 491 | ≤ US$ 150 | **VIOLA** |

**Arquivo com todas as amostras:** `amostras_baseline.csv` (e `amostras_profiling_ablacao.csv` para as medições de profiling, ablação e hipótese da IA).

---

## 3. Suposição prévia

**Apostamos que o gargalo é:** a inferência da rede neural MLP (`TartarugaNet`) em CPU, executada em precisão FP32 e em modo `.train()`.

**Porque:** o modelo possui **23,61 milhões de parâmetros** (~94,45 MB em FP32), e em inferência de amostra única (*batch = 1*) cada chamada precisa ler dezenas de megabytes de pesos da DRAM pela largura de banda da CPU (*memory-bound*), além de o método `responder_baseline` deixar o modelo em modo `self.modelo.train()` sem `torch.no_grad()`, construindo grafo de autograd desnecessário a cada requisição. Esperávamos que o pré-processamento textual em Python fosse secundário (< 20% do tempo) frente à multiplicação de matrizes de 23,6 M parâmetros.

---

## 4. Profiling e teto de Amdahl

### 4.1 Decomposição por componente (cronômetro intercalado, 5 rodadas × 40 amostras = 200 amostras/componente em `b.exemplo`)

| Componente | Tempo p50 (ms) | Fração *p* | Teto de Amdahl `1/(1-p)` |
| --- | ---: | ---: | ---: |
| `modelo_train_forward` (`TartarugaNet` FP32) | 7,67 | 0,421 (42,1%) | **1,73×** |
| `preprocess_lento` (normalização + n-gramas MD5) | 6,81 | 0,374 (37,4%) | **1,60×** |
| `conversao_tensor` (`torch.tensor([vet])`) | 0,14 | 0,008 (0,8%) | **1,01×** |
| `pos_processamento_argmax` (`argmax().item()`) | 0,004 | 0,0002 (0,02%) | **1,00×** |
| *Overhead de composição / localidade de cache / GC* | *3,58* | *0,197 (19,7%)* | — |
| **Serviço fim a fim (`responder_baseline`)** | **18,20** | **1,000 (100%)** | — |

> **Observação sobre a diferença entre a soma das partes (14,62 ms) e o fim a fim (18,20 ms):** quando cada componente é medido isoladamente em laço apertado, os pesos do modelo permanecem mais quentes na hierarquia de memória e há menor pressão de alocação/GC; no fluxo fim a fim, `preprocess_lento` aloca milhares de strings e objetos Python imediatamente antes do forward de 94 MB, degradando a localidade de cache. Na verificação por ablação (Seção 5), onde os componentes são removidos dentro do próprio fluxo, a soma das frações implícitas fecha com precisão de ~2%.

### 4.2 Profiling determinístico (`cProfile` / `pstats` — 50 chamadas de `responder_baseline(b.exemplo)`)

Principais funções por tempo interno (`tottime`) em 1.093.201 chamadas (total de 1,154 s sob profiler, 23,08 ms/req):

| Função | Chamadas (50 req) | `tottime` (ms/req) | `cumtime` (ms/req) | Fração `tottime` | Fração `cumtime` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `torch._C._nn.linear` (4 camadas MLP) | 200 | 7,97 | 7,97 | 34,5% | 34,5% |
| `preprocess_lento` (laço Python + `int(..., 16)`) | 50 | 6,94 | **14,34** | 30,1% | **62,1%** |
| `_hashlib.HASH.hexdigest` | 286.500 | 3,38 | 3,38 | 14,6% | 14,6% |
| `_hashlib.openssl_md5` | 286.500 | 2,13 | 2,13 | 9,2% | 9,2% |
| `str.encode` | 286.500 | 0,83 | 0,83 | 3,6% | 3,6% |
| `builtins.sum` + `<genexpr>` (norma L2) | 50 / 204.850 | 0,77 | 0,77 | 3,3% | 3,3% |
| `torch.tensor` | 50 | 0,25 | 0,25 | 1,1% | 1,1% |
| `re.Pattern.sub` | 100 | 0,18 | 0,18 | 0,8% | 0,8% |

**Achados-chave do `cProfile`:**

1. **Nossa suposição prévia foi parcialmente refutada:** o modelo MLP **não** é o único gargalo dominante. `preprocess_lento` consome uma parcela gigantesca do tempo total (62,1% sob `cProfile`; ~48% sem distorção de profiler), com **5.730 chamadas por requisição** de `encode` → `openssl_md5` → `hexdigest` → `int(..., 16)` (esta última conversão sem chamada de função Python fica escondida no `tottime` da própria `preprocess_lento`).
2. **Distorção medida do `cProfile`:** medir o serviço sob `cProfile` aumentou o p50 de **18,18 ms para 23,93 ms (fator 1,32×)**. Como o profiler cobra taxa por chamada de função, ele inflou desproporcionalmente `preprocess_lento` (>1 milhão de chamadas, saltando de ~6,8 ms para 14,3 ms), enquanto `torch._C._nn.linear` (apenas 200 chamadas) permaneceu inalterado (~8,0 ms). Por isso, a confirmação por um segundo método sem instrumentação por chamada é obrigatória.

---

## 5. Verificação por segundo método

**Método:** **Ablação (simulação/mock de componente)** medida de forma intercalada (5 rodadas × 40 amostras = 200 amostras/variante, sem `cProfile`) combinada com **decomposição cronometrada das subetapas internas** de `preprocess_lento` ($n = 100$).

- `ablacao_sem_preprocess`: substitui `preprocess_lento(texto)` por um vetor pré-computado (`vet_ex`), mantendo `torch.tensor`, `modelo.train()`, `forward` e `argmax`.
- `ablacao_sem_modelo`: executa `preprocess_lento` e `torch.tensor`, mas substitui `modelo(x)` por `logits` pré-computados.

**Resultado:**

| Cenário (ablação intercalada, $n = 200$) | p50 (ms) | p95 (ms) | CV (%) | Ganho real | Fração implícita *p* | Teto Amdahl `1/(1-p)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_completo` | 15,70 | 19,87 | 14,4 | 1,00× | — | — |
| `ablacao_sem_preprocess` (só modelo + tensor) | 8,17 | 10,37 | 16,9 | **1,92×** | **47,9%** | **1,92×** |
| `ablacao_sem_modelo` (só pré-processamento) | 7,16 | 9,61 | 16,5 | **2,19×** | **54,4%** | **2,19×** |

Decomposição cronometrada das subetapas internas de `preprocess_lento` ($n = 100$, sem `cProfile`, total p50 = 5,97 ms):

| Subetapa interna de `preprocess_lento` | p50 (ms) | Fração do pré-processamento |
| --- | ---: | ---: |
| Laço de n-gramas + `hashlib.md5` + `int(..., 16)` | 4,96 | **83,0%** |
| Filtragem de `STOPWORDS` em lista repetida 4× | 0,51 | 8,5% |
| Norma L2 em Python puro (`sum` + list comp) | 0,24 | 4,0% |
| Concatenação de `str` em laço (`limpo + p + " "`) | 0,14 | 2,3% |
| `lower()` + `re.compile(...).sub()` | 0,09 | 1,6% |

**Confirma ou refuta?** **Confirma a existência dos dois gargalos e corrige a distorção do `cProfile`.**

- O `cProfile` acertou ao apontar que **tanto** `preprocess_lento` (especificamente o laço de `md5`, confirmado em **83,0%** do pré-processamento sem profiler) **quanto** `torch._C._nn.linear` são os dois grandes consumidores de tempo, e que `re.compile` / `STOPWORDS` / `torch.tensor` são secundários.
- Porém, a ablação **refutou a proporção exagerada do `cProfile`** (que atribuía 62% ao pré-processamento por causa do overhead nas 286.500 chamadas de hash): na execução real sem profiler, o tempo divide-se em **~48% pré-processamento** e **~52–54% modelo MLP** (note que `8,17 + 7,16 = 15,33 ms`, dentro de 2,3% dos `15,70 ms` medidos fim a fim).
- **Consequência prática confirmada:** mesmo eliminando 100% do pré-processamento (p50 → 8,17 ms, p95 → 10,37 ms) ou 100% do modelo (p50 → 7,16 ms, p95 → 9,61 ms), o sistema **continua violando o contrato de p95 ≤ 4,00 ms**.

---

## 6. Hipótese da IA

**Registrado em (data, ferramenta/modelo):** 03/12/2026 — Assistente de IA (LLM padrão de código / padrão estudado na disciplina).

**Prompt:**
> *"Tenho uma função Python `responder_baseline(texto)` que faz pré-processamento de texto e roda um MLP PyTorch de 23,6M parâmetros em CPU no modo `.train()`. Como medir a latência dessa função para checar um SLA de p95 ≤ 4 ms e onde está o principal gargalo de performance?"*

**Resposta (trecho relevante):**
> *"1. Para medir a latência da função em Python, use o módulo padrão `timeit`: `media_ms = timeit.timeit(fn, number=100) / 100 * 1000`.*
> *2. O gargalo dominante (>80% do tempo) está na inferência do MLP de 23,6M parâmetros em CPU (~94 MB em FP32) e no uso de `model.train()` sem `torch.no_grad()`, que cria o grafo de autograd a cada chamada. Trocar para `model.eval()` com `torch.no_grad()` deve reduzir substancialmente a latência fim a fim."*

| Afirmação mensurável | Previsão da IA | Medido | Veredito |
| --- | --- | --- | :---: |
| `timeit.timeit(fn, number=100)/100` representa adequadamente a latência frente ao SLA de p95 | Média do `timeit` próxima à latência contratual (p95) | `timeit` = **12,92 ms** (variado) e **14,02 ms** (repetido) vs. p95 real de **19,63 ms** (−34,2%) e **21,76 ms** (−35,6%); omite CV (13,6–15,9%), aquecimento e desliga o GC por padrão | **REFUTADA** |
| O MLP de 23,6M parâmetros domina >80% da latência fim a fim | Fração do modelo > 80% (teto de Amdahl > 5×) | Modelo = **42,1% a 54,4%** (teto 1,73×–2,19×); pré-processamento `md5` consome **37,4% a 47,9%** | **REFUTADA** |
| Trocar `model.train()` por `model.eval()` + `torch.no_grad()` reduz substancialmente a latência | Redução relevante na latência fim a fim | Intercalado ($n = 100$): **13,50 ms → 13,41 ms** (**+0,7%** de redução, dentro do ruído de medição) | **REFUTADA** |

**Conclusão:** Todas as três recomendações típicas do assistente de IA falharam no confronto empírico. O `timeit` reporta média com GC desligado e subestima o p95 em **~34–36%**, sendo inadequado para auditar SLA de cauda; trocar `train()` para `eval()` + `no_grad()` traz ganho desprezível (~0,7%) em `batch = 1` porque o custo do MLP é dominado pela leitura de 94 MB de pesos (banda de memória) e não pelo grafo de autograd (além de a rede não ter Dropout/BatchNorm); e ignorar o `preprocess_lento` faria o time bater no teto de Amdahl de ~2,19× sem jamais cumprir o contrato.

---

## 7. Limitações e como reproduzir

### Limitações conhecidas

1. **Variabilidade do ambiente desktop Windows (CV de 13% a 19%):** o sistema operacional executa tarefas em segundo plano e aplica escalonamento dinâmico de frequência/turbo na CPU (observou-se leve deriva térmica entre o bloco logo após os 39,3 s de treino, p50 ≈ 18,3 ms, e blocos posteriores com CPU mais fria, p50 ≈ 13,5–15,7 ms). Por isso, todas as comparações entre componentes e variantes foram executadas de forma **intercalada** e o baseline foi coletado com $n = 200$.
2. **Acentos no pré-processamento:** conforme documentado na bancada, o pré-processamento não trata acentos (os dados sintéticos não possuem acentos).
3. **Vazão serial vs. carga concorrente:** o throughput reportado (`1000 / p50`) representa a capacidade serial de 1 réplica (mesma definição do contrato nesta entrega); efeitos de fila, contenção de threads e GIL sob carga concorrente aberta serão medidos na Entrega 3.
4. **Arquivos gerados:** as medições brutas encontram-se em `amostras_baseline.csv`, `amostras_profiling_ablacao.csv` e `resultados_diagnostico.json`, e as versões exatas das dependências em `requirements_freeze.txt`.

### Como reproduzir

```powershell
# 1. Criar e ativar ambiente virtual Python 3.13
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependências (ou usar requirements_freeze.txt para versões exatas)
pip install -r entrega-1\requirements.txt

# 3. Executar o diagnóstico completo (gera modelo.pt, CSVs e resultados_diagnostico.json)
python entrega-1\diagnostico.py
```
