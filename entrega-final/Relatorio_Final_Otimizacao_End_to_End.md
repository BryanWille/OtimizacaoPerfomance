# Relatório Final - otimização end-to-end

| Campo | Preencher |
| --- | --- |
| **Grupo (até 3 nomes)** | Bryan Wille Souto Braga (1599029@pucminas.edu.br) |
| **Repositório ou zip** | https://github.com/BryanWille/OtimizacaoPerfomance/tree/main/entrega-final |
| **Data** | 11/12/2026 |

---

## 1. Resumo executivo

**Recomendação em uma frase:** Implantar **`preprocess_rapido` + `tartaruga_int8.onnx` (ONNX Runtime 1.29.0, 2 threads)** com **lote dinâmico (`N = 4`, `T = 1,5 ms`)** em **2 réplicas Linux de 2 vCPU / 4 GB**, cumprindo Artefato (23,64 MB), Qualidade (+0,05 p.p.), Throughput (1.622 req/s em 2 réplicas) e Custo (US$ 140/mês), condicionado à validação do `p95 ≤ 4,00 ms` sob carga aberta em Linux (onde não há o piso de 15,6 ms do timer do Windows).

| Dimensão | Alvo | Medido | Cumpre? |
| --- | --- | --- | --- |
| **Latência p95 (ms)** | ≤ 4,00 ms | 1,85 ms (serial, lote 1, 2 thr) / 14,42–50,10 ms (carga aberta 400–800 req/s no Windows) | Parcial *(SIM serial; NÃO sob carga no Windows)* |
| **Throughput (req/s)** | ≥ 1.600 req/s (pico 4×; ≥ 800/réplica em 2 réplicas) | 680 req/s (serial, 1 réplica) / 811 req/s sob carga aberta (1.622 req/s em 2 réplicas) | SIM *(2 réplicas; sem folga a 800/réplica)* |
| **Custo mensal no pico (US$)** | ≤ US$ 150,00/mês | US$ 140,16/mês (2 réplicas × US$ 70,08) | SIM *(em 2 réplicas a 100% de carga)* |
| **Qualidade (queda de F1, pior caso do IC)** | ≤ 1,00 p.p. (IC 95%, n = 4.000) | +0,05 p.p. (queda pontual −0,03 p.p., IC 95% `[−0,13, +0,05]`, McNemar p = 1,000) | SIM |
| **Artefato (MB)** | ≤ 30,00 MB | 23,64 MB em disco (RAM: 95,8 MB RSS / 104,6 MB pico) | SIM |

**Ganho contra o baseline (com incerteza):** no mesmo protocolo intercalado (2 threads, chamados variados, `n = 200`), a latência **p50 caiu 6,05×** (`8,88 → 1,47 ms`, IC 95% bootstrap **`[5,90×, 6,16×]`**) e o **p95 caiu 5,41×** (`10,01 → 1,85 ms`, IC 95% **`[4,97×, 5,65×]`**); o artefato encolheu **4,0×** (`94,45 → 23,64 MB`), a memória RAM caiu **4,1×** (`396,0 → 95,8 MB` RSS) e o custo estimado para 1.600 req/s despencou **7,5×** (`US$ 1.051 → US$ 140/mês`), com perda de qualidade estatisticamente nula (`−0,03 p.p.`).

**Principal ressalva:** sob carga aberta concorrente no Windows (1 processo Python), o `p95` ficou em **14,42–14,78 ms** (400–600 req/s) e **50,10 ms** (800 req/s) devido a dois gargalos de ambiente/sistema: a granularidade de ~15,6 ms do timer `Condition.wait` no Windows e a serialização pelo GIL em `preprocess_rapido`. Fechar `p95 ≤ 4,00 ms` sob 1.600 req/s com folga de 70% exige deploy em Linux com 2 processos worker por réplica (ou `preprocess_numba` com retreino).

---

## 2. Do baseline ao resultado final

Todas as medições abaixo foram refeitas no **mesmo ambiente e protocolo** (`avaliacao_final.py`, 2 threads, chamados variados `b.textos_teste`, custo calculado para o pico final de 1.600 req/s a US$ 70,08/réplica/mês):

| Passo | p50 | p95 | req/s | MB | Qualidade | US$/mês |
| --- | --- | --- | --- | --- | --- | --- |
| **Baseline (M1)** *(preprocess_lento + PyTorch FP32 `.train()`, 2 thr)* | 8,88 ms | 10,01 ms | 113 (serial) | 94,45 | Ref. F1 = 0,9123 (0,00 p.p.) | US$ 1.051 *(15 réplicas)* |
| **Intervenção M2** *(preprocess_rapido + ONNX INT8, lote 1, 2 thr)* | 1,47 ms | 1,85 ms | 680 (serial) | 23,64 | F1 = 0,9128 (pior IC +0,05 p.p., DENTRO) | US$ 210 *(3 réplicas)* |
| **Intervenção M3** *(+ lote dinâmico N=4, T=1,5 ms, 8w, carga 600 req/s)* | 6,39 ms | 14,78 ms | 599 (carga aberta) | 23,64 | F1 = 0,9125 (pior IC +0,05 p.p., DENTRO) | US$ 210 *(3 réplicas c/ folga)* |
| **Final** *(config. recomendada a 800 req/s/réplica em carga aberta)* | 8,42 ms *(1,47 serial)* | 50,10 ms *(1,85 serial)* | 811 (carga aberta) | 23,64 | F1 = 0,9125 (pior IC +0,05 p.p., DENTRO) | US$ 140 *(2 réplicas)* |

*(Evolução da latência p50 serial: 8,88 ms [M1] → 1,47 ms [M2, −83,4%] | Evolução da vazão por réplica: 113 req/s [M1] → 680 req/s [M2 serial] → 811 req/s [M3/Final em carga aberta, +618%].)*

---

## 3. Resultado final contra o contrato

Medição refeita do zero por `avaliacao_final.py` em 11/12/2026 com a máquina ociosa (`cpu_ocupada_pct = 3,6%`).

### Ficha de ambiente

| Item | Valor |
| --- | --- |
| **Onde foi medido (máquina própria ou Colab)** | Máquina própria (desktop local, limitada a 2 threads para simular alvo on-premise 2 vCPU / 4 GB) |
| **CPU (modelo, núcleos lógicos)** | 12th Gen Intel(R) Core(TM) i5-12400F — 6 núcleos físicos, 12 núcleos lógicos (2500 MHz base; SIMD: SSE42, AVX, F16C, FMA3, AVX2) |
| **Memória RAM** | 23,8 GB total (alvo on-premise: 4 GB; processo ONNX INT8 isolado: 95,8 MB RSS / 104,6 MB pico) |
| **Sistema operacional** | Windows-11-10.0.26300-SP0 |
| **Python** | 3.13.14 |
| **PyTorch / NumPy / Numba / ONNX Runtime** | PyTorch 2.15.0 / NumPy 2.5.5 / Numba 0.68.1 / ONNX 1.23.2 / ONNX Runtime 1.29.0 / psutil 7.2.2 |
| **Threads configurados** | `threads_torch = 2`, `threads_interop_torch = 1`, `threads_ort = 2`, `ort_allow_spinning = 0` |
| **Energia e processos concorrentes** | Desktop na tomada; CPU inicial ocupada em 3,6%, sem cargas pesadas concorrentes além do SO |

| n | Aquec. | p50 | p95 | p99 | CV | req/s sob carga |
| --- | --- | --- | --- | --- | --- | --- |
| 200 *(serial, lote 1, variado)* | 25 | 1,47 ms | 1,85 ms | 2,13 ms | 15,0% | 680 req/s *(serial)* |
| 1.961 *(carga aberta 400 req/s, N=4)* | 1,0 s | 6,16 ms | 14,42 ms | 18,33 ms | 54,2% | 393 req/s |
| 2.992 *(carga aberta 600 req/s, N=4)* | 1,0 s | 6,39 ms | 14,78 ms | 72,54 ms | 117,2% | 599 req/s |
| 4.078 *(carga aberta 800 req/s, N=4)* | 1,0 s | 8,42 ms | 50,10 ms | 63,17 ms | 105,6% | 811 req/s |

**Queda de qualidade e IC:** na verificação independente (`b.verificacao()`, **n = 4.000**, `seed = 43`), `tartaruga_int8.onnx` em `lote = 4` obteve **macro-F1 = 0,9125** contra **0,9123** da referência FP32: **queda de −0,03 p.p., IC 95% pareado `[−0,13, +0,05]` p.p., McNemar `p = 1,000`** (4/4.000 predições alteradas = 0,10%; **P1 = 0,9179** vs. 0,9174, P2 = 0,9026, P3 = 0,9281, P4 = 0,9016). **Veredito: DENTRO do orçamento** (pior caso +0,05 p.p. ≤ 1,00 p.p.).

---

## 4. Recomendação executiva

**O que fazer e risco:** promover para produção o artefato **`tartaruga_int8.onnx`** (23,64 MB, ONNX Runtime 1.29.0, `intra_op_num_threads = 2`, `allow_spinning = 0`) com **`preprocess_rapido`** e **`ServidorLoteDinamico(N = 4, T = 1,5 ms)`** em **2 réplicas Linux de 2 vCPU / 4 GB**. O risco funcional é baixo: não houve retreino, a qualidade está matematicamente provada dentro do orçamento (pior caso +0,05 p.p., P1 intacta) e o consumo de memória (~96 MB/processo) deixa > 90% dos 4 GB livres. O principal risco operacional é rodar a 800 req/s por réplica sem folga (utilização próxima de 100% em 1 processo Python).

**Alternativa descartada:** **destilação para aluno `h=512` + ONNX INT8** (`tartaruga_destilado_h512_int8.onnx`, 2,64 MB, 0,07 ms no modelo, `p95 = 2,21 ms` fim a fim). Embora resolvesse com sobra latência, vazão e custo (1 réplica = US$ 70/mês), **não passou no orçamento de qualidade**: queda de +1,34 p.p., IC 95% `[+0,84, +1,86]` p.p. (**INCONCLUSIVO**), McNemar `p < 0,001` e regressão de **−1,43 p.p. em chamados críticos P1**. Também foram descartados **pruning não estruturado 50%** (ganho nulo em disco e latência) e **pruning estruturado 50% + ajuste fino** (34,12 MB > 30 MB).

**Dimensões não cumpridas e o que custaria cumprir:** no ambiente de bancada Windows (1 processo Python), o **`p95 ≤ 4,00 ms` sob carga aberta** não foi cumprido (14,42 ms a 400 req/s; 50,10 ms a 800 req/s) e a operação a 1.600 req/s com **folga de 70% de utilização** exigiria **3 réplicas (US$ 210,24/mês — US$ 60,24 acima do teto)**. Para cumprir integralmente dentro de **US$ 140,16/mês (2 réplicas)** sem gastar em hardware adicional, há dois caminhos de baixo custo de engenharia: **(a)** implantar em **Linux** (timer sub-milissegundo elimina o piso de ~10 ms do Windows) com **2 processos worker por réplica** (~192 MB RAM/réplica), eliminando o gargalo do GIL sem retreinar; ou **(b)** migrar o pré-processamento para **`preprocess_numba`** (FNV-1a compilado, ~0,15 ms), pagando 1 ciclo de retreino (~40 s) + revalidação de F1 em 4.000 chamados.

---

## 5. Monitoramento e portão de performance

| Métrica | Limiar de alerta | Ação |
| --- | --- | --- |
| **Latência p95 fim a fim (janelas de 5 min)** | `p95 > 4,00 ms` (violação de SLO) ou `p95 > 1,25 × mediana` das últimas 6 janelas | Abrir incidente (se > 4 ms); inspecionar fila do lote, uso de CPU/throttling e tamanho médio dos chamados; acionar *rollback* se coincidiu com deploy. |
| **Tamanho da entrada (caracteres / presença de log)** | `mediana > 1,30 × linha de base` (baseline: 1.784 chars) | Investigar mudança no portal/cliente (ex.: colagem de logs maiores) e avaliar truncamento de log antes do pré-processamento. |
| **Utilização de CPU / taxa por réplica** | Utilização sustentada `> 75%` ou fila do lote `> 2 × N` por > 2 min | Disparar autoescalonamento temporário (3ª réplica sob demanda) para evitar explosão hiperbólica de fila ($\rho/(1-\rho)$). |
| **Qualidade (proxies: confiança média e %P1)** | Confiança `< base − 0,05` ou variação de `%P1` acima de `3 × sqrt(p(1−p)/n)` | Congelar novos deploys, amostrar e rotular chamados recentes e rodar `veredito_qualidade` contra o baseline FP32. |

**Teste do portão e ambiente:** teste automatizado no CI (`pytest` no GitHub Actions em runner fixo de 2 vCPU Linux, executando `portao_performance` de `tartaruga.py` sobre `n = 200` chamadas após 25 aquecimentos, mais verificação de tamanho do `.onnx ≤ 30 MB` e `veredito_qualidade` em `b.verificacao()` sempre que pesos ou pré-processamento mudarem). Na execução final local (`avaliacao_final.py`), o portão retornou **`PORTÃO: APROVADO`**.

**Orçamento de regressão:** bloqueia o merge se qualquer dimensão violar o contrato (`p95 > 4,00 ms`, `artefato > 30,00 MB`, `queda_F1_IC95_sup > 1,00 p.p.`) **OU** se a latência/vazão piorar acima da tolerância dinâmica frente à **mediana das últimas 5 execuções aprovadas** em `perf/historico.json`.

**Tratamento do ruído:** usar tolerância derivada do ruído histórico do runner — **`tolerancia_pct = max(10%, 2,5 × CV)`** — com medição intercalada (branch atual vs. `main` no mesmo job) e reexecução única automática em caso de falha limítrofe antes de bloquear o PR, evitando alarmes falsos sem mascarar regressões reais (como troca acidental de `frozenset` por `list` nas stopwords).

---

## 6. Análise crítica

### O que não funcionou

| Tentativa | Dado | Causa provável |
| --- | --- | --- |
| **Hipótese IA (M1): medir latência com `timeit.timeit(fn, number=100)/100`** | Retornou 12,92 ms vs. p95 real de 19,63 ms (**−34,2%** de subestimação) | `timeit` reporta média (esconde cauda p95), omite dispersão (CV) e desliga o Garbage Collector por padrão. |
| **Hipótese IA (M1): trocar `model.train()` por `eval()+no_grad()`** | Redução de apenas **+0,7%** (13,50 → 13,41 ms, dentro do ruído) | `TartarugaNet` não tem Dropout/BatchNorm; em lote 1 o custo é leitura de 94 MB de pesos (banda de memória), não autograd. |
| **Hipótese IA (M2): pruning não estruturado 50% (`podar(0.5)`)** | Disco ficou em **94,45 MB** (0% redução), RAM 397 MB, latência **1,03×** (6,89 vs. 7,12 ms) | Zerar pesos mantém tensores densos; sem kernel esparso em CPU, multiplicam-se todos os zeros normalmente. |
| **Compressão M2: destilação `h=512` + ONNX INT8** | 2,64 MB e 0,07 ms, mas queda de **+1,34 p.p.** (IC `[+0,84, +1,86]`, P1 −1,43 p.p.) | Perda excessiva de capacidade representacional (23,6 M → 2,63 M params) com 6 épocas de destilação. |
| **Hipótese IA (M3): `ThreadPoolExecutor(8)` + `threads_ort=4` sem batching** | Saturou em **598 req/s** (p95 = 50,81 ms a 600 req/s; colapso de 1.962 ms a 800 req/s) | *Oversubscription* de threads (8×4) em 2 vCPU + leitura repetida de 23,64 MB por chamado + disputa severa pelo GIL. |
| **M3: reduzir `threads_ort` de 2 para 1 no lote dinâmico** | Vazão caiu de 705 para **585 req/s**; p95 a 600 req/s saltou de 24,25 para **270,50 ms** | O ONNX Runtime libera o GIL em C++; tirar 1 thread do motor reduziu pela metade o paralelismo real do lote. |

**O que faríamos diferente:** (1) executar os testes de carga concorrente desde o início em **contêiner Linux** com servidor HTTP multiprocesso separado do gerador `carga_aberta`, eliminando simultaneamente a granularidade de 15,6 ms do timer do Windows e a disputa do gerador pelo GIL; (2) testar um aluno destilado intermediário (`h = 768` ou `1024`) ou `preprocess_numba` ainda no Trabalho 02/03 para atingir folga confortável abaixo de 4 ms em carga aberta.

### Ameaças à validade

| Ameaça | Impacto estimado |
| --- | --- |
| **Simulação de 2 vCPU via limite de threads em desktop i5-12400F** | Frequência turbo e cache L3 do desktop são superiores aos de uma VM modesta de 2 vCPU; latência absoluta em produção pode ser 1,3×–2,0× maior, exigindo recalibração no servidor real do cliente. |
| **Gerador `carga_aberta` rodando no mesmo processo Python que o serviço** | Disputa pelo GIL sob taxas altas (ex.: `atraso_gerador_p99 = 29,86 ms` a 600 req/s) adiciona ruído artificial na cauda p99; separar cliente e servidor em processos distintos melhora a fidelidade. |
| **Granularidade do timer de `Condition.wait` no Windows (~15,6 ms)** | Inflou artificialmente o `p50`/`p95` do `ServidorLoteDinamico` em +5 a +12 ms frente ao timeout configurado (`T = 1,5 ms`), penalizando a medição sob carga aberta no Windows. |
| **Dados sintéticos sem acentos e cache de memoização pré-aquecido** | Em produção real, vocabulário inédito gera *cache misses* iniciais no `preprocess_rapido` e textos com acentos podem reduzir F1 (limitação conhecida e documentada da bancada). |

---

## 7. Reprodutibilidade

**Ambiente, versões, sementes:**
- Hardware/SO: Intel Core i5-12400F (6 núcleos físicos / 12 lógicos), 23,8 GB RAM, Windows 11 (`Windows-11-10.0.26300-SP0`), limitado a `threads_torch = 2`, `threads_interop_torch = 1`, `threads_ort = 2`, `ort_allow_spinning = 0`.
- Software (fixado em `requirements_freeze.txt`): Python `3.13.14`, `torch 2.15.0`, `numpy 2.5.5`, `numba 0.68.1`, `onnx 1.23.2`, `onnxruntime 1.29.0`, `psutil 7.2.2`.
- Sementes: `SEED = 42` (geração de 3.200 chamados — 2.400 treino / 800 teste —, treino do modelo FP32 e bootstrap de 2.000 reamostragens) e `seed = 43` (conjunto independente `b.verificacao()` com 4.000 chamados).

**Dados:**
- Gerados deterministicamente por `tartaruga.py` (`gerar_tickets` e `b.verificacao()`), com pesos fixos do Trabalho 01 em `entrega-final/modelo.pt` (+ `modelo.pt.json`) e artefato otimizado em `entrega-final/artefatos/tartaruga_int8.onnx`.
- Dados brutos salvos na pasta `entrega-final/`: `medicoes.csv` (todas as latências seriais e sob carga), `amostras_final_carga.csv`, `predicoes.csv` (`y, pred_ref, pred_final` dos 4.000 chamados), `ambiente.json` e `resultados_final.json`.

**Comando único:**
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r entrega-final\requirements.txt; python entrega-final\avaliacao_final.py
```

**Tempo esperado:** **~35 segundos** usando o cache de pesos `modelo.pt` (como medido na execução final de 11/12/2026) ou **~75 segundos** caso `modelo.pt` seja removido para treinar o modelo FP32 do zero em CPU.
