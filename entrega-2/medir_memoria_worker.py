# -*- coding: utf-8 -*-
"""Worker isolado para medir RSS e pico de memória (memoria_processo_mb) de UMA variante.

Conforme coleta.py, cada variante deve ser medida em um processo novo para que
o pico de memória (peak_wset no Windows / ru_maxrss no Linux) não seja contaminado
por modelos carregados anteriormente.
"""
from __future__ import annotations

import json
import sys
import numpy as np

from coleta import memoria_processo_mb


def main():
    modo = sys.argv[1]
    caminho = sys.argv[2]
    threads = int(sys.argv[3])
    hidden = int(sys.argv[4]) if len(sys.argv) > 4 else 2560

    x_np = np.zeros((1, 4096), dtype=np.float32)

    if modo == "onnx":
        import onnxruntime as ort
        opcoes = ort.SessionOptions()
        opcoes.intra_op_num_threads = threads
        opcoes.inter_op_num_threads = 1
        opcoes.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess = ort.InferenceSession(caminho, opcoes, providers=["CPUExecutionProvider"])
        _ = sess.run(None, {"entrada": x_np})[0]
    elif modo == "torch_fp32":
        import torch
        from tartaruga import TartarugaNet
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        m = TartarugaNet(h=hidden)
        m.load_state_dict(torch.load(caminho, weights_only=True))
        m.eval()
        with torch.no_grad():
            _ = m(torch.from_numpy(x_np))
    elif modo == "torch_int8":
        import torch
        import torch.nn as nn
        from torch.ao import quantization as tq
        from tartaruga import TartarugaNet
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        base = TartarugaNet(h=hidden)
        m = tq.quantize_dynamic(base, {nn.Linear}, dtype=torch.qint8)
        m.load_state_dict(torch.load(caminho, weights_only=False))
        m.eval()
        with torch.no_grad():
            _ = m(torch.from_numpy(x_np))
    else:
        raise ValueError(f"Modo desconhecido: {modo}")

    mem = memoria_processo_mb()
    print(json.dumps(mem))


if __name__ == "__main__":
    main()
