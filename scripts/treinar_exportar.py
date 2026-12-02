"""
Treina o MLP, quantiza para int8 e exporta para o firmware.

    python treinar_exportar.py                          # usa ../dados/dataset/dataset.npz
    python treinar_exportar.py --pasta ../dados_brinquedo

Rede: N_ENTRADA (33) -> 16 (ReLU) -> N_CLASSES. Treino em numpy (Adam + entropia cruzada).

Saídas em firmware/:
    model.h         pesos int8, biases int32 e constantes de requantização
    test_vectors.h  20 vetores de entrada e a resposta esperada (para conferir o C contra o Python)

A inferência em inteiros daqui (prever_int8) faz EXATAMENTE as mesmas contas de gestos_nn.h.
"""
import argparse
from pathlib import Path

import numpy as np

PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"
PASTA_FIRMWARE = Path(__file__).resolve().parent / "firmware"

# --- treino ---
OCULTA = 16
EPOCAS = 300
LOTE = 32
TAXA = 0.01
DECAIMENTO = 1e-4
SEED = 0

# --- quantização ---
ESCALA_ENTRADA = 64               # entrada int8 = round(feature * 64)  (S_E = 1/64)
PESO_MAX = 127
PERCENTIL_OCULTA = 99.9           # define a escala da camada oculta
SHIFT_MIN, SHIFT_MAX = 1, 31
N_VETORES_TESTE = 20

# --- metas (as do vídeo de referência) ---
DIF_MAX_PP = 2.0                  # float x int8, em pontos percentuais
ACURACIA_MIN = 0.90
FALSO_ACEITE_MAX = 0.02           # 'nenhuma' reconhecida como gesto
CLASSE_NENHUMA = "nenhuma"


# ============================================================
# TREINO
# ============================================================
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def treinar(X, y, n_classes, rng):
    n_in = X.shape[1]
    params = [
        rng.normal(0, np.sqrt(2 / n_in), (n_in, OCULTA)), np.zeros(OCULTA),
        rng.normal(0, np.sqrt(2 / OCULTA), (OCULTA, n_classes)), np.zeros(n_classes),
    ]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    alvo = np.eye(n_classes)[y]
    passo = 0
    for _ in range(EPOCAS):
        ordem = rng.permutation(len(X))
        for i in range(0, len(X), LOTE):
            idx = ordem[i:i + LOTE]
            xb, yb = X[idx], alvo[idx]
            W1, b1, W2, b2 = params
            z1 = xb @ W1 + b1
            h = np.maximum(z1, 0)
            dz2 = (softmax(h @ W2 + b2) - yb) / len(idx)
            dz1 = (dz2 @ W2.T) * (z1 > 0)
            grads = [xb.T @ dz1 + DECAIMENTO * W1, dz1.sum(0),
                     h.T @ dz2 + DECAIMENTO * W2, dz2.sum(0)]
            passo += 1
            for k, (p, g) in enumerate(zip(params, grads)):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                p -= TAXA * (m[k] / (1 - 0.9 ** passo)) / (np.sqrt(v[k] / (1 - 0.999 ** passo)) + 1e-8)
    return params


def logits_float(params, X):
    W1, b1, W2, b2 = params
    return np.maximum(X @ W1 + b1, 0) @ W2 + b2


# ============================================================
# QUANTIZAÇÃO (int8 simétrica por tensor)
# ============================================================
def quantizar_entrada(X):
    """Mesma conta do C: floor(f * 64 + 0.5), saturado em int8."""
    return np.clip(np.floor(X * ESCALA_ENTRADA + 0.5), -128, 127).astype(np.int64)


def quantizar_modelo(params, X_calibracao):
    s_e = 1.0 / ESCALA_ENTRADA
    W1, b1, W2, b2 = params[0].T, params[1], params[2].T, params[3]    # W em (saída, entrada)

    s1 = max(np.abs(W1).max(), 1e-9) / PESO_MAX
    W1q = np.clip(np.round(W1 / s1), -PESO_MAX, PESO_MAX).astype(np.int8)
    b1q = np.round(b1 / (s_e * s1)).astype(np.int32)

    # escala da oculta: calibrada com os dados de treino
    acc1 = quantizar_entrada(X_calibracao) @ W1q.T.astype(np.int64) + b1q
    h_real = np.maximum(acc1, 0) * (s_e * s1)
    s_h = max(np.percentile(h_real, PERCENTIL_OCULTA), 1e-9) / 127

    # requantização oculta: h_int8 = (acc * mult + 2^(shift-1)) >> shift, com mult de ~15 bits
    m1 = s_e * s1 / s_h
    shift = int(np.clip(np.floor(np.log2(2 ** 15 / m1)), SHIFT_MIN, SHIFT_MAX))
    mult = int(round(m1 * 2 ** shift))

    s2 = max(np.abs(W2).max(), 1e-9) / PESO_MAX
    W2q = np.clip(np.round(W2 / s2), -PESO_MAX, PESO_MAX).astype(np.int8)
    b2q = np.round(b2 / (s_h * s2)).astype(np.int32)

    return {"W1": W1q, "b1": b1q, "W2": W2q, "b2": b2q, "mult": mult, "shift": shift}


def logits_int8(q, Xq):
    """Inferência em inteiros, idêntica à do C. Retorna os logits int32 (acumuladores)."""
    acc1 = np.maximum(Xq @ q["W1"].T.astype(np.int64) + q["b1"], 0)
    h = np.minimum((acc1 * q["mult"] + (1 << (q["shift"] - 1))) >> q["shift"], 127)
    return h @ q["W2"].T.astype(np.int64) + q["b2"]


def margem(logits):
    ordenado = np.sort(logits, axis=1)
    return ordenado[:, -1] - ordenado[:, -2]


# ============================================================
# AVALIAÇÃO
# ============================================================
def matriz_confusao(y, pred, classes):
    mc = np.zeros((len(classes), len(classes)), dtype=int)
    for a, b in zip(y, pred):
        mc[a, b] += 1
    larg = max(len(c) for c in classes) + 2
    print(" " * larg + "".join(f"{c[:7]:>8}" for c in classes) + "   <- previsto")
    for i, c in enumerate(classes):
        print(f"{c:<{larg}}" + "".join(f"{n:>8}" for n in mc[i]))


def falso_aceite(y, pred, classes):
    if CLASSE_NENHUMA not in classes:
        return None
    n = classes.index(CLASSE_NENHUMA)
    sel = y == n
    return float((pred[sel] != n).mean()) if sel.any() else None


# ============================================================
# EXPORTAÇÃO PARA C
# ============================================================
def matriz_c(M):
    linhas = ["    {" + ", ".join(str(int(v)) for v in linha) + "}" for linha in M]
    return ",\n".join(linhas)


def vetor_c(v):
    return ", ".join(str(int(x)) for x in v)


def escrever_model_h(q, classes, caminho):
    n_saida, n_oculta = q["W2"].shape
    n_entrada = q["W1"].shape[1]
    nomes = ", ".join('"' + c.replace('"', "") + '"' for c in classes)
    texto = f"""/* Gerado por treinar_exportar.py. NÃO edite à mão. */
#pragma once
#include <stdint.h>

#define GNN_N_ENTRADA {n_entrada}
#define GNN_N_OCULTA {n_oculta}
#define GNN_N_SAIDA {n_saida}
#define GNN_ENTRADA_ESCALA {ESCALA_ENTRADA}   /* entrada int8 = floor(feature * 64 + 0.5) */
#define GNN_M1 {q["mult"]}
#define GNN_SHIFT1 {q["shift"]}

static const char *const GNN_CLASSES[GNN_N_SAIDA] = {{{nomes}}};

static const int8_t GNN_W1[GNN_N_OCULTA][GNN_N_ENTRADA] = {{
{matriz_c(q["W1"])}
}};
static const int32_t GNN_B1[GNN_N_OCULTA] = {{{vetor_c(q["b1"])}}};

static const int8_t GNN_W2[GNN_N_SAIDA][GNN_N_OCULTA] = {{
{matriz_c(q["W2"])}
}};
static const int32_t GNN_B2[GNN_N_SAIDA] = {{{vetor_c(q["b2"])}}};
"""
    caminho.write_text(texto, encoding="utf-8")


def escrever_test_vectors_h(Xq, classes_esperadas, margens, caminho):
    n, n_entrada = Xq.shape
    texto = f"""/* Gerado por treinar_exportar.py. NÃO edite à mão. */
#pragma once
#include <stdint.h>

#define GNN_N_TESTES {n}

static const int8_t GNN_TESTE_X[GNN_N_TESTES][{n_entrada}] = {{
{matriz_c(Xq)}
}};
static const int8_t GNN_TESTE_CLASSE[GNN_N_TESTES] = {{{vetor_c(classes_esperadas)}}};
static const int32_t GNN_TESTE_MARGEM[GNN_N_TESTES] = {{{vetor_c(margens)}}};
"""
    caminho.write_text(texto, encoding="utf-8")


# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, default=PASTA_DADOS)
    ap.add_argument("--firmware", type=Path, default=PASTA_FIRMWARE)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    z = np.load(args.pasta / "dataset" / "dataset.npz")
    Xt, yt = z["X_treino"].astype(np.float64), z["y_treino"]
    Xv, yv = z["X_val"].astype(np.float64), z["y_val"]
    classes = [str(c) for c in z["classes"]]
    if len(classes) < 2:
        raise SystemExit(f"Só existe a classe {classes}. Grave outras classes (e '{CLASSE_NENHUMA}') primeiro.")

    print(f"classes: {classes}")
    print(f"treino: {len(Xt)} | validação (só reais): {len(Xv)}")
    params = treinar(Xt, yt, len(classes), rng)
    q = quantizar_modelo(params, Xt)

    # --- comparação float x int8 ---
    conjuntos = [("treino", Xt, yt)] + ([("validação", Xv, yv)] if len(Xv) else [])
    resultado = {}
    for nome, X, y in conjuntos:
        lf = logits_float(params, X)
        li = logits_int8(q, quantizar_entrada(X))
        pf, pi = lf.argmax(1), li.argmax(1)
        resultado[nome] = (y, pf, pi)
        print(f"\n[{nome}] acurácia float {np.mean(pf == y):.1%} | int8 {np.mean(pi == y):.1%} "
              f"| concordância float x int8 {np.mean(pf == pi):.1%}")
    if len(Xv):
        print("\nMatriz de confusão (validação, int8):")
        y, _, pi = resultado["validação"]
        matriz_confusao(y, pi, classes)
    else:
        print("\nSem amostras de validação (poucas amostras reais por classe): métricas só no treino.")

    # --- metas ---
    nome_m = "validação" if len(Xv) else "treino"
    y, pf, pi = resultado[nome_m]
    acc_f, acc_i = np.mean(pf == y), np.mean(pi == y)
    fa = falso_aceite(y, pi, classes)
    print(f"\nMetas (medidas em {nome_m}):")
    print(f"  acurácia int8 >= {ACURACIA_MIN:.0%}:           {acc_i:.1%}  {'OK' if acc_i >= ACURACIA_MIN else 'ATENÇÃO'}")
    dif = abs(acc_f - acc_i) * 100
    print(f"  |float - int8| <= {DIF_MAX_PP} p.p.:        {dif:.1f} p.p.  {'OK' if dif <= DIF_MAX_PP else 'ATENÇÃO'}")
    if fa is not None:
        print(f"  falso aceite <= {FALSO_ACEITE_MAX:.0%}:              {fa:.1%}  {'OK' if fa <= FALSO_ACEITE_MAX else 'ATENÇÃO'}")

    # --- exportação ---
    args.firmware.mkdir(parents=True, exist_ok=True)
    if len(Xv):   # vetores de teste: primeiro os de validação, depois sorteados do treino
        X_todos = np.vstack([Xv, Xt])
        escolha = np.concatenate([np.arange(len(Xv)), len(Xv) + rng.permutation(len(Xt))])
    else:
        X_todos, escolha = Xt, rng.permutation(len(Xt))
    Xq_teste = quantizar_entrada(X_todos[escolha[:N_VETORES_TESTE]])
    li = logits_int8(q, Xq_teste)
    escrever_model_h(q, classes, args.firmware / "model.h")
    escrever_test_vectors_h(Xq_teste, li.argmax(1), margem(li), args.firmware / "test_vectors.h")

    # --- memória (estimativa) ---
    n_entrada = q["W1"].shape[1]
    n_saida = len(classes)
    n_param = n_entrada * OCULTA + OCULTA + OCULTA * n_saida + n_saida
    flash = q["W1"].size + q["W2"].size + 4 * (OCULTA + n_saida)
    ram = n_entrada + OCULTA            # entrada int8 + ativações da oculta (int8)
    print(f"\nRede: {n_entrada} -> {OCULTA} (ReLU) -> {n_saida} | {n_param} parâmetros")
    print(f"Flash dos pesos: {flash} bytes (int8 + biases int32) | RAM da rede: ~{ram} bytes")
    print(f"Requantização da oculta: mult={q['mult']}, shift={q['shift']}")
    print(f"Arquivos em: {args.firmware}")


if __name__ == "__main__":
    main()
