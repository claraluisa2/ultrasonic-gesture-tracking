"""
Treina o MLP, quantiza para int8 e exporta para o firmware.

    python treinar_exportar.py                          # usa ../dados/dataset/dataset.csv
    python treinar_exportar.py --entrada ../dados/dataset/dataset.csv
    python treinar_exportar.py --entrada ../dados/dataset/dataset.npz
    python treinar_exportar.py --cv                     # só a validação cruzada agrupada (não exporta)

Rede: 38 entradas -> 16 (ReLU) -> N_CLASSES. Treino em numpy (Adam + entropia cruzada).
A ordem das 38 colunas é a do firmware: x0,y0,...,x15,y15, duração, largura, altura, caminho,
fechamento, giro.

Saídas:
    modelo/modelo.npz  pesos int8 + parâmetros (para recarregar sem treinar de novo)
Em firmware/:
    model.h         pesos int8, biases int32 e constantes de requantização
    test_vectors.h  20 vetores de entrada e a resposta esperada (para conferir o C contra o Python)

A inferência em inteiros daqui (prever_int8) faz EXATAMENTE as mesmas contas de gestos_nn.h.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"
PASTA_FIRMWARE = Path(__file__).resolve().parent / "firmware"
PASTA_MODELO = Path(__file__).resolve().parent / "modelo"
COLUNAS = ([f"{e}{k}" for k in range(16) for e in ("x", "y")]
           + ["duracao", "largura", "altura", "caminho", "fechamento", "giro"])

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
CLASSES_NENHUMA = ("nenhum", "nenhuma")   # o gera_sinteticos.py grava "nenhum"
FOLDS_CV = 5


# ============================================================
# DADOS
# ============================================================
def carregar(caminho):
    """dataset.csv (do gera_sinteticos.py) ou dataset.npz. Devolve um dict com os arrays."""
    if caminho.suffix == ".npz":
        z = np.load(caminho)
        return {"Xt": z["X_treino"].astype(np.float64), "yt": z["y_treino"],
                "ot": z["origem_treino"], "Xv": z["X_val"].astype(np.float64), "yv": z["y_val"],
                "ov": z["origem_val"], "classes": [str(c) for c in z["classes"]]}
    df = pd.read_csv(caminho)
    faltam = [c for c in COLUNAS + ["particao", "classe", "origem"] if c not in df.columns]
    if faltam:
        raise SystemExit(f"{caminho} não tem as colunas {faltam}")
    classes = sorted(df["classe"].astype(str).unique())
    idx = {c: i for i, c in enumerate(classes)}
    tr, va = df[df["particao"] == "treino"], df[df["particao"] != "treino"]
    return {"Xt": tr[COLUNAS].to_numpy(np.float64), "yt": tr["classe"].map(idx).to_numpy(),
            "ot": tr["origem"].to_numpy(), "Xv": va[COLUNAS].to_numpy(np.float64),
            "yv": va["classe"].map(idx).to_numpy(), "ov": va["origem"].to_numpy(),
            "classes": classes, "tipo_t": tr["tipo"].to_numpy()}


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


def indice_nenhuma(classes):
    for nome in CLASSES_NENHUMA:
        if nome in classes:
            return classes.index(nome)
    return None


def falso_aceite(y, pred, classes):
    n = indice_nenhuma(classes)
    if n is None:
        return None
    sel = y == n
    return float((pred[sel] != n).mean()) if sel.any() else None


def recall_por_classe(y, pred, classes):
    return {c: (float((pred[y == i] == i).mean()), int((y == i).sum()))
            for i, c in enumerate(classes) if (y == i).any()}


def validacao_cruzada(d, classes):
    """Validação cruzada AGRUPADA por gesto real: as sintéticas de um gesto nunca ficam no treino
    quando o gesto está no teste. Testa só em gestos reais. Usa todos os 76 reais, não só os 19 da
    validação, então é menos otimista que uma divisão única (mas continua sendo UMA sessão)."""
    X = np.vstack([d["Xt"], d["Xv"]])
    y = np.concatenate([d["yt"], d["yv"]])
    o = np.concatenate([d["ot"], d["ov"]])
    real = np.concatenate([d["tipo_t"] == "real", np.ones(len(d["Xv"]), bool)])
    ids_real = np.array(sorted(set(o[real])))
    rng = np.random.default_rng(SEED)
    rng.shuffle(ids_real)
    pred_todos, y_todos = [], []
    for k in range(FOLDS_CV):
        teste_ids = set(ids_real[k::FOLDS_CV])
        no_teste = np.array([a in teste_ids for a in o])
        tr = ~no_teste
        params = treinar(X[tr], y[tr], len(classes), np.random.default_rng(SEED + k))
        q = quantizar_modelo(params, X[tr])
        sel = no_teste & real
        pred_todos.append(logits_int8(q, quantizar_entrada(X[sel])).argmax(1))
        y_todos.append(y[sel])
    return np.concatenate(y_todos), np.concatenate(pred_todos)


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
    ap.add_argument("--entrada", type=Path, default=PASTA_DADOS / "dataset" / "dataset.csv",
                    help="dataset.csv ou dataset.npz gerado pelo gera_sinteticos.py")
    ap.add_argument("--firmware", type=Path, default=PASTA_FIRMWARE)
    ap.add_argument("--modelo", type=Path, default=PASTA_MODELO)
    ap.add_argument("--cv", action="store_true", help="só validação cruzada agrupada (não exporta)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    d = carregar(args.entrada)
    Xt, yt, Xv, yv, classes = d["Xt"], d["yt"], d["Xv"], d["yv"], d["classes"]
    if len(classes) < 2:
        raise SystemExit(f"Só existe a classe {classes}. Grave outras classes (e 'nenhum') primeiro.")
    if indice_nenhuma(classes) is None:
        print("ATENÇÃO: não há classe 'nenhum': o falso aceite não pode ser medido.")

    print(f"classes: {classes}")
    print(f"treino: {len(Xt)} | validação (só reais): {len(Xv)}")
    sessoes = {str(o).split(":")[0] for o in np.concatenate([d["ot"], d["ov"]])}
    if len(sessoes) < 3:
        print(f"ATENÇÃO: {len(sessoes)} sessão(ões) nos dados: a validação é otimista "
              f"(mesma sessão, mesmas condições).")

    if args.cv:
        y, p = validacao_cruzada(d, classes)
        print(f"\nValidação cruzada agrupada ({FOLDS_CV} folds, {len(y)} gestos reais, int8): "
              f"{np.mean(p == y):.1%}")
        matriz_confusao(y, p, classes)
        for c, (r, n) in recall_por_classe(y, p, classes).items():
            print(f"  recall {c}: {r:.0%} (n={n})")
        fa = falso_aceite(y, p, classes)
        if fa is not None:
            print(f"  falso aceite ('nenhum' lido como gesto): {fa:.1%}")
        return

    params = treinar(Xt, yt, len(classes), rng)
    q = quantizar_modelo(params, Xt)

    # --- comparação float x int8 ---
    conjuntos = [("treino", Xt, yt)] + ([("validação", Xv, yv)] if len(Xv) else [])
    resultado = {}
    for nome, X, y in conjuntos:
        lf = logits_float(params, X)
        li = logits_int8(q, quantizar_entrada(X))
        pf, pi = lf.argmax(1), li.argmax(1)
        resultado[nome] = (y, pf, pi, li)
        print(f"\n[{nome}] acurácia float {np.mean(pf == y):.1%} | int8 {np.mean(pi == y):.1%} "
              f"| concordância float x int8 {np.mean(pf == pi):.1%}")
    if len(Xv):
        print("\nMatriz de confusão (validação, int8):")
        y, _, pi, li = resultado["validação"]
        matriz_confusao(y, pi, classes)
        for c, (r, n) in recall_por_classe(y, pi, classes).items():
            print(f"  recall {c}: {r:.0%} (n={n})")
        m = margem(li)
        certo = pi == y
        if certo.any():
            print(f"  margem (int8) nos acertos: mín {m[certo].min()}, mediana {int(np.median(m[certo]))}")
        if (~certo).any():
            print(f"  margem (int8) nos erros:   máx {m[~certo].max()}  (base para o limiar do controlador)")
    else:
        print("\nSem amostras de validação: métricas só no treino.")

    # --- metas ---
    nome_m = "validação" if len(Xv) else "treino"
    y, pf, pi, _ = resultado[nome_m]
    acc_f, acc_i = np.mean(pf == y), np.mean(pi == y)
    fa = falso_aceite(y, pi, classes)
    print(f"\nMetas (medidas em {nome_m}):")
    print(f"  acurácia int8 >= {ACURACIA_MIN:.0%}:           {acc_i:.1%}  {'OK' if acc_i >= ACURACIA_MIN else 'ATENÇÃO'}")
    dif = abs(acc_f - acc_i) * 100
    print(f"  |float - int8| <= {DIF_MAX_PP} p.p.:        {dif:.1f} p.p.  {'OK' if dif <= DIF_MAX_PP else 'ATENÇÃO'}")
    if fa is not None:
        n_nen = int((y == indice_nenhuma(classes)).sum())
        print(f"  falso aceite <= {FALSO_ACEITE_MAX:.0%}:              {fa:.1%}  (n={n_nen})  "
              f"{'OK' if fa <= FALSO_ACEITE_MAX else 'ATENÇÃO'}")

    # --- exportação ---
    args.firmware.mkdir(parents=True, exist_ok=True)
    args.modelo.mkdir(parents=True, exist_ok=True)
    np.savez(args.modelo / "modelo.npz", W1=q["W1"], b1=q["b1"], W2=q["W2"], b2=q["b2"],
             mult=q["mult"], shift=q["shift"], classes=np.array(classes))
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
    print(f"Flash dos pesos: {flash} bytes (int8 + biases int32) | RAM da rede: ~{ram} bytes (estimativas)")
    print(f"Requantização da oculta: mult={q['mult']}, shift={q['shift']}")
    print(f"Arquivos em: {args.firmware} e {args.modelo}")


if __name__ == "__main__":
    main()
