
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# Mesmo processamento de gera_sinteticos.py
PASTA = Path(__file__).resolve().parent.parent / "dados"

PERIODO_MS = 70
N_PONTOS = 16
ESCALA_CM = 50.0
JANELA_S = 3.0
JANELA_MOV = 8
DESLOC_MIN_CM = 3.0
EPS_LIMIAR = 1e-4
MARGEM = 1
MIN_AMOSTRAS = 8
FRACAO_VALIDA_MIN = 0.70
EPS_DESC = 1e-3


def mediana3(v):
    p = np.pad(v, 1, mode="edge")
    return np.median(sliding_window_view(p, 3), axis=1)


def limpar(t, d1, d2):
    saida = []

    for d in (d1, d2):
        d = np.where(d > 0, d, np.nan)
        ok = ~np.isnan(d)

        if ok.mean() < FRACAO_VALIDA_MIN:
            return None

        saida.append(np.interp(t, t[ok], d[ok]))

    return saida


def recortar(x, y):
    xs, ys = mediana3(x), mediana3(y)

    if len(xs) < JANELA_MOV:
        return None

    jx = sliding_window_view(xs, JANELA_MOV)
    jy = sliding_window_view(ys, JANELA_MOV)

    desloc = np.maximum(
        jx.max(axis=1) - jx.min(axis=1),
        jy.max(axis=1) - jy.min(axis=1)
    )

    ativas = np.flatnonzero(desloc > DESLOC_MIN_CM + EPS_LIMIAR)

    if ativas.size == 0:
        return None

    i0 = max(ativas[0] - MARGEM, 0)
    i1 = min(ativas[-1] + JANELA_MOV + MARGEM, len(x))

    return i0, i1


def preparar(t, d1, d2, classe):
    limpo = limpar(t, d1, d2)

    if limpo is None:
        return None, "muitas leituras inválidas"

    x, y = limpo
    corte = recortar(x, y)

    if corte is None:
        if classe != "nenhum":
            return None, "sem movimento"
        corte = (0, len(x))

    i0, i1 = corte

    if i1 - i0 < MIN_AMOSTRAS:
        return None, "gesto curto demais"

    return {
        "t": t[i0:i1] - t[i0],
        "x": x[i0:i1],
        "y": y[i0:i1]
    }, None


def descritores(pts):
    seg = np.diff(pts, axis=0)
    comp = np.hypot(seg[:, 0], seg[:, 1])

    caminho = comp.sum()
    desloc = np.hypot(
        pts[-1, 0] - pts[0, 0],
        pts[-1, 1] - pts[0, 1]
    )

    cruz = (
        seg[:-1, 0] * seg[1:, 1]
        - seg[:-1, 1] * seg[1:, 0]
    )

    return np.array([
        pts[:, 0].max() - pts[:, 0].min(),
        pts[:, 1].max() - pts[:, 1].min(),
        caminho / 2.0,
        desloc / max(caminho, EPS_DESC),
        cruz.sum() / max((comp[:-1] * comp[1:]).sum(), EPS_DESC)
    ])


def extrair_features(p):
    tn = np.linspace(p["t"][0], p["t"][-1], N_PONTOS)

    pts = np.column_stack([
        np.interp(tn, p["t"], p["x"]),
        np.interp(tn, p["t"], p["y"])
    ]) / ESCALA_CM

    dur = p["t"][-1] / 1000.0 / JANELA_S

    return np.concatenate([
        pts.ravel(),
        [dur],
        descritores(pts)
    ]).astype(np.float32)


def main():
    arquivos = [
        PASTA / "S_20261201_154743" / "dados.csv",
        PASTA / "S_20261202_100807" / "dados.csv"
    ]

    resultados = []

    for arquivo in arquivos:
        df = pd.read_csv(arquivo)

        for (sessao, num), grupo in df.groupby(
            ["sessao", "amostra"], sort=True
        ):
            classe = str(grupo["gesto"].iloc[0])

            t = (
                grupo["tempo_ms"].to_numpy(float)
                - grupo["tempo_ms"].iloc[0]
            )

            d1 = grupo["d1"].to_numpy(float)
            d2 = grupo["d2"].to_numpy(float)

            p, motivo = preparar(t, d1, d2, classe)

            if p is None:
                print(f"DESCARTADA: {sessao}:{num} ({classe}) - {motivo}")
                continue

            f = extrair_features(p)

            linha = {
                "sessao": sessao,
                "amostra": num,
                "classe": classe,
                "leituras_recortadas": len(p["t"])
            }

            for i, valor in enumerate(f):
                linha[f"F{i}"] = valor

            resultados.append(linha)

    if not resultados:
        print("Nenhuma amostra válida encontrada.")
        return

    saida = PASTA / "features_python.csv"
    pd.DataFrame(resultados).to_csv(saida, index=False)

    print("\nRESUMO")
    print("Amostras processadas:", len(resultados))
    print(pd.DataFrame(resultados)["classe"].value_counts())
    print("\nArquivo gerado:", saida)


if __name__ == "__main__":
    main()
