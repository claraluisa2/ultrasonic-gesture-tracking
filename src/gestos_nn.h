/*
 * Inferência do MLP de gestos em inteiros (int8 / int32). Sem malloc, sem float na rede.
 * Depende de model.h (gerado por treinar_exportar.py).
 *
 * Uso típico no firmware:
 *     int8_t x[GNN_N_ENTRADA];
 *     gnn_quantizar_entrada(features, x);        // features: float[GNN_N_ENTRADA]
 *     int32_t margem;
 *     int classe = gnn_classificar(x, &margem);  // GNN_CLASSES[classe]
 * margem = (maior logit) - (segundo maior): quanto maior, mais confiante.
 */
#pragma once
#include <stdint.h>
#include <math.h>
#include "model.h"

/* float -> int8: floor(f * 64 + 0.5), saturado (mesma conta do Python) */
static inline void gnn_quantizar_entrada(const float *f, int8_t *q) {
    for (int i = 0; i < GNN_N_ENTRADA; i++) {
        int v = (int)floorf(f[i] * (float)GNN_ENTRADA_ESCALA + 0.5f);
        q[i] = (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
    }
}

static inline int gnn_classificar(const int8_t *x, int32_t *margem) {
    int8_t h[GNN_N_OCULTA];

    for (int j = 0; j < GNN_N_OCULTA; j++) {
        int32_t acc = GNN_B1[j];
        for (int i = 0; i < GNN_N_ENTRADA; i++) {
            acc += (int32_t)x[i] * (int32_t)GNN_W1[j][i];
        }
        if (acc < 0) acc = 0;                                   /* ReLU */
        int64_t v = ((int64_t)acc * GNN_M1 + (1LL << (GNN_SHIFT1 - 1))) >> GNN_SHIFT1;
        h[j] = (int8_t)(v > 127 ? 127 : v);                     /* volta para int8 */
    }

    int melhor_idx = 0;
    int32_t melhor = INT32_MIN, segundo = INT32_MIN;
    for (int k = 0; k < GNN_N_SAIDA; k++) {
        int32_t acc = GNN_B2[k];
        for (int j = 0; j < GNN_N_OCULTA; j++) {
            acc += (int32_t)h[j] * (int32_t)GNN_W2[k][j];
        }
        if (acc > melhor) {
            segundo = melhor;
            melhor = acc;
            melhor_idx = k;
        } else if (acc > segundo) {
            segundo = acc;
        }
    }
    if (margem) *margem = melhor - segundo;
    return melhor_idx;
}
