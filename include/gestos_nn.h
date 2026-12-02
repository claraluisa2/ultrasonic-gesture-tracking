/*
 * gestos_nn.h - motor de inferência da rede 38 -> 16 -> 4, só com inteiros.
 * Usa as tabelas e macros de model.h. Faz as mesmas contas de logits_int8()
 * do treinar_exportar.py (bit a bit).
 *
 *   entrada : int8[GNN_N_ENTRADA]  (feature * 64, arredondada)
 *   oculta  : acc = B1[i] + sum(W1[i][j] * x[j]);  ReLU;
 *             h = (acc * M1 + 2^(SHIFT1-1)) >> SHIFT1  (int64), limitado a 127
 *   saída   : y[k] = B2[k] + sum(W2[k][i] * h[i])
 *   classe  : índice do maior y (empate fica com o menor índice)
 *   margem  : maior y - segundo maior y (quanto maior, mais confiante)
 */
#pragma once
#include <stdint.h>
#include "model.h"

static inline int gnn_classificar(const int8_t *x, int32_t *margem) {
    int8_t h[GNN_N_OCULTA];

    for (int i = 0; i < GNN_N_OCULTA; i++) {
        int32_t acc = GNN_B1[i];
        for (int j = 0; j < GNN_N_ENTRADA; j++)
            acc += (int32_t)GNN_W1[i][j] * (int32_t)x[j];
        if (acc < 0) acc = 0;                                   // ReLU
        int64_t v = ((int64_t)acc * (int64_t)GNN_M1
                     + ((int64_t)1 << (GNN_SHIFT1 - 1))) >> GNN_SHIFT1;
        h[i] = (int8_t)(v > 127 ? 127 : v);
    }

    int32_t melhor = INT32_MIN, segundo = INT32_MIN;
    int classe = 0;
    for (int k = 0; k < GNN_N_SAIDA; k++) {
        int32_t y = GNN_B2[k];
        for (int i = 0; i < GNN_N_OCULTA; i++)
            y += (int32_t)GNN_W2[k][i] * (int32_t)h[i];
        if (y > melhor)       { segundo = melhor; melhor = y; classe = k; }
        else if (y > segundo) { segundo = y; }
    }
    if (margem) *margem = (int32_t)((int64_t)melhor - (int64_t)segundo);
    return classe;
}
