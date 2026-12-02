/*
 * Confere a inferência em C (gestos_nn.h) contra o Python (test_vectors.h).
 * Compilar e rodar no PC:
 *     gcc -O2 -Wall -o teste_gestos_nn teste_gestos_nn.c -lm
 *     ./teste_gestos_nn
 * model.h, test_vectors.h e gestos_nn.h precisam estar na mesma pasta.
 */
#include <stdio.h>
#include "gestos_nn.h"
#include "test_vectors.h"

int main(void) {
    int ok = 0;
    printf("rede: %d -> %d -> %d\n\n", GNN_N_ENTRADA, GNN_N_OCULTA, GNN_N_SAIDA);
    for (int t = 0; t < GNN_N_TESTES; t++) {
        int32_t margem = 0;
        int classe = gnn_classificar(GNN_TESTE_X[t], &margem);
        int bate = (classe == GNN_TESTE_CLASSE[t]) && (margem == GNN_TESTE_MARGEM[t]);
        ok += bate;
        printf("vetor %2d | C: %-6s margem %6ld | Python: %-6s margem %6ld | %s\n",
               t, GNN_CLASSES[classe], (long)margem,
               GNN_CLASSES[GNN_TESTE_CLASSE[t]], (long)GNN_TESTE_MARGEM[t],
               bate ? "OK" : "DIFERENTE");
    }
    printf("\n%d/%d vetores iguais (classe e margem)\n", ok, GNN_N_TESTES);
    return ok == GNN_N_TESTES ? 0 : 1;
}
