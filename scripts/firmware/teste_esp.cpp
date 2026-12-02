/*
 * Teste da rede NO ESP32-S3 (sem sensores): roda os 20 vetores de test_vectors.h,
 * compara classe e margem com o Python e mede o tempo de uma inferência.
 *
 * Como usar (PlatformIO, framework Arduino):
 *   - projeto separado (ou troque o main.cpp dos sensores por este, guardando uma cópia);
 *   - copie para a mesma pasta de código (src/ ou include/): gestos_nn.h, model.h, test_vectors.h;
 *   - grave, abra o monitor serial em 115200 e leia o resultado (ele repete a cada 10 s).
 */
#include <Arduino.h>
#include "gestos_nn.h"
#include "test_vectors.h"

static volatile int g_sorvedouro;   // impede o compilador de descartar as inferências medidas

static void rodar_teste() {
    Serial.printf("\n=== teste da rede: %d -> %d -> %d ===\n", GNN_N_ENTRADA, GNN_N_OCULTA, GNN_N_SAIDA);
    int ok = 0;
    for (int t = 0; t < GNN_N_TESTES; t++) {
        int32_t margem = 0;
        int classe = gnn_classificar(GNN_TESTE_X[t], &margem);
        bool bate = (classe == GNN_TESTE_CLASSE[t]) && (margem == GNN_TESTE_MARGEM[t]);
        ok += bate;
        Serial.printf("vetor %2d | ESP: %-6s margem %6ld | Python: %-6s margem %6ld | %s\n",
                      t, GNN_CLASSES[classe], (long)margem,
                      GNN_CLASSES[GNN_TESTE_CLASSE[t]], (long)GNN_TESTE_MARGEM[t],
                      bate ? "OK" : "DIFERENTE");
    }
    Serial.printf("%d/%d vetores iguais (classe e margem)\n", ok, GNN_N_TESTES);

    // tempo: 50 voltas x 20 vetores = 1000 inferências
    const int VOLTAS = 50;
    int32_t margem = 0;
    uint32_t t0 = micros();
    for (int r = 0; r < VOLTAS; r++)
        for (int t = 0; t < GNN_N_TESTES; t++)
            g_sorvedouro = gnn_classificar(GNN_TESTE_X[t], &margem);
    uint32_t dt = micros() - t0;
    Serial.printf("tempo: %.1f us por inferencia (media de %d)\n",
                  (double)dt / (VOLTAS * GNN_N_TESTES), VOLTAS * GNN_N_TESTES);
}

void setup() {
    Serial.begin(115200);
    delay(1500);
}

void loop() {
    rodar_teste();
    delay(10000);
}
