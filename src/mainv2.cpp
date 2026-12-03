
#include <Arduino.h>
#include "include/gestos_nn.h"
#include "include/test_vectors.h"

static const unsigned long INTERVALO_TESTE = 10000;

void executarTestes() {
    int acertos = 0;

    Serial.println();
    Serial.println("========================================");
    Serial.println(" TESTE DA REDE NEURAL - ESP32-S3");
    Serial.println("========================================");

    Serial.printf("Entradas: %d\n", GNN_N_ENTRADA);
    Serial.printf("Neuronios ocultos: %d\n", GNN_N_OCULTA);
    Serial.printf("Classes: %d\n", GNN_N_SAIDA);
    Serial.printf("Vetores de teste: %d\n", GNN_N_TESTES);

    Serial.println();
    Serial.println("Comparacao Python x C++:");
    Serial.println("----------------------------------------");

    for (int i = 0; i < GNN_N_TESTES; i++) {
        int32_t margem = 0;

        int classe = gnn_classificar(
            GNN_TESTE_X[i],
            &margem
        );

        int classe_esperada = GNN_TESTE_CLASSE[i];
        int32_t margem_esperada = GNN_TESTE_MARGEM[i];

        bool classe_ok = (classe == classe_esperada);
        bool margem_ok = (margem == margem_esperada);

        if (classe_ok && margem_ok) {
            acertos++;
        }

        Serial.printf(
            "Vetor %02d | Classe: %s | Esperada: %s | ",
            i + 1,
            GNN_CLASSES[classe],
            GNN_CLASSES[classe_esperada]
        );

        Serial.printf(
            "Margem: %ld | Esperada: %ld | ",
            (long)margem,
            (long)margem_esperada
        );

        Serial.println(
            (classe_ok && margem_ok) ? "OK" : "ERRO"
        );
    }

    Serial.println("----------------------------------------");

    Serial.printf(
        "Resultado: %d/%d correspondencias exatas\n",
        acertos,
        GNN_N_TESTES
    );

    // ----------------------------------------
    // MEDICAO DO TEMPO DE INFERENCIA
    // ----------------------------------------

    const int REPETICOES = 50;

    uint32_t inicio = micros();

    volatile int resultado = 0;

    for (int r = 0; r < REPETICOES; r++) {
        for (int i = 0; i < GNN_N_TESTES; i++) {
            int32_t margem = 0;

            resultado += gnn_classificar(
                GNN_TESTE_X[i],
                &margem
            );
        }
    }

    uint32_t fim = micros();

    uint32_t total_inferencias =
        REPETICOES * GNN_N_TESTES;

    float tempo_medio =
        (float)(fim - inicio) / total_inferencias;

    Serial.println();
    Serial.println("Medicao de desempenho:");
    Serial.println("----------------------------------------");

    Serial.printf(
        "Total de inferencias: %lu\n",
        (unsigned long)total_inferencias
    );

    Serial.printf(
        "Tempo total: %lu us\n",
        (unsigned long)(fim - inicio)
    );

    Serial.printf(
        "Tempo medio por inferencia: %.2f us\n",
        tempo_medio
    );

    Serial.printf(
        "Resultado auxiliar: %d\n",
        (int)resultado
    );

    Serial.println("========================================");
}

void setup() {
    Serial.begin(115200);

    delay(1500);

    Serial.println("Inicializando teste...");
    executarTestes();
}

void loop() {
    delay(INTERVALO_TESTE);
    executarTestes();
}
