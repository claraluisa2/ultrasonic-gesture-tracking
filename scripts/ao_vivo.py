"""
Monitoramento em tempo real + coleta guiada dos sensores HC-SR04.

Serial esperada (firmware v1, ponto médio, INTERVALO_SENSORES_MS = 20):
    tempo_ms,d1,d2

Controles:
    R = inicia uma coleta
    C = limpa o histórico visual
    S = mostra estatísticas das leituras brutas
    Q = fecha a janela

A coleta é realizada sem interromper o monitoramento.
Os dados brutos são preservados, inclusive -1 (sensor inválido).

Tempo: todo o tempo salvo (tempo_ms, t_rel_ms, duração, janela de coleta)
vem do relógio do ESP32. O relógio do PC só é usado para a contagem
regressiva e como seguro caso a serial pare de chegar.
"""

import collections
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import serial

# Desliga os atalhos padrão do matplotlib que colidem com os nossos
# (s = salvar figura, q = sair, r = home, c = voltar, f = tela cheia...).
# Precisa ser feito ANTES de criar a figura.
for _k in (
    "keymap.save",
    "keymap.quit",
    "keymap.quit_all",
    "keymap.home",
    "keymap.back",
    "keymap.forward",
    "keymap.fullscreen",
    "keymap.grid",
    "keymap.yscale",
    "keymap.xscale",
):
    if _k in plt.rcParams:
        plt.rcParams[_k] = []

from matplotlib.animation import FuncAnimation  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.widgets import TextBox  # noqa: E402


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

PORTA = "COM4"            # No Linux, provavelmente será /dev/ttyUSB0
BAUDRATE = 115200

# Identificação do firmware. Grave junto de cada amostra para nunca
# misturar dados coletados com firmwares diferentes.
FIRMWARE = "v1_ponto_medio_20ms"

JANELA_S = 4.0            # Histórico visual em segundos
LIM_CM = (0, 22)          # Limites dos gráficos (firmware descarta > 20 cm)
AREA_UTIL = (5, 15)       # Área de referência do gesto (ajuste ao gesto real)

ALFA = 0.5                # Suavização exponencial

DURACAO_COLETA = 3.0      # Duração de cada gesto (medida no relógio do ESP32)
CONTAGEM_REGRESSIVA = 3   # Tempo para se preparar antes da coleta

# Período nominal do firmware e limite para considerar um "buraco".
PERIODO_ESP_MS = 70
LIMITE_BURACO_MS = 85     # dt acima disso = ressincronização ou linha perdida

# Se a serial parar de chegar durante a gravação, salva após este tempo extra.
SEGURO_EXTRA_S = 1.0

# Sem dados válidos por mais que isso = considera a serial parada.
TIMEOUT_SEM_DADOS_S = 1.0

# Número máximo de pontos mantidos nos gráficos.
# Os dados salvos em CSV não são limitados por este valor.
MAX_PONTOS_GRAFICO = 200

# Pasta "dados" ao lado da pasta onde está este script.
PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"


# ============================================================
# 2. FILTRO DOS SENSORES
# ============================================================

class FiltroCausal:
    """
    Filtro composto por:
    1. Mediana das últimas 3 leituras válidas.
    2. Média exponencial.

    Ele é utilizado somente para visualização.

    A coleta salva os dados brutos, para que possamos decidir
    o pré-processamento posteriormente.
    """

    def __init__(self, alfa):
        self.alfa = alfa
        self.reiniciar()

    def reiniciar(self):
        self.recentes = collections.deque(maxlen=3)
        self.y = np.nan
        self.falhas_seguidas = 0

    def passo(self, x):
        # Leitura inválida: não inventamos uma distância.
        if np.isnan(x):
            self.falhas_seguidas += 1

            # Após muitas falhas, descartamos o estado anterior.
            if self.falhas_seguidas >= 5:
                self.reiniciar()
                self.falhas_seguidas = 5

            return np.nan

        self.falhas_seguidas = 0
        self.recentes.append(x)

        # A mediana reduz o efeito de picos isolados.
        mediana = float(np.median(self.recentes))

        # A média exponencial suaviza as oscilações.
        if np.isnan(self.y):
            self.y = mediana
        else:
            self.y = self.alfa * mediana + (1 - self.alfa) * self.y

        return self.y


# ============================================================
# 3. INTERPRETAÇÃO DA SERIAL
# ============================================================

def interpretar(linha):
    """
    Converte uma linha serial:
        tempo_ms,d1,d2

    Retorna:
        (tempo, d1_bruto, d2_bruto, d1_plot, d2_plot)  ou None

    Para os gráficos, -1 vira NaN.
    O valor bruto original continua disponível para ser salvo.
    """

    partes = linha.strip().split(",")

    if len(partes) != 3:
        return None

    try:
        tempo = int(partes[0])
        d1 = float(partes[1])
        d2 = float(partes[2])
    except ValueError:
        return None

    d1_plot = d1 if d1 > 0 else np.nan
    d2_plot = d2 if d2 > 0 else np.nan

    return tempo, d1, d2, d1_plot, d2_plot


# ============================================================
# 4. PAINEL PRINCIPAL
# ============================================================

class Painel:

    def __init__(self, ser):

        self.ser = ser

        # Buffer de bytes recebidos (linhas podem chegar partidas).
        self.rx = b""

        # Histórico dos gráficos.
        self.t = collections.deque()
        self.r1 = collections.deque()
        self.r2 = collections.deque()
        self.f1 = collections.deque()
        self.f2 = collections.deque()

        self.filtro1 = FiltroCausal(ALFA)
        self.filtro2 = FiltroCausal(ALFA)

        self.leituras = 0
        self.falhas = 0

        # Último carimbo do ESP32 e última chegada de dado (relógio do PC).
        self.t_esp_anterior = None
        self.ultimo_rx = 0.0

        # ------------------------------------------------------
        # Controle da coleta
        # ------------------------------------------------------

        self.estado = "pronto"
        # Estados possíveis:
        # pronto, contagem, gravando

        self.instante_estado = 0.0
        self.inicio_gravacao = 0.0   # relógio do PC (só para o seguro)

        # Relógio do ESP32 da gravação.
        self.t0_esp = None           # carimbo da primeira amostra gravada
        self.fim_pendente = False    # a janela fechou pelo relógio do ESP32

        self.buffer_amostra = []
        self.numero_amostra = 0

        # Contador global de linhas no CSV mestre.
        self.indice_global = 0

        # ------------------------------------------------------
        # Criação da sessão
        # ------------------------------------------------------

        data_sessao = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.id_sessao = f"S_{data_sessao}"

        self.pasta_sessao = PASTA_DADOS / self.id_sessao
        self.pasta_sessao.mkdir(parents=True, exist_ok=True)

        self.arquivo_dados = self.pasta_sessao / "dados.csv"
        self.arquivo_segmentos = self.pasta_sessao / "segmentos.csv"

        self.inicializar_csv()

        # ------------------------------------------------------
        # Interface gráfica
        # ------------------------------------------------------

        self.fig = plt.figure(figsize=(13, 8))

        # Reservamos espaço inferior para os campos de coleta.
        self.fig.subplots_adjust(bottom=0.28)

        grade = self.fig.add_gridspec(2, 2, width_ratios=[1, 1.2])

        self.ax_xy = self.fig.add_subplot(grade[:, 0])
        self.ax_d1 = self.fig.add_subplot(grade[0, 1])
        self.ax_d2 = self.fig.add_subplot(grade[1, 1], sharex=self.ax_d1)

        self.configurar_grafico_xy()
        self.configurar_graficos_temporais()
        self.criar_controles()

        # Evento de teclado.
        self.fig.canvas.mpl_connect("key_press_event", self.tecla)

        self.fig.tight_layout(rect=(0, 0.24, 1, 1))

    # ==========================================================
    # 5. CRIAÇÃO DOS CSVs
    # ==========================================================

    def inicializar_csv(self):

        # CSV principal: cada linha representa uma leitura.
        with open(self.arquivo_dados, "w", newline="", encoding="utf-8") as arq:
            csv.writer(arq).writerow([
                "tempo_ms",      # relógio do ESP32
                "t_rel_ms",      # tempo_ms - tempo_ms da 1ª leitura do gesto
                "d1",
                "d2",
                "gesto",
                "pessoa",
                "objeto",
                "sessao",
                "amostra",
            ])

        # CSV secundário: índice de cada gesto coletado.
        with open(self.arquivo_segmentos, "w", newline="", encoding="utf-8") as arq:
            csv.writer(arq).writerow([
                "amostra",
                "gesto",
                "pessoa",
                "objeto",
                "sessao",
                "modo",
                "inicio_idx",
                "fim_idx",
                "inicio_ms",
                "fim_ms",
                "duracao_ms",
                "quantidade_leituras",
                "falhas",
                "percentual_falhas",
            ])

    # ==========================================================
    # 6. CONFIGURAÇÃO DOS GRÁFICOS
    # ==========================================================

    def configurar_grafico_xy(self):

        ax = self.ax_xy

        ax.set_xlim(*LIM_CM)
        ax.set_ylim(*LIM_CM)
        ax.set_aspect("equal")

        ax.grid(alpha=0.3)

        ax.set_xlabel("d1 (cm) → x")
        ax.set_ylabel("d2 (cm) → y")

        # Área de referência para realização do gesto.
        ax.add_patch(
            Rectangle(
                (AREA_UTIL[0], AREA_UTIL[0]),
                AREA_UTIL[1] - AREA_UTIL[0],
                AREA_UTIL[1] - AREA_UTIL[0],
                fill=False,
                linestyle="--",
                color="gray",
            )
        )

        # Trajetória bruta em cinza.
        self.bruto_xy, = ax.plot([], [], ".", color="lightgray", markersize=5)

        # Trajetória filtrada.
        self.trilha, = ax.plot([], [], "-", color="C0", alpha=0.4)

        # Pontos coloridos conforme o tempo.
        self.pontos = ax.scatter([], [], s=25)
        self.pontos.set_cmap("viridis")
        self.pontos.set_clim(0, JANELA_S)

        # Último ponto filtrado.
        self.atual, = ax.plot([], [], "o", color="red", markersize=10)

    def configurar_graficos_temporais(self):

        for eixo, nome in ((self.ax_d1, "d1 (cm)"), (self.ax_d2, "d2 (cm)")):
            eixo.set_ylim(*LIM_CM)
            eixo.set_ylabel(nome)
            eixo.grid(alpha=0.3)

        self.ax_d1.set_xlim(-JANELA_S, 0)
        self.ax_d2.set_xlabel("tempo (s) — 0 = leitura mais recente")

        # Leituras brutas.
        self.b1, = self.ax_d1.plot([], [], ".", color="lightgray", markersize=5)
        self.b2, = self.ax_d2.plot([], [], ".", color="lightgray", markersize=5)

        # Leituras filtradas.
        self.l1, = self.ax_d1.plot([], [], "-", color="C0")
        self.l2, = self.ax_d2.plot([], [], "-", color="C1")

        # Marca leituras inválidas.
        self.x1, = self.ax_d1.plot([], [], "rx")
        self.x2, = self.ax_d2.plot([], [], "rx")

    # ==========================================================
    # 7. CONTROLES DA COLETA
    # ==========================================================

    def criar_controles(self):

        # Campos para identificação dos dados.
        ax_gesto = self.fig.add_axes([0.08, 0.15, 0.25, 0.045])
        ax_pessoa = self.fig.add_axes([0.38, 0.15, 0.20, 0.045])
        ax_objeto = self.fig.add_axes([0.63, 0.15, 0.20, 0.045])

        self.txt_gesto = TextBox(ax_gesto, "Gesto: ", initial="circulo")
        self.txt_pessoa = TextBox(ax_pessoa, "Pessoa: ", initial="P01")
        self.txt_objeto = TextBox(ax_objeto, "Objeto: ", initial="O01")

        # Texto de status.
        self.status = self.fig.text(
            0.5, 0.08,
            "PRONTO | R = iniciar coleta",
            ha="center",
            fontsize=12,
            weight="bold",
        )

        self.fig.text(
            0.5, 0.035,
            "R: coletar | C: limpar | S: estatísticas | Q: sair",
            ha="center",
            fontsize=10,
        )

        self.fig.text(
            0.5, 0.005,
            f"Sessão: {self.id_sessao} | Firmware: {FIRMWARE}",
            ha="center",
            fontsize=8,
        )

    # ==========================================================
    # 8. CONTROLE POR TECLADO
    # ==========================================================

    def digitando(self):
        """True se algum campo de texto está com o foco de digitação."""
        return any(
            getattr(tb, "capturekeystrokes", False)
            for tb in (self.txt_gesto, self.txt_pessoa, self.txt_objeto)
        )

    def tecla(self, evento):

        # Não executar atalhos enquanto o usuário digita em um campo.
        if self.digitando():
            return

        tecla = (evento.key or "").lower()

        if tecla == "r":
            self.iniciar_coleta()

        elif tecla == "c":
            self.limpar_graficos()

        elif tecla == "s":
            self.estatisticas()

        elif tecla == "q":
            plt.close(self.fig)

    # ==========================================================
    # 9. INÍCIO DA COLETA
    # ==========================================================

    def iniciar_coleta(self):

        # Não permite iniciar outra coleta enquanto uma estiver ativa.
        if self.estado != "pronto":
            print("Já existe uma coleta em andamento.")
            return

        # Sem dados chegando, a coleta nunca fecharia.
        if time.monotonic() - self.ultimo_rx > TIMEOUT_SEM_DADOS_S:
            self.status.set_text("Sem dados do ESP32. Verifique a serial.")
            print("Coleta recusada: nenhuma leitura recente na serial.")
            return

        # Verifica os campos de identificação.
        gesto = self.txt_gesto.text.strip()
        pessoa = self.txt_pessoa.text.strip()
        objeto = self.txt_objeto.text.strip()

        if not gesto or not pessoa or not objeto:
            self.status.set_text("Preencha gesto, pessoa e objeto!")
            return

        self.numero_amostra += 1

        self.buffer_amostra = []
        self.t0_esp = None
        self.fim_pendente = False

        self.estado = "contagem"
        self.instante_estado = time.monotonic() + CONTAGEM_REGRESSIVA

        self.status.set_text(
            f"Prepare-se: {gesto.upper()} | Amostra {self.numero_amostra}"
        )

        print(f"\nPreparando amostra {self.numero_amostra}: {gesto}...")

    def abortar_coleta(self, motivo):
        """Descarta a amostra em andamento (reset do ESP32, por exemplo)."""
        if self.estado == "pronto":
            return

        print(f"Coleta abortada: {motivo}")
        self.status.set_text(f"Coleta abortada: {motivo} | R = tentar de novo")

        self.numero_amostra -= 1   # mantém a numeração contínua
        self.buffer_amostra = []
        self.t0_esp = None
        self.fim_pendente = False
        self.estado = "pronto"

    # ==========================================================
    # 10. RECEPÇÃO E ARMAZENAMENTO DAS LEITURAS
    # ==========================================================

    def ler_serial(self):

        # Acumula tudo o que chegou. Uma linha pode vir partida entre
        # duas leituras; só processamos linhas completas (terminadas em \n).
        n = self.ser.in_waiting
        if n:
            self.rx += self.ser.read(n)

        if b"\n" not in self.rx:
            # Proteção contra lixo sem quebra de linha crescendo sem fim.
            if len(self.rx) > 4096:
                self.rx = b""
            return

        *linhas, self.rx = self.rx.split(b"\n")

        for bruto in linhas:

            linha = bruto.decode("utf-8", errors="ignore")

            amostra = interpretar(linha)

            if amostra is None:
                continue

            t, a_bruto, b_bruto, a, b = amostra

            # --------------------------------------------------
            # Verificação do carimbo do ESP32
            # --------------------------------------------------
            if self.t_esp_anterior is not None and t <= self.t_esp_anterior:

                if t < self.t_esp_anterior - 1000:
                    # Relógio voltou muito: o ESP32 reiniciou.
                    print("ESP32 reiniciou (tempo voltou).")
                    self.abortar_coleta("ESP32 reiniciou")
                    self.limpar_graficos()
                else:
                    # Linha repetida ou corrompida: ignora.
                    continue

            self.t_esp_anterior = t
            self.ultimo_rx = time.monotonic()

            # --------------------------------------------------
            # Histórico do monitoramento
            # --------------------------------------------------
            self.t.append(t)
            self.r1.append(a)
            self.r2.append(b)

            self.f1.append(self.filtro1.passo(a))
            self.f2.append(self.filtro2.passo(b))

            self.leituras += 2
            self.falhas += int(np.isnan(a)) + int(np.isnan(b))

            # Limita o tamanho do histórico gráfico.
            while len(self.t) > MAX_PONTOS_GRAFICO:
                self.t.popleft()
                self.r1.popleft()
                self.r2.popleft()
                self.f1.popleft()
                self.f2.popleft()

            # --------------------------------------------------
            # Gravação: o tempo vem do relógio do ESP32
            # --------------------------------------------------
            if self.estado == "gravando" and not self.fim_pendente:

                if self.t0_esp is None:
                    self.t0_esp = t     # primeira amostra = t_rel 0

                t_rel = t - self.t0_esp

                if t_rel >= DURACAO_COLETA * 1000:
                    # A janela fechou. Esta amostra já está fora dela.
                    self.fim_pendente = True
                else:
                    # Guarda valores brutos, incluindo -1.
                    self.buffer_amostra.append([t, t_rel, a_bruto, b_bruto])

    # ==========================================================
    # 11. SALVAMENTO DA AMOSTRA
    # ==========================================================

    def salvar_amostra(self):

        if not self.buffer_amostra:
            self.status.set_text("Nenhuma leitura capturada. Amostra descartada.")
            self.numero_amostra -= 1
            self.estado = "pronto"
            self.t0_esp = None
            self.fim_pendente = False
            return

        gesto = self.txt_gesto.text.strip()
        pessoa = self.txt_pessoa.text.strip()
        objeto = self.txt_objeto.text.strip()

        n = len(self.buffer_amostra)

        # Índice inicial no CSV mestre.
        inicio_idx = self.indice_global

        # Instantes inicial e final (millis do ESP32).
        inicio_ms = self.buffer_amostra[0][0]
        fim_ms = self.buffer_amostra[-1][0]

        # Índice final exclusivo: a próxima linha a ser escrita.
        fim_idx = inicio_idx + n

        # ------------------------------------------------------
        # Escreve os dados brutos no CSV mestre.
        # ------------------------------------------------------

        with open(self.arquivo_dados, "a", newline="", encoding="utf-8") as arq:
            escritor = csv.writer(arq)

            for t, t_rel, d1, d2 in self.buffer_amostra:
                escritor.writerow([
                    t,
                    t_rel,
                    d1,
                    d2,
                    gesto,
                    pessoa,
                    objeto,
                    self.id_sessao,
                    self.numero_amostra,
                ])

        # ------------------------------------------------------
        # Falhas (cada sensor inválido conta separadamente).
        # ------------------------------------------------------

        total_leituras = n * 2

        falhas = sum(
            int(d1 < 0) + int(d2 < 0)
            for _, _, d1, d2 in self.buffer_amostra
        )

        percentual_falhas = 100 * falhas / total_leituras

        # ------------------------------------------------------
        # Qualidade temporal (tudo no relógio do ESP32).
        # ------------------------------------------------------

        ts = np.array([r[0] for r in self.buffer_amostra])
        dts = np.diff(ts)

        if len(dts) > 0:
            dt_medio = float(dts.mean())
            dt_max = int(dts.max())
            n_buracos = int((dts > LIMITE_BURACO_MS).sum())
        else:
            dt_medio, dt_max, n_buracos = 0.0, 0, 0

        duracao_ms = self.buffer_amostra[-1][1] - self.buffer_amostra[0][1]

        # ------------------------------------------------------
        # Registra o segmento no CSV de índices.
        # ------------------------------------------------------

        with open(self.arquivo_segmentos, "a", newline="", encoding="utf-8") as arq:
            csv.writer(arq).writerow([
                self.numero_amostra,
                gesto,
                pessoa,
                objeto,
                self.id_sessao,
                "normal",
                inicio_idx,
                fim_idx,
                inicio_ms,
                fim_ms,
                duracao_ms,
                n,
                falhas,
                round(percentual_falhas, 2),
            ])

        # Atualiza o índice global para a próxima amostra.
        self.indice_global = fim_idx

        esperado = DURACAO_COLETA * 1000 / PERIODO_ESP_MS
        aviso = ""
        if n_buracos > 0 or n < 0.9 * esperado:
            aviso = f" | ATENÇÃO: {n_buracos} buraco(s), dt máx {dt_max} ms"

        print(
            f"Salvo: amostra {self.numero_amostra} | {n} leituras | "
            f"{percentual_falhas:.1f}% de falhas | "
            f"dt médio {dt_medio:.1f} ms, máx {dt_max} ms, buracos {n_buracos}"
        )

        self.status.set_text(
            f"SALVO: {gesto} | Amostra {self.numero_amostra} | "
            f"{n} leituras | Falhas: {percentual_falhas:.1f}%"
            f"{aviso} | R = próxima"
        )

        self.estado = "pronto"
        self.buffer_amostra = []
        self.t0_esp = None
        self.fim_pendente = False

    # ==========================================================
    # 12. LIMPAR HISTÓRICO VISUAL
    # ==========================================================

    def limpar_graficos(self):

        # Limpa somente os gráficos e os filtros.
        # Não apaga nenhum arquivo de coleta.
        for fila in (self.t, self.r1, self.r2, self.f1, self.f2):
            fila.clear()

        self.filtro1.reiniciar()
        self.filtro2.reiniciar()

        self.leituras = 0
        self.falhas = 0

        print("Histórico visual limpo.")

    # ==========================================================
    # 13. ESTATÍSTICAS
    # ==========================================================

    def estatisticas(self):

        for nome, fila in (("d1", self.r1), ("d2", self.r2)):

            valores = np.array(fila, dtype=float)
            valores = valores[~np.isnan(valores)]

            if len(valores) > 3:
                print(
                    f"{nome} bruto: "
                    f"média = {valores.mean():.2f} cm | "
                    f"desvio = {valores.std():.2f} cm | "
                    f"n = {len(valores)}"
                )

        if len(self.t) > 3:
            dts = np.diff(np.array(self.t))
            print(
                f"dt (ESP32): média = {dts.mean():.1f} ms | "
                f"máx = {dts.max()} ms | "
                f"buracos (> {LIMITE_BURACO_MS} ms) = "
                f"{int((dts > LIMITE_BURACO_MS).sum())}"
            )

    # ==========================================================
    # 14. ATUALIZAÇÃO DOS GRÁFICOS E ESTADOS DA COLETA
    # ==========================================================

    def atualizar(self, _quadro=None):

        # Recebe dados da serial continuamente.
        self.ler_serial()

        # ------------------------------------------------------
        # Máquina de estados da coleta
        # ------------------------------------------------------

        agora = time.monotonic()

        if self.estado == "contagem":

            restante = self.instante_estado - agora

            if restante > 0:
                self.status.set_text(
                    f"Prepare-se! Gravação em {int(restante) + 1}"
                )
            else:
                # A contagem terminou. Começa a captura.
                # O t_rel 0 será a próxima leitura que chegar do ESP32.
                self.estado = "gravando"
                self.inicio_gravacao = agora
                self.t0_esp = None
                self.fim_pendente = False

                self.status.set_text(
                    f"GRAVANDO: {self.txt_gesto.text.upper()}!"
                )
                print("Gravando gesto...")

        elif self.estado == "gravando":

            if self.fim_pendente:
                # A janela fechou pelo relógio do ESP32.
                self.salvar_amostra()

            elif agora - self.inicio_gravacao > DURACAO_COLETA + SEGURO_EXTRA_S:
                # Seguro: a serial parou de chegar durante a gravação.
                print("Aviso: gravação encerrada pelo seguro (serial parou).")
                self.salvar_amostra()

            else:
                if self.t0_esp is not None and self.buffer_amostra:
                    decorrido = self.buffer_amostra[-1][1] / 1000.0
                else:
                    decorrido = 0.0

                self.status.set_text(
                    f"GRAVANDO... {max(DURACAO_COLETA - decorrido, 0):.1f} s"
                )

        # ------------------------------------------------------
        # Se ainda não há dados, não há gráficos para atualizar.
        # ------------------------------------------------------

        if not self.t:
            return ()

        t = np.array(self.t)
        ra = np.array(self.r1, dtype=float)
        rb = np.array(self.r2, dtype=float)
        fa = np.array(self.f1, dtype=float)
        fb = np.array(self.f2, dtype=float)

        # Tempo relativo ao ponto mais recente.
        rel = (t - t[-1]) / 1000.0

        # Mostra só a janela visual (o deque guarda mais que isso).
        vis = rel >= -JANELA_S
        t, ra, rb, fa, fb, rel = (x[vis] for x in (t, ra, rb, fa, fb, rel))

        # ------------------------------------------------------
        # Gráficos temporais
        # ------------------------------------------------------

        self.b1.set_data(rel, ra)
        self.b2.set_data(rel, rb)

        self.l1.set_data(rel, fa)
        self.l2.set_data(rel, fb)

        # Marca as falhas nos gráficos.
        falha_a = np.isnan(ra)
        falha_b = np.isnan(rb)

        self.x1.set_data(rel[falha_a], np.full(falha_a.sum(), LIM_CM[0] + 1))
        self.x2.set_data(rel[falha_b], np.full(falha_b.sum(), LIM_CM[0] + 1))

        # ------------------------------------------------------
        # Gráfico XY
        # ------------------------------------------------------

        ok_bruto = ~falha_a & ~falha_b

        self.bruto_xy.set_data(ra[ok_bruto], rb[ok_bruto])

        ok_filtrado = ~np.isnan(fa) & ~np.isnan(fb)

        self.pontos.set_offsets(np.c_[fa[ok_filtrado], fb[ok_filtrado]])
        self.pontos.set_array(-rel[ok_filtrado])

        self.trilha.set_data(fa[ok_filtrado], fb[ok_filtrado])

        if ok_filtrado.any():
            self.atual.set_data([fa[ok_filtrado][-1]], [fb[ok_filtrado][-1]])
        else:
            self.atual.set_data([], [])

        # ------------------------------------------------------
        # Porcentagem geral de falhas no monitoramento
        # ------------------------------------------------------

        pct = 100 * self.falhas / max(self.leituras, 1)

        self.ax_xy.set_title(
            f"Trajetória d1 × d2 | Leituras inválidas: {pct:.1f}%"
        )

        return ()


# ==============================================================
# 15. INICIALIZAÇÃO
# ==============================================================

def main():

    porta = sys.argv[1] if len(sys.argv) > 1 else PORTA

    print("=== MONITORAMENTO E COLETA DE GESTOS ===")
    print(f"Porta serial: {porta}")
    print(f"Firmware esperado: {FIRMWARE}")
    print("Pressione R para iniciar uma coleta.")
    print("Pressione Q para fechar.")

    try:

        with serial.Serial(porta, BAUDRATE, timeout=0.05) as ser:

            # Aguarda o ESP32 estabilizar após abrir a serial.
            time.sleep(2)
            ser.reset_input_buffer()

            painel = Painel(ser)

            # Mantém a referência para a animação não ser coletada.
            anim = FuncAnimation(  # noqa: F841
                painel.fig,
                painel.atualizar,
                interval=50,
                cache_frame_data=False,
            )

            plt.show()

    except serial.SerialException as erro:

        print(f"Erro na comunicação serial: {erro}")

    except KeyboardInterrupt:

        print("\nPrograma interrompido.")


if __name__ == "__main__":
    main()