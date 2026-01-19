import numpy as np
import matplotlib.pyplot as plt


# Parâmetros do projeto
# ------------------------

N = 21      # amostras por símbolo
Ns = 100    # número de símbolos

# Parâmetros do controlador (dados do enunciado)
alpha = 0.5
vx0 = 2.0
vy0 = 2.0
tau = 1.0

# Escolha do método para obter Y_hat:
METHOD = 'block_mean'


# Leitura do CSV complexo
# ------------------------
with open('rx_sgn_y.csv', 'r') as f:
    lines = f.readlines()

# Cada linha é um número complexo no formato textual do Python
y = np.array([complex(line.strip()) for line in lines])

# Verificações essenciais
print("Tipo do array:", type(y))
print("Tipo dos elementos:", type(y[0]))
print("Número total de amostras:", len(y))
print("Esperado:", N * Ns)
assert len(y) == N * Ns, "Número de amostras não bate com o modelo do projeto!"

print("\nPrimeiras 5 amostras:")
print(y[:5])


# Visualização inicial
# ------------------------
n = np.arange(len(y))
plt.figure(figsize=(12, 4))
plt.plot(n, np.real(y), label='Parte real')
plt.plot(n, np.imag(y), label='Parte imaginária', alpha=0.7)
plt.title('Sinal recebido y[n]')
plt.xlabel('n')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)
plt.show()

# ETAPA 1 – Mistura (Downconversion)
# ------------------------
cos_ref = np.sqrt(2) * np.cos(2 * np.pi * n / N)
sin_ref = np.sqrt(2) * np.sin(2 * np.pi * n / N)

y_R = cos_ref * y
y_I = -sin_ref * y

# Zoom temporal para inspeção
samples_to_plot = 3 * N
n_zoom = n[:samples_to_plot]

plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(n_zoom, np.real(y_R[:samples_to_plot]), label='Re{y_R[n]}')
plt.plot(n_zoom, np.imag(y_R[:samples_to_plot]), '--', label='Im{y_R[n]}')
plt.title('Sinal y_R[n] após mistura')
plt.xlabel('n')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(n_zoom, np.real(y_I[:samples_to_plot]), label='Re{y_I[n]}')
plt.plot(n_zoom, np.imag(y_I[:samples_to_plot]), '--', label='Im{y_I[n]}')
plt.title('Sinal y_I[n] após mistura')
plt.xlabel('n')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Análise espectral (apenas parte real representativa)
def plot_spectrum(signal, title):
    S = np.fft.fftshift(np.fft.fft(signal))
    f = np.linspace(-0.5, 0.5, len(S))
    plt.figure(figsize=(10, 4))
    plt.plot(f, np.abs(S))
    plt.title(title)
    plt.xlabel('Frequência normalizada')
    plt.ylabel('|S(f)|')
    plt.grid(True)
    plt.show()

plot_spectrum(np.real(y_R), 'Espectro de Re{y_R[n]}')
plot_spectrum(np.real(y_I), 'Espectro de Re{y_I[n]}')

# ETAPA 2 – Filtragem / Extração dos símbolos
# ------------------------

# Filtro FIR de média móvel
h = np.ones(N) / N

# FILTRAGEM AUXILIAR (APENAS PARA GERAÇÃO DE FIGURAS)

yR_filt_vis = np.convolve(y_R, h, mode='same')
yI_filt_vis = np.convolve(y_I, h, mode='same')

if METHOD == 'conv_sample':
    # Filtragem por convolução
    yR_filt = np.convolve(y_R, h, mode='same')
    yI_filt = np.convolve(y_I, h, mode='same')

    # Amostragem no centro do bloco
    Y_hat = np.zeros(Ns, dtype=complex)
    for m in range(Ns):
        idx = m * N + N // 2
        Y_hat[m] = yR_filt[idx] + 1j * yI_filt[idx]

elif METHOD == 'block_mean':
    # Média direta do bloco
    Y_hat = np.zeros(Ns, dtype=complex)
    for m in range(Ns):
        bloco_R = y_R[m*N:(m+1)*N]
        bloco_I = y_I[m*N:(m+1)*N]
        Y_hat[m] = np.mean(bloco_R) + 1j * np.mean(bloco_I)
else:
    raise ValueError("METHOD inválido. Use 'block_mean' ou 'conv_sample'.")


# FIGURA — Antes e depois do filtro (domínio do tempo)
samples_to_plot = 3 * N
n_zoom = np.arange(samples_to_plot)

plt.figure(figsize=(12, 6))

plt.subplot(2, 1, 1)
plt.plot(n_zoom, np.real(y_R[:samples_to_plot]), label='Antes do filtro')
plt.plot(n_zoom, np.real(yR_filt_vis[:samples_to_plot]),
         label='Depois do filtro', linewidth=2)
plt.title('Componente I (real)')
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(n_zoom, np.real(y_I[:samples_to_plot]), label='Antes do filtro')
plt.plot(n_zoom, np.real(yI_filt_vis[:samples_to_plot]),
         label='Depois do filtro', linewidth=2)
plt.title('Componente Q (imag)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('figuras/antes_depois_filtro.png', dpi=300, bbox_inches='tight')
plt.show()

# FIGURA — Espectro do sinal após a filtragem passa-baixa

S_filt = np.fft.fftshift(np.fft.fft(np.real(yR_filt_vis)))
f = np.linspace(-0.5, 0.5, len(S_filt))

plt.figure(figsize=(10, 4))
plt.plot(f, np.abs(S_filt))
plt.xlabel('Frequência normalizada')
plt.ylabel('|Y_R^{(f)}(e^{j\\omega})|')
plt.title('Espectro do sinal após a filtragem passa-baixa')
plt.grid(True)
plt.show()

# Constelação após Etapa 2
plt.figure(figsize=(6, 6))
plt.scatter(np.real(Y_hat), np.imag(Y_hat), alpha=0.7)
plt.axhline(0)
plt.axvline(0)
plt.grid(True)
plt.xlabel('Parte real')
plt.ylabel('Parte imaginária')
plt.title('Constelação após filtragem (Etapa 2)')
plt.show()


# Diagnósticos de escala / centros médios
# ------------------------

print("\n--- Diagnóstico de Y_hat ---")
print("Média dos estimados (complexa):", np.mean(Y_hat))
print("Média |Y_hat|:", np.mean(np.abs(Y_hat)))
print("Média real/imaginária:", np.mean(np.real(Y_hat)), np.mean(np.imag(Y_hat)))

# Constelação 4-QAM ideal (normalizada)
S = np.array([
    ( 1/np.sqrt(2)) + 1j*( 1/np.sqrt(2)),  # S1
    (-1/np.sqrt(2)) + 1j*( 1/np.sqrt(2)),  # S2
    (-1/np.sqrt(2)) - 1j*( 1/np.sqrt(2)),  # S3
    ( 1/np.sqrt(2)) - 1j*( 1/np.sqrt(2))   # S4
])

# Decisão preliminar para agrupar por símbolo e ver centros médios
decided_prelim = np.array([S[np.argmin(np.abs(Y_hat[m] - S))] for m in range(Ns)])
for i, s in enumerate(S):
    mask = (decided_prelim == s)
    if np.any(mask):
        print(f"Centro médio para símbolo {i+1} ({s}):",
              np.mean(np.real(Y_hat[mask])), np.mean(np.imag(Y_hat[mask])), "count:", mask.sum())
 

# ETAPA 3 — Decisão final por mínima distância
# ------------------------
X_hat = np.zeros(Ns, dtype=complex)
for m in range(Ns):
    distances = np.abs(Y_hat[m] - S)
    X_hat[m] = S[np.argmin(distances)]

# Visualizar decisão sobre a constelação
plt.figure(figsize=(6, 6))
plt.scatter(np.real(Y_hat), np.imag(Y_hat), alpha=0.6, label='Estimados')
plt.scatter(np.real(X_hat), np.imag(X_hat), marker='x', color='red', s=60, label='Decididos')
plt.scatter(np.real(S), np.imag(S), marker='D', color='black', s=80, label='Ideais')
plt.title('Constelação: estimados (azul), decididos (x vermelho), ideais (diamante)')
plt.xlabel('Re')
plt.ylabel('Im')
plt.legend()
plt.grid(True)
plt.show()


# Atualização de velocidades e integração
# ------------------------
vx = np.zeros(Ns + 1)
vy = np.zeros(Ns + 1)
vx[0] = vx0
vy[0] = vy0

for m in range(Ns):
    vx[m+1] = vx[m] + alpha * np.real(X_hat[m])
    vy[m+1] = vy[m] + alpha * np.imag(X_hat[m])



x_pos = np.zeros(Ns + 1)
y_pos = np.zeros(Ns + 1)
for m in range(Ns):
    x_pos[m+1] = x_pos[m] + tau * vx[m+1]
    y_pos[m+1] = y_pos[m] + tau * vy[m+1]


print("\nPosição final do drone (calculada):")
print("x_f =", x_pos[-1])
print("y_f =", y_pos[-1])

# Comparação com valor esperado do enunciado
x_expected = 87.57
y_expected = -273.7615
print("\nValor esperado (enunciado):")
print("x_exp =", x_expected)
print("y_exp =", y_expected)
print("\nErros (calculado - esperado):")
print("dx =", x_pos[-1] - x_expected)
print("dy =", y_pos[-1] - y_expected)

# Trajetória do drone
plt.figure(figsize=(6, 6))
plt.plot(x_pos, y_pos, '-o', markersize=3)
plt.scatter(x_pos[0], y_pos[0], color='green', label='Início')
plt.scatter(x_pos[-1], y_pos[-1], color='red', label='Fim')
plt.grid(True)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Trajetória do drone')
plt.legend()
plt.axis('equal')
plt.show()


# Observações finais
# ------------------------
print("\nObservações:")
print("- Método usado para extrair Y_hat =", METHOD)
print("- Se o dx/dy ainda estiverem fora do aceitável, altere METHOD para 'block_mean' (recomendado) e rerode.")
print("- Se quiser, cole aqui a saída dos diagnósticos e eu ajusto o último detalhe.")

