import numpy as np

# Dataset: largura, altura, classe (-1 = tilapia, +1 = pacu)
amostras = np.array([
    [11.2, 6.3, -1],
    [9.8, 7.4, -1],
    [14.1, 18.2, 1],
    [12.2, 15.1, 1]
])

X = amostras[:, :2]   # features (largura, altura)
y = amostras[:, 2]    # classes (-1 ou 1)

# Inicializar pesos e bias
w = np.zeros(X.shape[1])
b = 0
eta = 1   # taxa de aprendizado

def predict(x):
    return np.sign(np.dot(w, x) + b)

# Treinamento (perceptron rule)
epochs = 10
for epoch in range(epochs):
    erros = 0
    for i in range(len(X)):
        y_pred = predict(X[i])
        if y_pred == 0:  # caso extremo: sign(0) = 0 -> vamos assumir como 1
            y_pred = 1
        if y[i] != y_pred:  # erro de classificação
            # Regra do perceptron
            w += eta * y[i] * X[i]
            b += eta * y[i]
            erros += 1
    print(f"Época {epoch+1}: Pesos = {w}, Bias = {b}, Erros = {erros}")
    if erros == 0:  # se não errou nenhuma, parar mais cedo
        break

# Teste final
print("\nPredições finais:")
for i in range(len(X)):
    print(f"Amostra {X[i]} -> Previsto: {predict(X[i])}, Real: {y[i]}")

print(f"\nBias final: {b}")
