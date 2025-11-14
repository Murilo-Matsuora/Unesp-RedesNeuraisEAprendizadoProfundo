import numpy as np
import pandas as pd

# ----------------------------
# Funções auxiliares
# ----------------------------

class FullyConnectedNetwork:
    def __init__(self, entradas, saidas):
        self.W = np.random.uniform(-1, 1, (entradas, saidas))
        self.b = np.random.uniform(-1, 1, (1, saidas))

    def forward(self, X):
        self.X = X  # guardar para usar no backward

        return np.dot(X, self.W) + self.b
        

    def backward(self, dZ, lr=0.01):
        # dZ = gradiente vindo da frente (∂L/∂Z)
        m = self.X.shape[0]
        # Implemente a lógica do gradiente descendente aqui para dW, db e dX
        # gradiente em relação aos pesos e bias
        # ...
        dW = np.dot(self.X.T, dZ)
        dX = np.dot(dZ, self.W.T)
        db = np.sum(dZ, axis=0, keepdims=True) / m

        # atualização dos parâmetros (gradiente descendente)
        self.W = self.W - lr * dW
        self.b = self.b - lr * db

        return dX

def relu(x):
    return np.maximum(0, x)

def relu_backward(dA, Z):
    dZ = dA.copy()
    dZ[Z <= 0] = 0
    return dZ

def cross_entropy_loss(logits, y_true):
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    n = y_true.shape[0]
    loss = -np.sum(np.log(probs[range(n), y_true])) / n

    # Calcula o gradiente em relação aos logits
    grad_logits = probs.copy()      # p
    grad_logits[range(n), y_true] -= 1  # p - y
    grad_logits /= n                    # Divide pelo tamanho do batch n

    return loss, probs, grad_logits
# ----------------------------
# Classe da Rede Neural
# ----------------------------

class RedeNeural:
    def __init__(self, n_entradas, n_ocultos=10, n_saidas=3):
        # Camadas totalmente conectadas
        self.fc1 = FullyConnectedNetwork(n_entradas, n_ocultos)
        self.fc2 = FullyConnectedNetwork(n_ocultos, n_ocultos)
        self.fc3 = FullyConnectedNetwork(n_ocultos, n_saidas)

    def forward(self, X):
        # Camada oculta 1
        self.z1 = self.fc1.forward(X)
        self.a1 = relu(self.z1)

        # Camada oculta 2
        self.z2 = self.fc2.forward(self.a1)
        self.a2 = relu(self.z2)

        # Camada de saída (logits)
        logits = self.fc3.forward(self.a2)
        return logits
    
    def backward(self, dZ3):
        # Camada oculta 2
        dA2 = self.fc3.backward(dZ3)
        dZ2 = relu_backward(dA2, self.z2)

        # Camada oculta 1
        dA1 = self.fc2.backward(dZ2)
        dZ1 = relu_backward(dA1, self.z1)
        
        # Camada de saída (logits)
        self.fc1.backward(dZ1)

# ----------------------------
# Carregar dataset
# ----------------------------

dados = pd.read_csv("./peixes.csv")

# Features numéricas
X = dados[["largura", "altura"]].values.astype(float)

# Classes em texto -> converter para números
classes_unicas = dados["classe"].unique()
mapa_classes = {c: i for i, c in enumerate(classes_unicas)}
y = dados["classe"].map(mapa_classes).values

n_amostras, n_features = X.shape
n_classes = len(classes_unicas)

print(f"Dataset: {n_amostras} amostras, {n_features} features, {n_classes} classes.")
print("Mapa de classes:", mapa_classes)

epochs = 100

# ----------------------------
# Executar Forward Pass
# ----------------------------

rede = RedeNeural(n_entradas=n_features, n_ocultos=10, n_saidas=n_classes)

for epoch in range(epochs):
    logits = rede.forward(X)

    loss, probs, grad_logits = cross_entropy_loss(logits, y)

    rede.backward(grad_logits)

    print(f"\nLoss (CrossEntropy): {loss:.4f}")

print("RESULTADOS:")
print("\nLogits (primeiras 5 amostras):")
print(logits[:5])
print("\nProbabilidades (primeiras 5 amostras):")
print(probs[:5])
print(f"\nLoss (CrossEntropy): {loss:.4f}")
