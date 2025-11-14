import numpy as np

def ReLU(x):
    """
    Função de ativação ReLU
    """
    return np.maximum(0, x)

def Softmax(scores):
    """
    Função softmax
    """
    exp_scores = np.exp(scores - np.max(scores, axis=0, keepdims=True))
    return exp_scores / np.sum(exp_scores, axis=0, keepdims=True)

def CrossEntropyLoss(scores, labels):
    """
    Função de perda cross-entropy
    """
    probs = Softmax(scores)
    n_samples = labels.shape[0] # Número de amostras
    correct_logprobs = -np.log(probs[labels, np.arange(n_samples)]) # Perda logarítmica para as classes corretas
    return np.mean(correct_logprobs), probs     # Retorna a média das perdas como a perda total

def ForwardPass(x, W1, b1, W2, b2, W_out, b_out):

    # Camada oculta 1
    h1 = ReLU(np.dot(W1, x.T) + b1[:, np.newaxis])

    # Camada oculta 2
    h2 = ReLU(np.dot(W2, h1) + b2[:, np.newaxis])

    # Saída
    scores = np.dot(W_out, h2) + b_out[:, np.newaxis]
    
    return h2, scores

def ReadData(filename):
    """
    Lê os dados do arquivo .csv e retorna uma lista de tuplas (largura, altura, classe)
    """
    data = []

    with open(filename, 'r') as file:
        next(file)  # Pula cabeçalho

        for line in file:
            columns = line.strip().split(',')

            largura = float(columns[0])
            altura = float(columns[1])
            if columns[2] == 'lambari':
                classe = 0
            elif columns[2] == 'tilapia':
                classe = 1
            elif columns[2] == 'pacu':
                classe = 2
            else:
                print("Classe desconhecida:", columns[2])
                classe = -1
            
            data.append([largura, altura, classe])
    return data

def FullyConnectedNetwork(neuronios_entrada, neuronios_saida):
    """
    Inicializa os pesos de uma camada aleatoriamente. Parâmetros:\n
        neuronios_entrada: número de neurônios na camada de entrada
        neuronios_saida: número de neurônios na camada de saída
    """
    return np.random.randn(neuronios_saida, neuronios_entrada) * 0.01

def RedeNeuralArtificial(neuronios_entrada, neuronios_saida):
    """
    Função que roda a Rede Neural. Parâmetros:\n
        neuronios_entrada: número de neurônios na camada de entrada
        neuronios_saida: número de neurônios na camada de saída
    """
    # =========================
    # Dados: [largura, altura, classe]
    # lambari = 0, tilapia = 1, pacu = 2
    data = ReadData("peixes.csv")

    # =========================
    # Inicialização de pesos, bias e número de neurônios na camada oculta
    neuronios_oculta = 10

    W1 = FullyConnectedNetwork(neuronios_entrada, neuronios_oculta)
    b1 = np.zeros(neuronios_oculta)

    W2 = FullyConnectedNetwork(neuronios_oculta, neuronios_oculta)
    b2 = np.zeros(neuronios_oculta)

    W_out = FullyConnectedNetwork(neuronios_oculta, neuronios_saida)
    b_out = np.zeros(neuronios_saida)

    # =========================
    # Loop de treino: 1 época
    print("Antes do treino:")
    print(f"Pesos: {W1}, Bias: {b1}\n")

    data = ReadData("peixes.csv")
    x = np.array([d[:2] for d in data])
    labels = np.array([d[2] for d in data])

    # =========================
    # Forward pass
    h, scores = ForwardPass(x, W1, b1, W2, b2, W_out, b_out)
    loss, probs = CrossEntropyLoss(scores, labels)

    print("Probabilidades:")
    print(probs)
    print("\nCross-entropy loss:")
    print(loss)

    return
    

RedeNeuralArtificial(2, 3)
