"""
Exemplo 1
Classificação multiclasse (3 classes, apenas 1 classe correta por amostra)

A saída da RNA é logits (valores reais de -inf até +inf).
A função de custo utilizada é a CrossEntropyLoss, que combina softmax e log dentro dela de forma estável.

Este código divide o conjunto de dados em treinamento, teste e valdação. 
"""

import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, Subset
import pandas as pd
from sklearn.model_selection import KFold
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# ============================
# 1. Dataset personalizado
# ============================
class PeixesDataset(Dataset):
    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)
        self.X = df[['largura', 'altura']].values.astype('float32')
        classes = {'lambari': 0, 'pacu': 1, 'tilapia': 2}
        self.y = df['classe'].map(classes).values
        self.y_onehot = torch.zeros((len(self.y), 3), dtype=torch.float32)
        for i, label in enumerate(self.y):
            self.y_onehot[i, label] = 1.0
        print("Amostra de exemplo: ")
        print("X:", self.X[0], "-> Classe (one-hot):", self.y_onehot[0].numpy())
    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), self.y_onehot[idx]

# ============================
# 2. Modelo
# ============================
class RedePeixes(nn.Module):
    def __init__(self, num_camadas):
        super(RedePeixes, self).__init__()
        num_neuronios = 16

        self.num_camadas = num_camadas

        self.fcs = nn.ModuleList()
        self.fc = nn.Linear(2, num_neuronios)
        # self.fc2 = nn.Linear(3, 3)  # Camada adicional para complexidade

        for i in range(self.num_camadas - 1):
            self.fcs.append(nn.Linear(num_neuronios, num_neuronios))  # camadas ocultas
        self.out = nn.Linear(num_neuronios, 3)

    def forward(self, x):
        x = torch.relu(self.fc(x))  # primeira camada de entrada
        for camada in self.fcs:
            x = torch.relu(camada(x))
        return self.out(x)

# ============================
# 3. Função para calcular acurácia e loss
# ============================
def avaliar_modelo(model, dataloader, criterion):
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            predicted = torch.argmax(outputs, dim=1)
            real = torch.argmax(y_batch, dim=1)
            correct += (predicted == real).sum().item()
            total += y_batch.size(0)
    avg_loss = total_loss / len(dataloader)
    acc = correct / total
    return avg_loss, acc

def train_looping(model, train_loader, val_loader, criterion, writer, learning_rate=0.01):
    
    optimizer = optim.SGD(model.parameters(), lr=learning_rate) # ABSTRAIR. VAMOS VER NA PRÓXIMA AULA

    # Loop de treino
    epochs = 500
    for epoch in range(epochs): # Quantidade épocas
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch+1) % 20 == 0 or epoch == epochs :

            print(f"Época {epoch+1}, Loss treino: {total_loss/len(train_loader):.4f}")

            # Avaliação no conjunto de teste
            val_loss, val_acc = avaliar_modelo(model, val_loader, criterion)
            print(f"\nLoss no conjunto de teste: {val_loss:.4f}")
            print(f"Acurácia no conjunto de teste: {val_acc*100:.2f}%")    

            
            writer.add_scalars(
                "Train/",  # nome do grupo (vai virar um chart só)
                {
                    "Loss Treino": total_loss / len(train_loader),
                    "Loss Validação": val_loss
                },
                epoch
            )
            writer.add_scalar("Train/Acuracia Validação", val_acc, epoch)

    return val_loss, val_acc

def random_layout_experiment(dataset, num_layouts=20, n_splits=5):

    criterion = nn.CrossEntropyLoss()  

    # Writer para TensorBoard
    writer = SummaryWriter(log_dir="runs/peixes_val")

    # ----------------------------
    # 1) Divisão 80% treino/validação e 20% teste final
    # ----------------------------
    tamanho_treino = int(0.8 * len(dataset))
    tamanho_teste = len(dataset) - tamanho_treino
    treino_dataset, teste_dataset = random_split(dataset, [tamanho_treino, tamanho_teste])

    

    # ----------------------------
    # 2) KFold no conjunto de treino
    # ----------------------------
    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    results = []
    for i in range(num_layouts):
        print(f"\n---------------------------------\nENTRANDO NO LAYOUT {i}")

        lr = 10**random.uniform(-6, -3)
        print(f"taxa de aprendizado = {lr}")

        num_camadas = random.randint(1, 5)
        print(f"Número de camadas ocultas escolhido = {num_camadas}")

        cross_metrics = [0, 0]    
        for fold, (train_idx, val_idx) in enumerate(kf.split(treino_dataset), 1):

            # Novo modelo a cada fold
            model = RedePeixes(num_camadas)

            # Criar Subsets
            train_subset = Subset(treino_dataset, train_idx)
            val_subset = Subset(treino_dataset, val_idx)

            # DataLoaders
            train_loader = DataLoader(train_subset, batch_size=8, shuffle=True)
            validacao_loader = DataLoader(val_subset, batch_size=8, shuffle=False)

            print(f"\nFold {fold}")
            print(f"Tamanho treino: {len(train_subset)} | Tamanho validação: {len(val_subset)}")

            val_loss, val_acc = train_looping(model, train_loader, validacao_loader, criterion, writer, lr)

            # Acumular métricas
            cross_metrics[0] += val_loss
            cross_metrics[1] += val_acc

        # ----------------------------
        # 3) Média das métricas
        # ----------------------------
        cross_metrics[0] /= n_splits
        cross_metrics[1] /= n_splits
        print("Média loss:", cross_metrics[0])
        print("Média acc:", cross_metrics[1] * 100)

        # Logar métricas por layout
        writer.add_scalar(f"val/Loss", cross_metrics[0], i)
        writer.add_scalar(f"val/Accuracy", cross_metrics[1], i)

        results.append({'num_camadas': num_camadas, 'lr': lr, 'loss': cross_metrics[0], 'acc': cross_metrics[1]})

        print(f"\nFIM LAYOUT {i}\n---------------------------------")

    writer.close()

    print("Resumo final:")
    for i in range(len(results)):
        print(f"Para Layout {i}:")
        print(results[i])

    return results, treino_dataset, teste_dataset


def retrain_and_test_network(train_dataset, test_dataset, lr, num_camadas):

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    criterion = nn.CrossEntropyLoss()   
    writer = SummaryWriter(log_dir="runs/peixes_test")

    model = RedePeixes(num_camadas)
    optimizer = optim.SGD(model.parameters(), lr=lr)

    epochs = 500
    for epoch in range(epochs):
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 50 == 0:
            print(f"Época {epoch+1}, Loss treino: {total_loss/len(train_loader)}")

    val_loss, val_acc = avaliar_modelo(model, test_loader, criterion)

    writer.add_scalar("test/Loss", val_loss, 0)
    writer.add_scalar("test/Accuracy", val_acc, 0)

    print("Média loss teste:", val_loss)
    print("Média acc teste:", val_acc * 100)

    writer.close()

def find_best_parameters(results):
    '''
        Devolve o learning rate e o número de camadas utilizados pelo ponto com maior acurácia e menor loss
    '''

    if not results:
        raise ValueError("Lista de resultados está vazia!")

    # Ordena por acc descrescente e depois por loss crescente
    sorted_results = sorted(results, key=lambda x: (-x['acc'], x['loss']))

    # Melhor é o primeiro
    melhor = sorted_results[0]

    print("\n=== Melhores hiperparâmetros encontrados ===")
    print(f"Learning Rate: {melhor['lr']}")
    print(f"Número de Camadas: {melhor['num_camadas']}")
    print(f"Acurácia média validação: {melhor['acc']*100:.2f}%")
    print(f"Loss médio validação: {melhor['loss']:.4f}")
    
    return melhor['lr'], melhor['num_camadas']

def main():
    dataset = PeixesDataset("../../peixes.csv")
    validation_results, train_dataset, test_dataset = random_layout_experiment(dataset, num_layouts=40)

    val_df = pd.DataFrame(validation_results)
    print("Resultados da validação:")
    print(val_df)

    # Gráfico 3D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(val_df['num_camadas'], val_df['lr'], val_df['acc'], c='r', marker='o')
    ax.set_xlabel('Num Camadas')
    ax.set_ylabel('Learning Rate')
    ax.set_zlabel('Acurácia')
    plt.savefig("grafico_resultados.png", dpi=300)  # salva em alta resolução
    plt.show()
    plt.close()  # fecha o gráfico para não acumular memória

    melhor_lr, melhor_num_camadas = find_best_parameters(validation_results)

    retrain_and_test_network(train_dataset, test_dataset, lr=melhor_lr, num_camadas=melhor_num_camadas)
    
    


if __name__ == "__main__":
    main()