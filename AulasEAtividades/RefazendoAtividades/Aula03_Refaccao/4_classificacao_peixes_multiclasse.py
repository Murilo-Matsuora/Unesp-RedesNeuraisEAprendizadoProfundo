"""
Exemplo 1
Classificação multiclasse (3 classes, apenas 1 classe correta por amostra)

A saída da RNA é logits (valores reais de -inf até +inf).
A função de custo utilizada é a CrossEntropyLoss, que combina softmax e log dentro dela de forma estável.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd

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
    def __init__(self):
        super(RedePeixes, self).__init__()
        self.fc = nn.Linear(2, 3)  # 2 entradas → 3 saídas
        self.fc2 = nn.Linear(3, 3)  # Camada adicional para complexidade

    def forward(self, x):
        x = torch.relu(self.fc(x))  # ReLU na camada oculta
        x = self.fc2(x)  # Camada de saída linear
        #return torch.sigmoid(x)  # Sigmoid na saída
        return x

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

# ============================
# 4. Função principal
# ============================
def main():
    dataset = PeixesDataset("../../peixes.csv")

    # Divisão 90% treino / 10% teste (NÃO ESTAMOS USANDO VALIDAÇÃO AQUI)
    tamanho_treino = int(0.9 * len(dataset))
    tamanho_teste = len(dataset) - tamanho_treino
    treino_dataset, teste_dataset = random_split(dataset, [tamanho_treino, tamanho_teste])

    train_loader = DataLoader(treino_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(teste_dataset, batch_size=8, shuffle=False)

    model = RedePeixes()
    criterion = nn.CrossEntropyLoss()      # que faz softmax + log dentro dela, de forma estável          
    optimizer = optim.SGD(model.parameters(), lr=0.01) # ABSTRAIR. VAMOS VER NA PRÓXIMA AULA

    # Loop de treino
    for epoch in range(500): # Quantidade épocas
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch+1) % 20 == 0:
            print(f"Época {epoch+1}, Loss treino: {total_loss/len(train_loader):.4f}")

    # Avaliação no conjunto de teste
    test_loss, test_acc = avaliar_modelo(model, test_loader, criterion)
    print(f"\nLoss no conjunto de teste: {test_loss:.4f}")
    print(f"Acurácia no conjunto de teste: {test_acc*100:.2f}%")

    # Teste simples com um peixe
    # X: [2.631902   0.89974236] -> Classe (one-hot): [1. 0. 0.]
    exemplo = torch.tensor([[5.354690112557986, 7.595280078942871]])   
    pred = model(exemplo)
    print("\nProbabilidades previstas para exemplo:", pred.detach().numpy())
    # Converte para a classe prevista
    classes = ['lambari', 'pacu', 'tilapia']
    classe_predita = classes[torch.argmax(pred).item()]
    print("A sua amostra é:", classe_predita)

if __name__ == "__main__":
    main()
