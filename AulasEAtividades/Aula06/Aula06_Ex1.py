import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, Subset
import pandas as pd
from sklearn.model_selection import KFold
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D



# ============================
# Dataset
# ============================
class PeixesDataset(Dataset):
    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)
        self.X = df[['largura', 'altura']].values.astype('float32')
        classes = {'lambari': 0, 'pacu': 1, 'tilapia': 2}
        self.y = df['classe'].map(classes).values

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])


# ============================
# Modelo flexível
# ============================
class RedePeixes(nn.Module):
    def __init__(self, n_camadas=1, n_ocultos=8, n_saidas=3):
        super(RedePeixes, self).__init__()

        camadas = []
        in_features = 2

        for _ in range(n_camadas):
            camadas.append(nn.Linear(in_features, n_ocultos))
            camadas.append(nn.ReLU())
            in_features = n_ocultos

        camadas.append(nn.Linear(in_features, n_saidas))  # camada de saída
        self.rede = nn.Sequential(*camadas)

    def forward(self, x):
        return self.rede(x)


# ============================
# Avaliação
# ============================
def avaliar_modelo(model, dataloader, criterion):
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            predicted = torch.argmax(outputs, dim=1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)
    return total_loss / len(dataloader), correct / total


# ============================
# Loop de treino
# ============================
def train_looping(model, train_loader, val_loader, criterion, lr, epochs=200):
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

    return avaliar_modelo(model, val_loader, criterion)


# ============================
# Random Search
# ============================
def random_search(dataset, n_iter=10, n_splits=5):
    criterion = nn.CrossEntropyLoss()
    writer = SummaryWriter(log_dir="runs/peixes_randomsearch")

    # 1) Separar 80% treino+validação e 20% teste
    tamanho_treino = int(0.8 * len(dataset))
    tamanho_teste = len(dataset) - tamanho_treino
    treino_dataset, teste_dataset = random_split(dataset, [tamanho_treino, tamanho_teste])
    test_loader = DataLoader(teste_dataset, batch_size=8, shuffle=False)

    resultados = []
    melhor_config = None
    melhor_acc = -1

    for i in range(n_iter):
        # Sorteio de hiperparâmetros
        n_camadas = random.randint(1, 5)
        lr = random.random() * (0.001 - 0.000001) + 0.000001


        print(f"\nTentativa {i+1}/{n_iter} -> camadas={n_camadas}, lr={lr}")

        # Cross-validation
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        accs, losses = [], []

        for fold, (train_idx, val_idx) in enumerate(kf.split(treino_dataset), 1):
            model = RedePeixes(n_camadas=n_camadas)
            train_subset = Subset(treino_dataset, train_idx)
            val_subset = Subset(treino_dataset, val_idx)

            train_loader = DataLoader(train_subset, batch_size=8, shuffle=True)
            val_loader = DataLoader(val_subset, batch_size=8, shuffle=False)

            val_loss, val_acc = train_looping(model, train_loader, val_loader, criterion, lr)
            accs.append(val_acc)
            losses.append(val_loss)

            print(f"  Fold {fold}: Loss={val_loss:.4f}, Acc={val_acc*100:.2f}%")

        avg_acc, avg_loss = sum(accs)/n_splits, sum(losses)/n_splits
        resultados.append((n_camadas, lr, avg_loss, avg_acc))

        writer.add_scalar("RandomSearch/Accuracy", avg_acc, i)
        writer.add_scalar("RandomSearch/Loss", avg_loss, i)

        if avg_acc > melhor_acc:
            melhor_acc = avg_acc
            melhor_config = (n_camadas, lr)

    # Avaliação final no test_set
    print("\n=== MELHOR CONFIGURAÇÃO ===")
    print(f"Camadas: {melhor_config[0]}, LR: {melhor_config[1]:.6f}")

    modelo_final = RedePeixes(n_camadas=melhor_config[0])
    train_loader_final = DataLoader(treino_dataset, batch_size=8, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    train_looping(modelo_final, train_loader_final, test_loader, criterion, melhor_config[1])

    test_loss, test_acc = avaliar_modelo(modelo_final, test_loader, criterion)
    print(f"\nDesempenho no TEST SET: Loss={test_loss:.4f}, Acc={test_acc*100:.2f}%")

    return resultados, melhor_config, (test_loss, test_acc)

# ============================
# Plotar no gráfico
# ============================
def plot_resultados(resultados):
    # Converter lista em DataFrame
    df = pd.DataFrame(resultados, columns=["Camadas", "LR", "Loss", "Acc"])
    print("\n=== GRID DE RESULTADOS (validação) ===")
    print(df)

    # ---------- Gráfico 1: Acurácia por tentativa ----------
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(df)+1), df["Acc"], marker="o")
    plt.xlabel("Tentativa")
    plt.ylabel("Acurácia de Validação")
    plt.title("Random Search - Acurácia por tentativa")
    plt.grid()
    plt.show()

    # ---------- Gráfico 2: Loss por tentativa ----------
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(df)+1), df["Loss"], marker="o", color="red")
    plt.xlabel("Tentativa")
    plt.ylabel("Loss de Validação")
    plt.title("Random Search - Loss por tentativa")
    plt.grid()
    plt.show()

    # ---------- Gráfico 3D: camadas × LR × Acurácia ----------
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(df["Camadas"], df["LR"], df["Acc"], c=df["Acc"], cmap="viridis", s=50)
    ax.set_xlabel("Número de Camadas")
    ax.set_ylabel("Learning Rate")
    ax.set_zlabel("Acurácia Validação")
    ax.set_title("Random Search 3D - Hiperparâmetros x Acurácia")
    plt.show()

    return df

# ============================
# Main
# ============================
def main():
    dataset = PeixesDataset("../peixes.csv")
    resultados, melhor_config, test_metrics = random_search(dataset, n_iter=10, n_splits=5)
    print("\nTodos resultados:", resultados)

    print("\n=== MELHOR CONFIGURAÇÃO FINAL ===")
    print("Camadas:", melhor_config[0], "| LR:", melhor_config[1])
    print("Desempenho no TEST SET -> Loss:", test_metrics[0], "| Acc:", test_metrics[1])


if __name__ == "__main__":
    main()
