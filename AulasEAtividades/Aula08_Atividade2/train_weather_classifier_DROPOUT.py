import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
import os # Importar para descobrir o número de núcleos

DATASET_ROOT_PATH = './Imagens'
EPOCHS = 6
LEARNING_RATE = 0.0002
TENSORBOARD_PATH = f"{EPOCHS}_epochs_WITH_lr_{LEARNING_RATE}"
NUM_CLASSES = 6 # clear, cloudy, foggy, rainy, snowy, unknown
BATCH_SIZE = 64
INPUT_SIZE = (64, 64)
NUM_WORKERS = os.cpu_count() // 2 or 1 # Usa metade dos núcleos ou pelo menos 1

transform = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Carrega o conjunto de treino
train_path = f"{DATASET_ROOT_PATH}/train_resized2"
train_val_dataset = datasets.ImageFolder(root=train_path, transform=transform)

# Carrega o conjunto de teste
test_path = f"{DATASET_ROOT_PATH}/test"
test_dataset = datasets.ImageFolder(root=test_path, transform=transform)

# Dividir o conjunto de treino em treino e validação (80/20)
train_len = int(0.8 * len(train_val_dataset))
val_len = len(train_val_dataset) - train_len
train_dataset, val_dataset = random_split(train_val_dataset, [train_len, val_len])

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)


class WeatherClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(WeatherClassifier, self).__init__()
        input_size = INPUT_SIZE[0] * INPUT_SIZE[1] * 3 

        self.fc1 = nn.Linear(input_size, 512)
        self.dropout1 = nn.Dropout(p=0.3)  # Dropout 30%
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(p=0.3)
        self.fc3 = nn.Linear(256, NUM_CLASSES)

    def forward(self, x):
        x = x.view(x.size(0), -1)

        x = self.fc1(x)
        x = self.dropout1(x)
        x = torch.relu(x)

        x = self.fc2(x)
        x = self.dropout2(x)
        x = torch.relu(x)

        x = self.fc3(x)
        return x

def avaliar_modelo(model, dataloader, criterion):
    total_loss = 0
    correct = 0
    total = 0
    # i = 0
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            predicted = torch.argmax(outputs, dim=1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

            # if i % 10 == 0:
            #     print(f"avaliar_modelo {i}")
            # i+=1

    model.train()
    return total_loss / len(dataloader), correct / total

def train_looping(model, train_loader, val_loader, criterion, writer, epochs, lr):
    optimizer = optim.SGD(model.parameters(), lr=lr)
    for epoch in range(epochs):
        total_loss = 0
        # i = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            # if i % 10 == 0:
            #     print(f"train_looping {i}")
            # i+=1

        val_loss, val_acc = avaliar_modelo(model, val_loader, criterion)
        print(f"Época {epoch+1}, Loss treino: {total_loss/len(train_loader):.4f}, "
              f"Loss val: {val_loss:.4f}, Acurácia val: {val_acc*100:.2f}%")
        writer.add_scalars("Train/", {"Loss Treino": total_loss/len(train_loader), "Loss Validação": val_loss}, epoch)
        writer.add_scalar("Train/Acuracia Validação", val_acc, epoch)

    return val_loss, val_acc

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo de treinamento: {device}")
    
    # Imprime os tamanhos (Movemos as impressões para dentro do if)
    print(f"Imagens totais para treino/validação: {len(train_val_dataset)}")
    print(f"Imagens para treino: {len(train_dataset)}")
    print(f"Imagens para validação: {len(val_dataset)}")
    print(f"Imagens para teste: {len(test_dataset)}")
    print(f"Classes identificadas: {train_val_dataset.classes}")
    model = WeatherClassifier(num_classes=NUM_CLASSES)
    model = model.to(device)
    print(f"Novo modelo: {model}")

    # Treinamento
    writer = SummaryWriter(log_dir=f"./runs/{TENSORBOARD_PATH}/DROPOUT_weather_classifier_sep_folders")
    criterion = nn.CrossEntropyLoss()

    print("\n=== Iniciando o treinamento do classificador de clima ===")
    train_looping(model, train_loader, val_loader, criterion, writer, epochs=EPOCHS, lr=LEARNING_RATE)

    test_loss, test_acc = avaliar_modelo(model, test_loader, criterion)
    print(f"\n=== Avaliação final no conjunto de teste ===")
    print(f"Loss teste: {test_loss:.4f}")
    print(f"Acurácia teste: {test_acc*100:.2f}%")

    writer.add_scalar("Teste/Loss", test_loss, 0)
    writer.add_scalar("Teste/Acuracia", test_acc, 0)

    writer.close()