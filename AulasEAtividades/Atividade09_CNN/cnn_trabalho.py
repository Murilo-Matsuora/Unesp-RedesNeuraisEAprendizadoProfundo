import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm
import os


# Get the number of CPU cores
safe_limit = os.cpu_count()
print(f"Your machine has {safe_limit} CPU cores.")

# ============================
# 1. HIPERPARÂMETROS
# ============================
DATA_ROOT = "./Imagens/"
DATA_ROOT_TRAIN = f"{DATA_ROOT}train_resized2"
DATA_ROOT_TEST = f"{DATA_ROOT}test"
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001
VAL_SPLIT = 0.1
LOG_DIR = "runs/weather_cnn"

# ============================
# 2. Transform
# ============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ============================
# 3. Carrega dataset
# ============================
print("📂 Carregando datasets...")

train_full_dataset = datasets.ImageFolder(root=DATA_ROOT_TRAIN, transform=transform)
test_dataset = datasets.ImageFolder(root=DATA_ROOT_TEST, transform=transform)

# Split train into train + validation
val_len = int(len(train_full_dataset) * VAL_SPLIT)
train_len = len(train_full_dataset) - val_len
train_dataset, val_dataset = random_split(train_full_dataset, [train_len, val_len])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=safe_limit - 1)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=safe_limit - 1)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=safe_limit - 1)

print(f"✅ Train: {train_len}, Val: {val_len}, Test: {len(test_dataset)}")
print(f"📸 Classes: {train_full_dataset.classes}")

# ============================
# 4. Modelo do CNN
# ============================
class WeatherCNN(nn.Module):
    def __init__(self, num_classes):
        super(WeatherCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 224 -> 112

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 112 -> 56

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 56 -> 28

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)   # 28 -> 14
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(256 * 14 * 14, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# ============================
# 5. Função eval
# ============================
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)
    model.train()
    return total_loss / len(dataloader), correct / total

# ============================
# 6. Training Loop
# ============================
def train_model(model, train_loader, val_loader, criterion, optimizer, writer, device):
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        avg_train_loss = running_loss / len(train_loader)
        print(f"📈 Epoch {epoch+1}: Train Loss={avg_train_loss:.4f} | Val Loss={val_loss:.4f} | Val Acc={val_acc*100:.2f}%")

        writer.add_scalars("Loss", {"Train": avg_train_loss, "Validation": val_loss}, epoch)
        writer.add_scalar("Accuracy/Validation", val_acc, epoch)

# ============================
# 7. Main
# ============================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Using device: {device}")

    num_classes = len(train_full_dataset.classes)
    model = WeatherCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    writer = SummaryWriter(log_dir=LOG_DIR)

    train_model(model, train_loader, val_loader, criterion, optimizer, writer, device)

    # Final evaluation on test set
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\n=== Final Evaluation ===")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc*100:.2f}%")

    writer.close()

if __name__ == "__main__":
    main()
