# =========================================================
# FINE-TUNING DO AUTOENCODER (pré-treinado no MNIST)
# PARA CLASSIFICAÇÃO NO FASHION-MNIST
# =========================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# ---------------------------------------------------------
# 1. Dataset Fashion-MNIST
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
])

train_data = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
test_data = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=128, shuffle=False)

# ---------------------------------------------------------
# 2. Modelo base — mesmo do treino no MNIST
# ---------------------------------------------------------
class ConvAutoencoderDenseLatent(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # 1x28x28 → 16x14x14
            nn.ReLU(),
            nn.Conv2d(16, 8, 3, stride=2, padding=1),  # 16x14x14 → 8x7x7
            nn.ReLU()
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(8 * 7 * 7, latent_dim)
        self.fc2 = nn.Linear(latent_dim, 8 * 7 * 7)
        self.unflatten = nn.Unflatten(1, (8, 7, 7))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(8, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.flatten(x)
        z = self.fc1(x)
        
        x = self.fc2(z)
        x = self.unflatten(x)
        x = self.decoder(x)
        return x, z


# ---------------------------------------------------------
# 3. Modelo de Classificação usando o encoder
# ---------------------------------------------------------
class EncoderClassifier(nn.Module):
    def __init__(self, encoder, fc1, num_classes=10):
        super().__init__()
        self.encoder = encoder
        self.flatten = nn.Flatten()
        self.fc1 = fc1  # Camada densa latente
        self.classifier = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.flatten(x)
        z = self.fc1(x)
        out = self.classifier(z)
        return out


# ---------------------------------------------------------
# 4. Carrega o autoencoder treinado no MNIST
# ---------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
autoencoder = ConvAutoencoderDenseLatent(latent_dim=32).to(device)

checkpoint_path = "models/conv_autoencoder_mnist.pth"
assert os.path.exists(checkpoint_path), "❌ Modelo pré-treinado não encontrado! Treine o autoencoder no MNIST antes."

checkpoint = torch.load(checkpoint_path, map_location=device)
autoencoder.load_state_dict(checkpoint['model_state_dict'])
print("📦 Autoencoder (treinado no MNIST) carregado com sucesso!")


# ---------------------------------------------------------
# 5. Monta o classificador
# ---------------------------------------------------------
model = EncoderClassifier(
    encoder=autoencoder.encoder,
    fc1=autoencoder.fc1,
    num_classes=10  # Fashion-MNIST também tem 10 classes
).to(device)

# Congela o encoder no início
for param in model.encoder.parameters():
    param.requires_grad = False

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)


# ---------------------------------------------------------
# 6. Treinamento supervisionado (fine-tuning)
# ---------------------------------------------------------
for epoch in range(10):
    model.train()
    running_loss = 0.0
    correct, total = 0, 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/10] - Loss: {running_loss/len(train_loader):.4f} - Acurácia: {acc:.2f}%")

print("✅ Fine-tuning concluído!")


# ---------------------------------------------------------
# 7. Avaliação no conjunto de teste
# ---------------------------------------------------------
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"🎯 Acurácia no teste (Fashion-MNIST): {100 * correct / total:.2f}%")
