# =========================================================
# AUTOENCODER CONVOLUCIONAL com LATENTE DENSO — MNIST
# =========================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np
import os

# ---------------------------------------------------------
# 1. Preparação do dataset MNIST
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),  # converte [0,255] → [0,1]
])

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

# ---------------------------------------------------------
# 2. Modelo — Autoencoder convolucional com espaço latente denso
# ---------------------------------------------------------
class ConvAutoencoderDenseLatent(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        # === ENCODER ===
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # 1x28x28 → 16x14x14
            nn.ReLU(),
            nn.Conv2d(16, 8, 3, stride=2, padding=1),  # 16x14x14 → 8x7x7
            nn.ReLU()
        )

        # === LATENTE (DENSO) ===
        self.flatten = nn.Flatten()                     # 8x7x7 → 392
        self.fc1 = nn.Linear(8 * 7 * 7, latent_dim)     # codificação (reduz p/ vetor)
        self.fc2 = nn.Linear(latent_dim, 8 * 7 * 7)     # decodificação (volta ao formato)
        self.unflatten = nn.Unflatten(1, (8, 7, 7))     # 392 → 8x7x7

        # === DECODER ===
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(8, 16, 3, stride=2, padding=1, output_padding=1),  # 8x7x7 → 16x14x14
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),  # 16x14x14 → 1x28x28
            nn.Sigmoid()  # valores entre 0 e 1
        )

    def forward(self, x):
        # Encoder
        x = self.encoder(x)
        x = self.flatten(x)
        z = self.fc1(x)          # vetor latente denso

        # Decoder
        x = self.fc2(z)
        x = self.unflatten(x)
        x = self.decoder(x)
        return x, z


# ---------------------------------------------------------
# 3. Treinamento
# ---------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ConvAutoencoderDenseLatent(latent_dim=32).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

print(f"Treinando em: {device}")

for epoch in range(5):  # 5 épocas para exemplo rápido
    running_loss = 0.0
    for imgs, _ in train_loader:
        imgs = imgs.to(device)

        optimizer.zero_grad()
        outputs, _ = model(imgs)
        loss = criterion(outputs, imgs)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    print(f"Epoch [{epoch+1}/5] - Loss: {running_loss/len(train_loader):.6f}")

print("Treinamento concluído ✅")

# ---------------------------------------------------------
# 4. Salvamento do modelo
# ---------------------------------------------------------
os.makedirs("models", exist_ok=True)
model_path = "models/conv_autoencoder_mnist.pth"

torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': epoch,
}, model_path)

print(f"💾 Modelo salvo em: {model_path}")

# ---------------------------------------------------------
# 4. Visualização das reconstruções
# ---------------------------------------------------------
model.eval()
imgs, labels = next(iter(train_loader))
imgs = imgs.to(device)
reconstructed, _ = model(imgs)

imgs = imgs.cpu().detach().numpy()
reconstructed = reconstructed.cpu().detach().numpy()

fig, axes = plt.subplots(2, 8, figsize=(12, 4))
for i in range(8):
    axes[0, i].imshow(imgs[i][0], cmap='gray')
    axes[0, i].set_title("Original")
    axes[0, i].axis('off')
    axes[1, i].imshow(reconstructed[i][0], cmap='gray')
    axes[1, i].set_title("Reconstruída")
    axes[1, i].axis('off')
plt.tight_layout()
# plt.show()
plt.savefig("representacao.png")


# ---------------------------------------------------------
# 5. Visualização do espaço latente (PCA 2D)
# ---------------------------------------------------------
latents = []
labels_list = []

with torch.no_grad():
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        _, z = model(imgs)
        latents.append(z.cpu())
        labels_list.append(labels)

latents = torch.cat(latents).numpy()
labels = torch.cat(labels_list).numpy()

# Reduz o espaço latente para 2D com PCA
pca = PCA(n_components=2)
latents_2d = pca.fit_transform(latents)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(latents_2d[:, 0], latents_2d[:, 1], c=labels, cmap='tab10', s=8)
plt.colorbar(scatter, label="Dígito (0–9)")
plt.title("Espaço latente (PCA 2D)")
plt.xlabel("Componente 1")
plt.ylabel("Componente 2")
# plt.show()
plt.savefig("pca.png")

