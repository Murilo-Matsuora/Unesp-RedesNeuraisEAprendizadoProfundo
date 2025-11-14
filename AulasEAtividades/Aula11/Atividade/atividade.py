# from lib2to3.pgen2 import grammar
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
from PIL import Image

transform = transforms.Compose([
    transforms.ToTensor(),
])

train_data = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=1, shuffle=True)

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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
autoencoder = ConvAutoencoderDenseLatent(latent_dim=32).to(device)

checkpoint_path = "models/conv_autoencoder_mnist.pth"
assert os.path.exists(checkpoint_path), "❌ Modelo pré-treinado não encontrado! Treine o autoencoder no MNIST antes."

checkpoint = torch.load(checkpoint_path, map_location=device)
autoencoder.load_state_dict(checkpoint['model_state_dict'])
print("📦 Autoencoder (treinado no MNIST) carregado com sucesso!")



# latents = []
# labels_list = []

i=0

with torch.no_grad():
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        _, z = autoencoder(imgs)
        # latents.append(z.cpu())
        # labels_list.append(labels)

        # print(labels.numpy()[0])
        # print(latents)
        # print(z)
        
        np.save(f"./saida/sample{i}_label{labels.numpy()[0]}.npy", z.cpu().detach().numpy())

        # print(z.cpu().detach().numpy())

        i += 1

my_image = Image.open("./oito_monocromatico.bmp")
grayscale_img = my_image.convert('L')
grayscale_img = transform(grayscale_img)
# grayscale_img = torch.Tensor(np.array(grayscale_img))
# grayscale_img = grayscale_img.view(1, 1, 28, 28)
grayscale_img = grayscale_img.unsqueeze(0)
grayscale_img = grayscale_img.to(device)

_, z_my_image = autoencoder(grayscale_img)
# print(z_my_image)

np.save("./my_image.npy", z_my_image.cpu().detach().numpy())

