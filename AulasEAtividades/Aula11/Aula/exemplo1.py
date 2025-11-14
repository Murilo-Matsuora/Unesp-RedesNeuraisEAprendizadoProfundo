import torch
import torch.nn as nn
import torch.optim as optim

# Dados simples: 10 amostras de 5 features cada
data = torch.randn(10, 5)

# Definindo o autoencoder
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(5, 2),  # reduz de 5 -> 2
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 5),  # reconstrói de 2 -> 5
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# Instancia o modelo, o otimizador e a função de perda
model = Autoencoder()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Treinamento simples
for epoch in range(100):
    optimizer.zero_grad()
    outputs = model(data)
    loss = criterion(outputs, data)
    loss.backward()
    optimizer.step()

print("Reconstrução final:")
print(outputs.round(decimals=2))
