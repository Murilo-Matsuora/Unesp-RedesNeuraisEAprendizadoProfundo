import torch
from ultralytics import YOLO
import os 

if __name__ == '__main__':
    
    # 1. Configurações
    
    RUN_NAME = "treino_balanceado_final" 
    
    # Verifica se a GPU está disponível
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Usando {'GPU' if device == 'cuda' else 'CPU'}")

    # 2. Carregar o Modelo Inicial
    print("Iniciando novo treinamento do zero com yolo11x-cls.pt.")
    model = YOLO("yolo11x-cls.pt") 
    
    # Mover o modelo para a GPU (se disponível)
    model.to(device)

    # Caminho para o dataset balanceado
    data_path = "./Imagens_Balanceadas"
    
    data_path = os.path.abspath(data_path) 
    print(f"Caminho absoluto do dataset: {data_path}")

    # 3. Treinamento do modelo com fine-tuning
    results = model.train(data=data_path, epochs=10, imgsz=224, val=True, batch=8, name=RUN_NAME, workers=0)