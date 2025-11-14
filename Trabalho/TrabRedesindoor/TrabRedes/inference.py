from ultralytics import YOLO

if __name__ == '__main__':
    # 1. Carregar o modelo ajustado
    model = YOLO("runs/classify/treino_balanceado_final/weights/best.pt")

    # 2. Executar a validação no seu conjunto de teste
    metrics = model.val(data="./Imagens_Balanceadas/", split="test", name="test_run", workers=0)

    # 3. Imprimir resultados (opcional)
    print("\nValidação concluída!")
    print(f"Resultados salvos em: {metrics.save_dir}")

    # 4. (Opcional) Acessar os dados brutos da matriz no seu código:
    print("\nMatriz de Confusão (dados brutos):")
    print(metrics.confusion_matrix.matrix)