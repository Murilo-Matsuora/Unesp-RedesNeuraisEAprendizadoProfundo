import os
import shutil
import random

def balancear_dataset(source_dir, target_dir, target_counts):
    
    print(f"Iniciando balanceamento de '{source_dir}' para '{target_dir}'...")
    
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    classes = list(target_counts.keys())
    
    for cls in classes:
        source_class_path = os.path.join(source_dir, cls)
        target_class_path = os.path.join(target_dir, cls)

        if not os.path.exists(target_class_path):
            os.makedirs(target_class_path)

        if not os.path.exists(source_class_path):
            print(f"Erro: diretório da classe '{cls}' não encontrado em {source_class_path}. Pulando.")
            continue
            
        original_images = [f for f in os.listdir(source_class_path) 
                           if os.path.isfile(os.path.join(source_class_path, f))]
        
        original_count = len(original_images)
        target_count = target_counts[cls]

        if original_count == 0:
            print(f"Erro: nenhuma imagem encontrada para a classe '{cls}'.")
            continue

        print(f"Processando classe '{cls}':")
        print(f"  Original: {original_count} imagens.")
        print(f"  Meta:     {target_count} imagens.")

        if original_count >= target_count:
            print("  Ação: Undersampling (Selecionando aleatoriamente)...")
            selected_images = random.sample(original_images, target_count)
            
            for img_name in selected_images:
                shutil.copyfile(
                    os.path.join(source_class_path, img_name),
                    os.path.join(target_class_path, img_name)
                )
        
        else:
            print("  Ação: Oversampling (Copiando com reposição)...")
            
            selected_images = random.choices(original_images, k=target_count)
            
            for i, img_name in enumerate(selected_images):
                nome_base, extensao = os.path.splitext(img_name)
                novo_nome = f"{nome_base}_copy_{i:05d}{extensao}"
                
                shutil.copyfile(
                    os.path.join(source_class_path, img_name),
                    os.path.join(target_class_path, novo_nome)
                )
                
    print("\n Balanceamento feito com sucesso")


if __name__ == '__main__':
    
    SOURCE_TRAIN_DIR = "./Imagens/train"
    TARGET_TRAIN_DIR = "./Imagens_Balanceadas/train"

    METAS_TREINO = {
        'clear': 10000,
        'cloudy': 10000,
        'rainy': 5000,
        'snowy': 5000,
        'foggy': 5000,
        'indoors': 5000
    }

    balancear_dataset(SOURCE_TRAIN_DIR, TARGET_TRAIN_DIR, METAS_TREINO)