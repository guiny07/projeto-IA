import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, random_split # <- Adicionado random_split
from torchvision import datasets, transforms
from torchvision.models import resnet50, ResNet50_Weights
import os

# Configuração do Dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando o dispositivo: {device}")

# Hiperparâmetros
batch_size = 32  
num_epochs = 5  
initial_lr = 0.001
data_path = 'dataset/reconhecimentoPlacas/archive'
out_path = "best_model.pt"

# Pipeline de Transformações
data_transforms = transforms.Compose([
    transforms.Resize((224, 224), antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Download e Carregamento dos Datasets
print("Carregando o dataset de treino...")
train_dataset = datasets.GTSRB(
    root=data_path, 
    split='train', 
    download=True, 
    transform=data_transforms
)

full_test_dataset = datasets.GTSRB(
    root=data_path, 
    split='test', 
    download=True, 
    transform=data_transforms
)

total_test_size = len(full_test_dataset)
val_size = total_test_size // 2
test_size = total_test_size - val_size

# Usando um gerador de semente (seed=42) para garantir que a divisão seja sempre a mesma
val_dataset, test_dataset = random_split(
    full_test_dataset, 
    [val_size, test_size], 
    generator=torch.Generator().manual_seed(42)
)

# 5. Configuração dos DataLoaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

print(f"Amostras de Treino: {len(train_dataset)} | Validação: {len(val_dataset)} | Teste: {len(test_dataset)}")

# carregando a arquitetura ResNet-50
model = resnet50(weights=ResNet50_Weights.DEFAULT)
num_ftrs = model.fc.in_features

# Substituindo a última camada por um bloco sequencial contendo Dropout (30%)
model.fc = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(num_ftrs, 43)
)

model = model.to(device)

# Função de Custo, Otimizador e Scheduler
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=initial_lr)

# Parametro que permite a taxa de aprendixado variado a partir de épocas pré-definidas, sendo que cada marco reduz a taxa de aprendizado em um fator de 0.1 (10% do valor anterior)
scheduler = MultiStepLR(optimizer, milestones=[1, 3], gamma=0.1)

def Train(model, criterion, optimizer, scheduler, num_epochs, train_loader, val_loader, out_path):
    best_loss = float('inf')

    for epoch in range(num_epochs):
        model.train() 
        train_running_loss = 0.0
        train_correct_predictions = 0
        train_total_samples = 0

        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n--- Iniciando Época [{epoch+1}/{num_epochs}] | LR Atual: {current_lr:.1e} ---")

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()

            train_running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct_predictions += torch.sum(preds == labels.data)
            train_total_samples += labels.size(0)

            if (batch_idx + 1) % 100 == 0:
                print(f"Treino - Batch [{batch_idx+1}/{len(train_loader)}] | Custo Atual: {loss.item():.4f}")

       
        model.eval() 
        val_running_loss = 0.0
        val_correct_predictions = 0
        val_total_samples = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct_predictions += torch.sum(preds == labels.data)
                val_total_samples += labels.size(0)

        scheduler.step()

        train_epoch_loss = train_running_loss / train_total_samples
        train_epoch_acc = train_correct_predictions.double() / train_total_samples
        
        val_epoch_loss = val_running_loss / val_total_samples
        val_epoch_acc = val_correct_predictions.double() / val_total_samples

        print(f"Treino -> Loss: {train_epoch_loss:.4f} | Acurácia: {train_epoch_acc:.4f}")
        print(f"Validação -> Loss: {val_epoch_loss:.4f} | Acurácia: {val_epoch_acc:.4f}")

        # Salva o modelo baseando-se no desempenho da validação
        if val_epoch_loss < best_loss:
            best_loss = val_epoch_loss
            torch.save(model.state_dict(), out_path)
            print(f"-> Melhoria na Validação! Novo modelo salvo em: {out_path}")
            
    print("\nTreinamento concluído!")

if __name__ == '__main__':
   
    Train(model, criterion, optimizer, scheduler, num_epochs, train_loader, val_loader, out_path)