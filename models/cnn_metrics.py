import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split # <- Adicionado random_split
from torchvision import datasets, transforms
from torchvision.models import resnet50
import numpy as np

try:
    from sklearn.metrics import classification_report
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando o dispositivo para avaliação: {device}")

batch_size = 32  
data_path = 'dataset/reconhecimentoPlacas/archive'
model_path = "best_model.pt"  

data_transforms = transforms.Compose([
    transforms.Resize((224, 224), antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("Carregando dados do GTSRB")
full_test_dataset = datasets.GTSRB(
    root=data_path, 
    split='test', 
    download=True, 
    transform=data_transforms
)

total_test_size = len(full_test_dataset)
val_size = total_test_size // 2
test_size = total_test_size - val_size

_, test_dataset = random_split(
    full_test_dataset, 
    [val_size, test_size], 
    generator=torch.Generator().manual_seed(42)
)

print(f"Total original: {total_test_size} | Reservado para Teste Final: {len(test_dataset)}")

test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

print("\nInicializando a arquitetura ResNet-50...")
model = resnet50()
num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(num_ftrs, 43)
)

print(f"A carregar os pesos de: {model_path}")
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)


def Evaluate(model, dataloader):
    model.eval()  
    
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    
    all_preds = []
    all_labels = []
    
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())      
   
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    print("Relatório de Classificação Detalhado (Precision, Recall, F1-Score):")
    print(classification_report(all_labels, all_preds, digits=4))

if __name__ == '__main__':
    Evaluate(model, test_loader)