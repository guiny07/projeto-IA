import torch 
import torch.nn as nn 
import torch.optim as optim 
import matplotlib.pyplot as plt 
import os 
import sys 

from torch.utils.data import DataLoader, random_split
from torchvision.datasets import GTSRB

from models.vit_model import create_vit_model 
from utils.transforms import train_transforms, test_transforms 

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

device = torch.device(
    "cuda" if torch.cuda.is_available() 
    else "cpu"
)

# Carregamento do dataset GTSRB
train_dataset = GTSRB(
    root='data',
    split='train',
    download=True,
    transform=train_transforms
)

test_dataset = GTSRB(
    root='data',
    split='test',
    download=True,
    transform=test_transforms
)

# Split 
train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size

train_dataset, val_dataset = random_split(
    train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# DataLoaders 
train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=4
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=4
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=4
)

# Modelo 
model = create_vit_model(num_classes=43).to(device)

# =========================
# Congela todos os parâmetros
# =========================

for param in model.parameters():
    param.requires_grad = False

# =========================
# Libera apenas a head
# =========================

for param in model.head.parameters():
    param.requires_grad = True


# Loss e optimizer 
criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.head.parameters(), 
    lr=1e-4,
    weight_decay=1e-4
)

# Scheduler 
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

num_epochs = 15 
best_val_loss = float('inf')

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []



def train_model():

    global best_val_loss

    for epoch in range(num_epochs):

        # =========================
        # TREINAMENTO
        # =========================

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            correct += (predicted == labels).sum().item()

            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # =========================
        # VALIDAÇÃO
        # =========================

        model.eval()

        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)

                val_correct += (predicted == labels).sum().item()

                val_total += labels.size(0)

        val_loss = val_running_loss / val_total
        val_acc = val_correct / val_total

        scheduler.step()

        # =========================
        # HISTÓRICO
        # =========================

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        # =========================
        # LOG
        # =========================

        current_lr = optimizer.param_groups[0]['lr']

        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        print(f"LR: {current_lr:.6f}")

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        # =========================
        # SALVAR MELHOR MODELO
        # =========================

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                "best_vit_model.pt"
            )

            print("Melhor modelo salvo!")




def evaluate_model():

    model.load_state_dict(
        torch.load("best_vit_model.pt")
    )

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            y_true.extend(labels.numpy())
            y_pred.extend(predicted.cpu().numpy())

    # =========================
    # MÉTRICAS
    # =========================

    acc = accuracy_score(y_true, y_pred)

    f1 = f1_score(
        y_true,
        y_pred,
        average='macro'
    )

    print(f"\nTest Accuracy: {acc:.4f}")
    print(f"F1-Score Macro: {f1:.4f}")

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_true,
            y_pred
        )
    )

    # =========================
    # MATRIZ DE CONFUSÃO
    # =========================

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    disp.plot(
        xticks_rotation='vertical'
    )

    plt.show()




if __name__ == "__main__":
    train_model()
    evaluate_model()



