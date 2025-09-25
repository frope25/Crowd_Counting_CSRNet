import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from datasets import CrowdDataset
from model import CSRNet
from torchvision import transforms
import os
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
BATCH_SIZE = 2
LR = 1e-5 
EPOCHS = 5
VAL_SPLIT = 0.1

mse_loss = nn.MSELoss()

def train_fn(loader, model, criterion,  optimizer):
    model.train()
    total_loss = 0
    total_mae = 0
    total_rmse = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for imgs, targets in pbar:
        imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)

        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        # Hitung count metrics
        pred_count = outputs.sum().item()
        gt_count = targets.sum().item()
        mae = abs(pred_count - gt_count)
        rmse = (mae ** 2) ** 0.5

        total_loss += loss.item()
        total_mae += mae
        total_rmse += rmse

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "gt": f"{gt_count:.1f}",
            "pred": f"{pred_count:.1f}"
        })

    n = len(loader)
    return total_loss / n, total_mae / n, total_rmse / n

def eval_fn(loader, model, criterion):
    model.eval()
    total_loss = 0
    total_mae = 0
    total_rmse = 0

    pbar = tqdm(loader, desc="Validating", leave=False)
    with torch.no_grad():
        for imgs, targets in pbar:
            imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
            outputs = model(imgs)

            loss = criterion(outputs, targets)

            pred_count = outputs.sum().item()
            gt_count = targets.sum().item()
            mae = abs(pred_count - gt_count)
            rmse = (mae ** 2) ** 0.5

            total_loss += loss.item()
            total_mae += mae
            total_rmse += rmse

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "gt": f"{gt_count:.1f}",
                "pred": f"{pred_count:.1f}"
            })
    n = len(loader)
    return total_loss / n, total_mae / n, total_rmse / n

def custom_loss(pred, target):
    pixel_loss = mse_loss(pred, target)
    count_loss = torch.abs(pred.sum() - target.sum())  # L1 loss untuk counting

    return pixel_loss + 0.01 * count_loss  

def main():
    # Augmentasi untuk training
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(512, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Transformasi untuk validasi
    val_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load dataset train (pakai augmentasi)
    full_dataset = CrowdDataset(
        root_dir="/Users/macbookpro/Documents/Documents/open_project/compe/Hology/penyisihan-hology-8-0-2025-data-mining/train",
        transform=None,   # <-- jangan kasih transform langsung di sini
        target_size=(512, 512)
    )

    # Split train/val index
    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Override transform di subset
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform

    # DataLoader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    # Model + optimizer + scheduler
    model = CSRNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

    best_mae = float("inf")

    for epoch in range(EPOCHS):
        train_loss, train_mae, train_rmse = train_fn(train_loader, model, custom_loss, optimizer)
        val_loss, val_mae, val_rmse = eval_fn(val_loader, model, custom_loss)

        print(f"Epoch [{epoch+1}/{EPOCHS}]")
        print(f"  Train | Loss: {train_loss:.4f}, MAE: {train_mae:.2f}, RMSE: {train_rmse:.2f}")
        print(f"  Val   | Loss: {val_loss:.4f}, MAE: {val_mae:.2f}, RMSE: {val_rmse:.2f}")

        # Save best model
        if val_mae < best_mae:
            best_mae = val_mae
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/csrnet_best.pth")
            print(f"  ✅ Saved Best Model (MAE={best_mae:.2f})")

        scheduler.step()



if __name__ == "__main__":
    main()
