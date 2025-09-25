# visualize.py
import torch
import matplotlib.pyplot as plt
from torchvision import transforms
from datasets import CrowdDataset
from model import CSRNet
import os

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

def visualize_sample(model, dataset, idx=0):
    model.eval()
    img, target = dataset[idx]
    img = img.unsqueeze(0).to(DEVICE)  # tambah batch dim
    target = target.squeeze(0).cpu().numpy()

    with torch.no_grad():
        pred = model(img).squeeze(0).squeeze(0).cpu().numpy()

    gt_count = target.sum()
    pred_count = pred.sum()

    print(f"Image idx {idx} | GT Count: {gt_count:.2f}, Pred Count: {pred_count:.2f}")

    # Plot input image, GT density, Pred density
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # Show input image
    axs[0].imshow(dataset[idx][0].permute(1, 2, 0))
    axs[0].set_title("Input Image")
    axs[0].axis("off")

    # Show GT density
    axs[1].imshow(target, cmap="jet")
    axs[1].set_title(f"GT Density (Sum={gt_count:.1f})")
    axs[1].axis("off")

    # Show Pred density
    axs[2].imshow(pred, cmap="jet")
    axs[2].set_title(f"Pred Density (Sum={pred_count:.1f})")
    axs[2].axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    dataset = CrowdDataset(
        root_dir="/Users/macbookpro/Documents/Documents/open_project/compe/Hology/penyisihan-hology-8-0-2025-data-mining/train",
        transform=transform,
        target_size=(512, 512)
    )

    model = CSRNet().to(DEVICE)
    model.load_state_dict(torch.load("checkpoints/csrnet_best.pth", map_location=DEVICE))

    # Tes visualisasi sample index ke-0
    visualize_sample(model, dataset, idx=0)

    # coba beberapa index lain
    # visualize_sample(model, dataset, idx=10)
    # visualize_sample(model, dataset, idx=20)
