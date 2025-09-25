import os
import torch
from torchvision import transforms
from PIL import Image
import pandas as pd
from model import CSRNet
import math

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

def main():
    # Transform sama seperti waktu training
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    # Path folder test images
    img_dir = "/Users/macbookpro/Documents/Documents/open_project/compe/Hology/penyisihan-hology-8-0-2025-data-mining/test/images" 
    img_files = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]

    # Load model yang sudah dilatih
    model = CSRNet().to(DEVICE)
    model.load_state_dict(torch.load("checkpoints/csrnet_epoch4.pth", map_location=DEVICE))
    model.eval()

    results = []

    with torch.no_grad():
        for img_name in img_files:
            img_path = os.path.join(img_dir, img_name)
            img = Image.open(img_path).convert("RGB")
            img = transform(img).unsqueeze(0).to(DEVICE)

            # Prediksi density map
            pred = model(img)

            # Hitung jumlah orang dari density map
            count = pred.sum().item()
            count_ceiled = math.ceil(count)

            results.append({
                "image_id": img_name,
                "predicted_count": count_ceiled
            })

    # Simpan ke CSV
    df = pd.DataFrame(results)
    df.to_csv("predictions.csv", index=False)
    print("Predictions saved to predictions.csv")


if __name__ == "__main__":
    main()
