import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from scipy.ndimage import gaussian_filter


class CrowdDataset(Dataset):
    def __init__(self, root_dir, transform=None, target_size=(512, 512), sigma=4):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, "images")
        self.label_dir = os.path.join(root_dir, "labels")
        self.img_list = sorted(os.listdir(self.img_dir))
        self.transform = transform
        self.target_size = target_size
        self.sigma = sigma

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        img_name = self.img_list[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name.replace(".jpg", ".json"))

        # Load image
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size

        # Resize image
        img = img.resize(self.target_size, Image.BILINEAR)
        new_w, new_h = self.target_size

        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        # Load JSON annotation
        with open(label_path, "r") as f:
            anno = json.load(f)

        points = anno["points"]

        # Scale points ke ukuran baru
        scaled_points = []
        for p in points:
            x = p["x"] * (new_w / orig_w)
            y = p["y"] * (new_h / orig_h)
            scaled_points.append([x, y])

        # Membuat density map di resolusi output CSRNet (1/8 ukuran input)
        out_w, out_h = new_w // 8, new_h // 8
        down_points = []
        for x, y in scaled_points:
            down_points.append([x * (out_w / new_w), y * (out_h / new_h)])

        target = self.generate_density_map((out_h, out_w), down_points, sigma=self.sigma)
        target = torch.from_numpy(target).unsqueeze(0).float()

        return img, target

    def generate_density_map(self, shape, points, sigma=4):
        h, w = shape
        density = np.zeros((h, w), dtype=np.float32)

        # Tempatkan titik
        for x, y in points:
            if x < 0 or y < 0 or x >= w or y >= h:
                continue
            ix, iy = int(x), int(y)
            density[iy, ix] += 1.0

        # Gaussian blur
        density = gaussian_filter(density, sigma=sigma, mode="constant")

        # Normalisasi keras agar sum = jumlah orang
        gt_count = len(points)
        if density.sum() > 0:
            density *= (gt_count / density.sum())

        return density
