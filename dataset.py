# 文件：dataset.py

import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np
import config

class CustomDataset(Dataset):
    """
    自定义数据集类：输入为OS-SIM灰度图像，标签为HiLo算法生成的高度图
    文件结构要求：
        root_dir/
            images/img_XXX.png
            masks/mask_XXX.png
    支持 img_XXX.png 映射到 mask_XXX.png，无需重命名。
    """
    def __init__(self, root_dir, transform=None, freq_perturb=False):
        super(CustomDataset, self).__init__()
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, "images")
        self.mask_dir = os.path.join(root_dir, "masks")
        self.transform = transform
        self.freq_perturb = freq_perturb

        # 检查目录存在
        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"图像目录不存在：{self.img_dir}")
        if not os.path.exists(self.mask_dir):
            raise FileNotFoundError(f"高度图目录不存在：{self.mask_dir}")

        # 读取图像文件名列表
        img_files = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.png', '.jpg', '.tif'))])
        # 映射 img_XXX.png 到 mask_XXX.png
        self.img_names = []
        for img_file in img_files:
            if img_file.startswith('img_'):
                mask_file = img_file.replace('img_', 'mask_')
                if os.path.exists(os.path.join(self.mask_dir, mask_file)):
                    self.img_names.append(img_file)

        # 检查数据集是否为空
        if not self.img_names:
            img_files_str = ", ".join(img_files) if img_files else "无文件"
            mask_files = [f for f in os.listdir(self.mask_dir) if f.endswith(('.png', '.jpg', '.tif'))]
            mask_files_str = ", ".join(mask_files) if mask_files else "无文件"
            raise ValueError(
                f"未找到匹配的图像和高度图对：\n"
                f"图像目录 ({self.img_dir}) 包含文件：{img_files_str}\n"
                f"高度图目录 ({self.mask_dir}) 包含文件：{mask_files_str}\n"
                f"请确保图像文件 (img_XXX.png) 对应高度图文件 (mask_XXX.png)"
            )

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_name = img_name.replace('img_', 'mask_')
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = Image.open(img_path).convert('L')  # 灰度图
        mask = Image.open(mask_path).convert('L')  # 高度图

        if self.freq_perturb and np.random.rand() < 0.5:
            image = self._frequency_perturbation(image)

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)/255.0

        # 高度图保持连续值（回归任务）
        mask = mask.float()

        return image, mask

    def _frequency_perturbation(self, image):
        image_np = np.array(image).astype(np.float32) / 255.0
        height, width = image_np.shape
        freq_factor = np.random.uniform(0.8, 1.2)
        x = np.linspace(0, 2 * np.pi * 10 * freq_factor, width)
        fringe = np.sin(x)  # 1D 条纹，长度为 width
        perturbed = np.tile(fringe, (height, 1))  # 扩展到 (height, width)
        image_np = 0.7 * image_np + 0.3 * perturbed  # 广播相加
        image_np = np.clip(image_np, 0, 1) * 255.0
        return Image.fromarray(image_np.astype(np.uint8))