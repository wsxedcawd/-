# 文件：predict.py（接入config.py）

import os
import torch
from PIL import Image
import torchvision.transforms as T
import torch.nn.functional as F
import argparse

from models.unet_hybrid_transformer import UNetHybridTransformer
import config

def load_model(weight_path, device):
    model = UNetHybridTransformer(
        in_channels=config.IN_CHANNELS,
        out_channels=config.OUT_CHANNELS,
        use_se=config.USE_CBAM,  # 使用CBAM代替SE
        use_transformer=config.USE_TRANSFORMER
    )
    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint)
    model.to(device)
    model.eval()
    return model

def preprocess_image(image_path, device):
    image = Image.open(image_path).convert('L')  # 灰度图
    transform = T.Compose([
        T.Resize(config.IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(mean=[0.5], std=[0.5])
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor, image.size[::-1]  # H, W

def postprocess_prediction(pred, orig_size):
    pred = F.interpolate(pred, size=orig_size, mode='bilinear', align_corners=False)
    return pred.squeeze().cpu().numpy()

def save_prediction(pred_height, save_path):
    pred_height = (pred_height - pred_height.min()) / (pred_height.max() - pred_height.min()) * 255.0  # 归一化到0-255
    pred_img = Image.fromarray(pred_height.astype('uint8'))
    pred_img.save(save_path)
    print(f"[INFO] 预测结果已保存至：{save_path}")

def main():
    parser = argparse.ArgumentParser(description="U-Net推理脚本")
    parser.add_argument('--image', type=str, default=config.PREDICT_IMAGE, help='输入图像路径')
    parser.add_argument('--weights', type=str, default=config.WEIGHTS_PATH, help='模型权重路径')
    parser.add_argument('--output', type=str, default=config.PREDICT_OUTPUT, help='输出图像路径')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.weights, device)
    image_tensor, orig_size = preprocess_image(args.image, device)

    with torch.no_grad():
        pred, _, _, _ = model(image_tensor)

    height_map = postprocess_prediction(pred, orig_size)
    save_prediction(height_map, args.output)

if __name__ == '__main__':
    main()