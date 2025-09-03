# 文件：config.py（升级版）

import os
import torch

# 📐 模型结构参数
IN_CHANNELS = 1             # 输入图像通道数（灰度图为1）
OUT_CHANNELS = 1            # 输出图像通道（高度图为1）
IMAGE_SIZE = (256, 256)     # 降低输入图像尺寸以减少计算量

USE_RESIDUAL = True         # 启用残差连接
USE_CBAM = False            # 禁用CBAM以减少计算开销（可根据需要开启）
USE_TRANSFORMER = True      # 启用Transformer模块（简化版本）

# 🔧 训练参数
BATCH_SIZE = 8              # 增加批次大小以提高GPU利用率（根据内存调整）
EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-3         # 增加正则化以减少过拟合
MOMENTUM = 0.9
FREQ_PERTURB = False        # 禁用频率扰动以加快训练（可根据需要开启）

# ⚙️ 学习率调度
USE_COSINE_LR = True        # 使用余弦退火调度

# 📁 路径配置
DATA_DIR = r"E:\pycha\tansunnet\data"  # 使用绝对路径避免相对路径问题
TRAIN_DIR = os.path.join(DATA_DIR, "train")  # 训练数据目录
VAL_DIR = os.path.join(DATA_DIR, "val")     # 验证数据目录
CHECKPOINT_DIR = r"E:\pycha\tansunnet\checkpoints"  # 使用绝对路径
LOG_DIR = r"E:\pycha\tansunnet\logs"       # 修正拼写错误，添加绝对路径

# 🧪 推理配置
PREDICT_IMAGE = r"E:\pycha\tansunnet\data\sample1.png"  # 使用绝对路径
WEIGHTS_PATH = os.path.join(CHECKPOINT_DIR, "unet_best.pth")
PREDICT_OUTPUT = r"E:\pycha\tansunnet\predict_result.png"  # 使用绝对路径

# ⚙️ 系统配置
NUM_WORKERS = 4             # 增加工作线程数以加速数据加载
SEED = 42                   # 随机种子
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 动态检测设备

# 路径检查并创建目录
for directory in [TRAIN_DIR, VAL_DIR, CHECKPOINT_DIR, LOG_DIR]:
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"创建目录：{directory}")
    else:
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"{directory} 不是目录，请检查路径")

# 数据集检查
train_images_dir = os.path.join(TRAIN_DIR, "images")
train_masks_dir = os.path.join(TRAIN_DIR, "masks")
val_images_dir = os.path.join(VAL_DIR, "images")
val_masks_dir = os.path.join(VAL_DIR, "masks")
for dir_path in [train_images_dir, train_masks_dir, val_images_dir, val_masks_dir]:
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"子目录不存在：{dir_path}，请检查数据结构")