import os
def check_files(img_dir, mask_dir):
    img_files = [f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.tif'))]
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg', '.tif'))]
    matched_files = [f.replace('img_', 'mask_') for f in img_files if f.startswith('img_') and f.replace('img_', 'mask_') in mask_files]
    print(f"图像目录 ({img_dir}) 包含文件: {img_files}")
    print(f"高度图目录 ({mask_dir}) 包含文件: {mask_files}")
    print(f"匹配对数量: {len(matched_files)}")
check_files(r"E:\pycha\tansunnet\data\train\images", r"E:\pycha\tansunnet\data\train\masks")
check_files(r"E:\pycha\tansunnet\data\val\images", r"E:\pycha\tansunnet\data\val\masks")