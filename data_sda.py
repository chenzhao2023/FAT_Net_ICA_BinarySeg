import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# ---------- transforms ----------
transform = transforms.Compose([
    transforms.ToTensor()  # 自动归一化到 [0,1]
])

def resize_image(path, size=(512, 512)):
    """加载并调整图像大小为灰度图"""
    img = Image.open(path).convert('L')
    img = img.resize(size)
    return img

# ---------- 单域 Dataset ----------
class MyDataset(Dataset):
    """支持单个 domain 数据集 (source 或 target, 有标签)"""
    def __init__(self, img_dir, label_dir):
        """
        img_dir: 图像路径
        label_dir: 标签路径
        """
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.names = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img_path = os.path.join(self.img_dir, name)
        label_path = os.path.join(self.label_dir, name)

        img = resize_image(img_path)
        label = resize_image(label_path)

        img = transform(img)      # 自动归一化到 [0,1]
        label = transform(label)  # mask 自动归一化到 [0,1]

        return img, label, name

# ---------- Target-only Dataset (for test) ----------
class TargetDataset(Dataset):
    """测试集专用 (只包含目标域)，必须有标签"""
    def __init__(self, img_dir, label_dir):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.names = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img_path = os.path.join(self.img_dir, name)
        label_path = os.path.join(self.label_dir, name)

        img = resize_image(img_path)
        label = resize_image(label_path)

        img = transform(img)
        label = transform(label)

        return img, label, name

# ---------- Source + Target Dataset ----------
class PairedDataset(Dataset):
    """同时返回 source + target，一个 batch 里包含两个域"""
    def __init__(self, source_img_dir, source_label_dir,
                 target_img_dir, target_label_dir):
        self.source_dataset = MyDataset(source_img_dir, source_label_dir)
        self.target_dataset = MyDataset(target_img_dir, target_label_dir)

    def __len__(self):
        # 取 source 和 target 较小的长度，避免越界
        return min(len(self.source_dataset), len(self.target_dataset))

    def __getitem__(self, idx):
        img_s, mask_s, name_s = self.source_dataset[idx]
        img_t, mask_t, name_t = self.target_dataset[idx]
        return img_s, mask_s, name_s, img_t, mask_t, name_t

# ---------- 测试 ----------
if __name__ == '__main__':
    # 测试 source
    source_dataset = MyDataset("data_sda/source/images", "data_sda/source/masks")
    print("Source Data Length:", len(source_dataset))
    img_s, mask_s, name_s = source_dataset[0]
    print("Source:", name_s, img_s.shape, mask_s.shape)

    # 测试 target
    target_dataset = TargetDataset("data_sda/test/images", "data_sda/test/masks")
    print("Target Data Length:", len(target_dataset))
    img_t, mask_t, name_t = target_dataset[0]
    print("Target:", name_t, img_t.shape, mask_t.shape)

    # 测试 paired
    paired_dataset = PairedDataset("data_sda/source/images", "data_sda/source/masks",
                                   "data_sda/target/images", "data_sda/target/masks")
    print("Paired Dataset Length:", len(paired_dataset))
    img_s, mask_s, name_s, img_t, mask_t, name_t = paired_dataset[0]
    print("Paired Source:", name_s, img_s.shape, mask_s.shape)
    print("Paired Target:", name_t, img_t.shape, mask_t.shape)