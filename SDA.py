import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- 梯度反转 ----------
class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None

def grl(x, lambd=1.0):
    return GradientReverse.apply(x, lambd)


# ---------- 条件判别器 ----------
class CondDisc(nn.Module):
    """
    条件判别器，输入 feat + 条件 (pred 或 domain label)
    输出 domain logits
    """
    def __init__(self, feat_ch=1024, n_class=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(feat_ch + n_class, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, 3, 1, 1)
        )

    def forward(self, feat, cond):
        # cond: [B, n_class, H_cond, W_cond]
        cond_map = F.adaptive_avg_pool2d(cond, feat.shape[2:])  # 缩放到 feat 尺寸
        x = torch.cat([feat, cond_map], dim=1)
        out = self.conv(x)
        # 输出 [B,1,H,W] -> 全局平均池化 -> [B,1]
        out = F.adaptive_avg_pool2d(out, 1).view(out.size(0), 1)
        return out


# ---------- SDA 模块 ----------
class SDA(nn.Module):
    """
    Sub-domain Adaptation 模块
    可直接插入网络，作用于特征图
    """
    def __init__(self, in_channels=1024):
        super().__init__()
        self.in_channels = in_channels
        self.disc = CondDisc(feat_ch=in_channels, n_class=1)  # 条件判别器

    def forward(self, feat, lambd=0.1, cond=None):
        """
        feat: [B, C, H, W] 输入特征
        lambd: 梯度反转系数
        cond: 条件 tensor, 可用 pred 或 domain_label
        返回：
            feat_grl: 特征直接返回（训练时可用于 decoder）
            dom_out: 条件判别器输出 logits [B,1]
        """
        feat_grl = grl(feat, lambd)
        if cond is None:
            # 如果没有条件输入，默认全 0
            cond = torch.zeros(feat.size(0), 1, 1, 1).to(feat.device)
        dom_out = self.disc(feat_grl, cond)
        return feat_grl, dom_out


# ---------- 测试 ----------
if __name__ == '__main__':
    x = torch.randn(2, 1024, 32, 32)
    cond = torch.randn(2, 1, 8, 8)
    sda = SDA(in_channels=1024)
    feat_grl, dom_out = sda(x, lambd=0.5, cond=cond)
    print("feat_grl:", feat_grl.shape)  # [B, C, H, W]
    print("dom_out:", dom_out.shape)    # [B, 1]
