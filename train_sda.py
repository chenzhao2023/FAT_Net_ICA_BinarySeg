import os
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from net import FAT_Net_SDA
from data_sda import PairedDataset

# ---------------- 配置 ----------------
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
weight_path = "weights_sda"
data_path_s = r"data_sda/source"
data_path_t = r"data_sda/target"

epochs = 400
batch_size = 1
lr = 0.001
lambda_sda = 0.1  # SDA loss 权重

# --------------------------------
def dice_coefficient(pred, target, smooth=1e-10):
    pred = (pred >= 0.5).float()
    pred, target = pred.view(-1), target.view(-1)
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def save_checkpoint(epoch, model, optimizer):
    os.makedirs(weight_path, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict()},
               f'{weight_path}/epoch_{epoch}.pth')

# ---------------- 数据加载 ----------------
paired_dataset = PairedDataset(
    source_img_dir=os.path.join(data_path_s, "images"),
    source_label_dir=os.path.join(data_path_s, "masks"),
    target_img_dir=os.path.join(data_path_t, "images"),
    target_label_dir=os.path.join(data_path_t, "masks")
)

loader = DataLoader(paired_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# --------------------------------
net = FAT_Net_SDA().to(device)
opt = optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.5)
mse_loss = nn.MSELoss()
bce_loss = nn.BCEWithLogitsLoss()


checkpoint = False
chek = ''
if checkpoint and chek:
    net.load_state_dict(torch.load(f'{weight_path}/{chek}.pth')['model_state_dict'])
    print(f'Successful loading weight: {chek}')

for epoch in range(1, epochs + 1):
    net.train()
    total_dice_s, total_dice_t, total_loss_s, total_loss_t, total_loss_sda, batches = 0., 0., 0., 0., 0., 0


    current_lambda_sda = lambda_sda

    for i, (img_s, mask_s, _, img_t, mask_t, _) in enumerate(loader):
        img_s, mask_s = img_s.to(device), mask_s.to(device)
        img_t, mask_t = img_t.to(device), mask_t.to(device)
        B = img_s.size(0)


        img = torch.cat([img_s, img_t], dim=0)
        mask = torch.cat([mask_s, mask_t], dim=0)

        pred, dom_out = net(img, lambd=current_lambda_sda, cond=mask)

        pred_s, pred_t = pred[:B], pred[B:]
        mask_s, mask_t = mask[:B], mask[B:]

        # segmentation loss
        loss_s = mse_loss(torch.sigmoid(pred_s), mask_s)
        loss_t = mse_loss(torch.sigmoid(pred_t), mask_t)

        # SDA loss (domain adversarial)
        label_s = torch.zeros(B, 1, device=device)  # source=0
        label_t = torch.ones(B, 1, device=device)   # target=1
        labels = torch.cat([label_s, label_t], dim=0)
        loss_sda = bce_loss(dom_out, labels)

        # 总 loss
        loss = loss_s + loss_t + current_lambda_sda * loss_sda

        # 反向传播
        opt.zero_grad()
        loss.backward()
        opt.step()

        # dice
        dice_s = dice_coefficient(torch.sigmoid(pred_s), mask_s).item()
        dice_t = dice_coefficient(torch.sigmoid(pred_t), mask_t).item()

        total_dice_s += dice_s
        total_dice_t += dice_t
        total_loss_s += loss_s.item()
        total_loss_t += loss_t.item()
        total_loss_sda += loss_sda.item()
        batches += 1

        # 每 50 iter 打印
        if i % 50 == 0:
            print(f'Epoch {epoch} | Iter {i} | '
                  f'LossS={loss_s.item():.4f} LossT={loss_t.item():.4f} LossSDA={loss_sda.item():.4f} '
                  f'| DiceS={dice_s:.4f} DiceT={dice_t:.4f} | LambdaSDA={current_lambda_sda:.3f}')


    print(f'Epoch {epoch} Summary | '
          f'AvgLossS={total_loss_s/batches:.4f} AvgLossT={total_loss_t/batches:.4f} AvgLossSDA={total_loss_sda/batches:.4f} '
          f'| AvgDiceS={total_dice_s/batches:.4f} AvgDiceT={total_dice_t/batches:.4f} | LambdaSDA={current_lambda_sda:.3f}')


    if epoch % 5 == 0:
        save_checkpoint(epoch, net, opt)

    scheduler.step()