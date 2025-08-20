import torch
from torchvision import transforms, models, datasets
from torch import optim
from torch.utils.data import Dataset, DataLoader
import csv
import os
import torch
import torch.nn as nn
from datetime import datetime

# Function to find the latest checkpoint file
def find_latest_checkpoint(checkpoint_dir):
    # 列出目录中所有以 'checkpoint_' 开头且以 '.pth' 结尾的文件
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint_') and f.endswith('.pth')]
    if not checkpoint_files:
        return None
    # 按文件名中的数字（如 checkpoint_10.pth 中的 10）排序，找到最大的（最新）文件
    latest_checkpoint = max(checkpoint_files, key=lambda x: int(x.split('_')[1].split('.')[0]))
    # 返回完整的文件路径（目录 + 文件名）
    return os.path.join(checkpoint_dir, latest_checkpoint)



data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.RandomAffine(0, shear=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
        transforms.RandomAdjustSharpness(2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}


train_dir = '../dataset/AID_dataset/AID-82/train'  # 替换为你自己的 train 文件夹路径
test_dir = '../dataset/AID_dataset/AID-82/val'  # 替换为你自己的 test 文件夹路径
train_dataset = datasets.ImageFolder(root=train_dir, transform=data_transforms['train'])
test_dataset = datasets.ImageFolder(root=test_dir, transform=data_transforms['val'])

# 创建 DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
dataloaders = {'train': train_loader, 'val': val_loader}
dataset_sizes = {'train': len(train_dataset), 'val': len(test_dataset)}

model_ft = models.efficientnet_b3(pretrained=True)
# EfficientNet 的分类器部分是一个 nn.Sequential 模块，包含两层：
# classifier[0] 是 Dropout 层，classifier[1] 是最终的全连接
# 表示全连接层的输入维度（即特征提取器的输出特征数）
num_ftrs = model_ft.classifier[1].in_features
model_ft.classifier[1] = nn.Linear(num_ftrs, 30)
model_ft = model_ft.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))

# 加载 VGG19 预训练模型
# model_ft = models.vgg19(pretrained=True)
# # 获取 VGG19 最后一层全连接层的输入特征数
# num_ftrs = model_ft.classifier[6].in_features
#
# # 修改分类器的最后一层全连接层为适应30个类别
# model_ft.classifier[6] = nn.Linear(num_ftrs, 30)
#
# # 将模型转移到 GPU（如果可用）
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# model_ft = model_ft.to(device)

criterion = nn.CrossEntropyLoss()
optimizer_ft = optim.Adam(model_ft.parameters(), lr=0.00005, weight_decay=0.0005)

# optimizer_ft：绑定的优化器（上一行定义的 Adam）。
# mode='min'：监控的指标（如验证损失）需最小化。
# factor=0.3：学习率缩放因子（新学习率 = 当前学习率 × 0.3）。
# patience=3：若连续 3 个 epoch 验证损失未改善，则触发学习率衰减。
# verbose=True：每次调整学习率时输出日志信息
exp_lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer_ft, mode='min', factor=0.3, patience=3, verbose=True)


def save_checkpoint(model, optimizer, scheduler, epoch, filename):
    # 构建保存检查点的字典
    checkpoint = {
        'epoch': epoch + 1, # 保存下一个 epoch 的起始值
        'model_state_dict': model.state_dict(),     # 模型权重
        'optimizer_state_dict': optimizer.state_dict(),  # 优化器状态
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None # 调度器状态（如果有）
    }

    # 使用 PyTorch 的保存函数将字典写入文件
    torch.save(checkpoint, filename)


def load_checkpoint(model, optimizer, scheduler, filename):
    # 加载检查点文件
    checkpoint = torch.load(filename)
    # 恢复模型权重
    model.load_state_dict(checkpoint['model_state_dict'])

    # 恢复优化器状态
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # 如果调度器存在且检查点中保存了其状态，恢复调度器状态
    if scheduler:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # 返回保存地epoch（下一个要开始的epoch）
    return checkpoint['epoch']


# checkpoint_dir = '../'
# checkpoint_path = find_latest_checkpoint(checkpoint_dir)
start_epoch = 0
# if checkpoint_path and os.path.exists(checkpoint_path):
#     start_epoch = load_checkpoint(model_ft, optimizer_ft, exp_lr_scheduler, checkpoint_path) + 1
#     print(f"Resuming training from epoch {start_epoch}")
# else:
#     print("No checkpoint found, starting training from scratch")


def train_model(model, criterion, optimizer, scheduler, num_epochs, start_epoch,
                device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")):
    end_epoch = start_epoch + num_epochs

    # 定义日志文件名称training_log.csv，用于保存每一轮的训练和验证指标。
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    log_file = f'training_log_{timestamp}.csv'

    fieldnames = ['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc']

    # Initialize the log file with the fieldnames
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    with open(log_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    for epoch in range(start_epoch, end_epoch):
        print(f'\nEpoch {epoch + 1}/{end_epoch}')
        print('-' * 10)

        # Temporary storage for the current epoch's loss and accuracy
        epoch_data = {
            'train_loss': 0,
            'val_loss': 0,
            'train_acc': 0,
            'val_acc': 0
        }

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()  # Set model to evaluation mode

            # 初始化当前阶段的累积损失和正确预测数，用于后续计算平均损失和准确率
            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 清空优化器的梯度缓存，防止梯度累加。
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)

                    # dim = 1表示在行方向上寻找最大值索引记录到preds中
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            epoch_data[f'{phase}_loss'] = epoch_loss
            epoch_data[f'{phase}_acc'] = epoch_acc * 100  # Convert to percentage

            print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc * 100:.2f}%')

            if phase == 'train':
                train_losses.append(epoch_loss)
                train_accs.append(epoch_acc.item())
            else:
                val_losses.append(epoch_loss)
                val_accs.append(epoch_acc.item())

        with open(log_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow({
                'epoch': epoch + 1,
                'train_loss': epoch_data['train_loss'],
                'val_loss': epoch_data['val_loss'],
                'train_acc': epoch_data['train_acc'].item() if torch.is_tensor(epoch_data['train_acc']) else epoch_data[
                    'train_acc'],
                'val_acc': epoch_data['val_acc'].item() if torch.is_tensor(epoch_data['val_acc']) else epoch_data[
                    'val_acc']
            })

        # 保存检查点
        checkpoint_dir = './checkpoints'
        os.makedirs(checkpoint_dir, exist_ok=True)
        if ((epoch + 1) % 5 == 0 or epoch == end_epoch - 1):
            checkpoint_filename = os.path.join(checkpoint_dir, f'checkpoint_{epoch}.pth')
            save_checkpoint(model, optimizer, scheduler, epoch, checkpoint_filename)
    return model
model_ft = train_model(model_ft, criterion, optimizer_ft, exp_lr_scheduler, num_epochs=40, start_epoch=start_epoch)
# summary(model_ft, (3, 224, 224))

# Save the model

rootpath = "../home/models"  # 目标路径
if not os.path.exists(rootpath):
    os.makedirs(rootpath)

torch.save(model_ft.state_dict(), '../home/models/AID_efficientnet_b3.pth')