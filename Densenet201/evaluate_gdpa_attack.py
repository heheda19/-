import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from torch.utils.data import DataLoader
import torchvision.utils as vutils
from gdpa.models import load_generator  # 根据你的模型调整
from gdpa.gdpa import perturb_image  # 使用你提供的函数来应用补丁
from torchvision import transforms, models, datasets
import matplotlib.pyplot as plt
import os

torch.cuda.empty_cache()
# 设置设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model(model_path):
    model_ft = models.densenet201(pretrained=False)
    num_ftrs = model_ft.classifier.in_features  # 1920
    model_ft.classifier = torch.nn.Linear(num_ftrs, 30)
    # 加载保存的模型权重
    state_dict = torch.load(model_path)  # 加载模型权重
    # 将加载的权重应用到模型中
    model_ft.load_state_dict(state_dict)
    # 将模型移到 GPU
    model_ft = model_ft.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    # 设置为评估模式
    model_ft.eval()
    return model_ft



# 加载已训练的模型
model_path = '../home/models/AID_densenet201.pth'  # 你的模型路径
model = load_model(model_path)  # 加载你的模型
model.to(device)
model.eval()

# AID数据集的路径和数据加载
test_dir = '../dataset/AID_dataset/AID-82/val'  # 测试集路径

# 数据预处理
data_transforms = {
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # 标准化
    ]),
}

# 加载AID测试数据集
test_dataset = datasets.ImageFolder(root=test_dir, transform=data_transforms['val'])
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 创建或加载补丁生成器
patch_size = 71  # 假设补丁大小为23，根据需要调整
patch_generator = load_generator(patch_size=patch_size, input_nc=3, ngf=64).to(device)  # 调整为你的补丁生成器


# 定义应用补丁并评估模型的函数
def test_patch_effect(model, test_loader, patch_generator, device):
    correct_clean = 0
    total_clean = 0
    correct_adv = 0
    total_adv = 0

    # 在测试过程中记录日志
    print("开始测试...")

    for i,(inputs, targets) in  enumerate(test_loader):


        inputs, targets = inputs.to(device), targets.to(device)

        # 原始数据的准确率
        outputs_clean = model(inputs)  # 使用AID标准化方法
        _, predicted_clean = outputs_clean.max(1)
        correct_clean += (predicted_clean == targets).sum().item()
        total_clean += targets.size(0)

        # 对输入图像应用补丁
        perturbed_inputs = perturb_image(inputs, patch_generator, devide_theta=3000, device=device)  # 使用正确的补丁生成器和参数

        # 对抗补丁后的准确率
        outputs_adv = model(perturbed_inputs)  # 使用AID标准化方法
        _, predicted_adv = outputs_adv.max(1)
        correct_adv += (predicted_adv == targets).sum().item()
        total_adv += targets.size(0)

        if i == 0:  # 保存前8张可视化图片
            vutils.save_image(perturbed_inputs[:8], 'adv_examples.png', nrow=4)



    # 计算原始准确率、对抗准确率和攻击成功率（ASR）
    acc_clean = correct_clean / total_clean * 100
    acc_adv = correct_adv / total_adv * 100
    asr = 1 - acc_adv / 100  # 攻击成功率（ASR）

    print(f"原始准确率: {acc_clean:.4f}")
    print(f"对抗补丁后准确率: {acc_adv:.4f}")
    print(f"攻击成功率（ASR）: {asr:.4f}")

    # 保存准确率和ASR结果到文件
    resultpath = "../record/"
    if not os.path.exists(resultpath):
        os.makedirs(resultpath)
    with open(resultpath+'201_gdpa_results.txt', 'a') as f:
        f.write(f"补丁大小: {patch_size:.4f}\n")
        f.write(f"原始准确率: {acc_clean:.4f}\n")
        f.write(f"对抗补丁后准确率: {acc_adv:.4f}\n")
        f.write(f"攻击成功率（ASR）: {asr:.4f}\n")


# 运行测试，检查补丁效果
test_patch_effect(model, test_loader, patch_generator, device)

print(">> 显示部分对抗样本")
img = plt.imread('adv_examples.png')
plt.imshow(img)
plt.axis('off')
plt.title("Adversarial Examples")
plt.show()
