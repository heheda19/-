import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from torch.utils.data import DataLoader
import torchvision.utils as vutils
from torchvision import transforms, models, datasets
from danaapp.attacks.danaapp import DANAAPP
import numpy as np
import matplotlib.pyplot as plt
from danaapp.loader import Normalize

# 设置设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache()



# 加载模型函数
def load_model(model_path):
    model = models.densenet201(pretrained=False)
    num_ftrs = model.classifier.in_features  # 1920
    model.classifier = torch.nn.Linear(num_ftrs, 30)
    state_dict = torch.load(model_path)
    model.load_state_dict(state_dict)
    # model = torch.nn.Sequential(Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),model.to(device)).eval()
    return model.to(device).eval()

# 数据路径与预处理
test_dir = '../dataset/AID_dataset/AID-82/val'

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # 标准化
])

test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 加载模型
model_path = '../home/models/AID_densenet201.pth'
model = load_model(model_path)
model.eval()


# 配置 DANAAPP 参数
eps = 16 / 255
steps = 10
alpha = eps / steps
method = "BIGSINIFGSM"

attack = DANAAPP(model, eps=eps, steps=steps, alpha=alpha, ieps=eps,method=method)
# attack.set_normalization_used(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])

# 无需保存中间参数
def dummy_save_func(*args, **kwargs):
    pass


# 执行攻击并评估
def test_danaapp_effect(model, test_loader, attack, device):
    correct_clean = 0
    correct_adv = 0
    total = 0
    adv_examples = []

    print(">> 开始对抗攻击测试 (DANAAPP)...")
    success_rates = []
    for i, (inputs, targets) in enumerate(test_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        # 原始准确率
        with torch.no_grad():
            outputs_clean = model(inputs)
        _, pred_clean = outputs_clean.max(1)
        correct_clean += (pred_clean == targets).sum().item()

        # DANAAPP攻击
        adv_images = attack(inputs, targets,save_func=dummy_save_func,save_steps=[],output_dir=None)
        print(adv_images.min().item(), adv_images.max().item())

        with torch.no_grad():
            outputs_adv = model(adv_images)
        _, pred_adv = outputs_adv.max(1)
        correct_adv += (pred_adv == targets).sum().item()
        success_rates.append((outputs_adv.argmax(dim=-1) != targets).float().mean().item())
        total += targets.size(0)

        if i == 0:
            vutils.save_image(adv_images[:8], 'danaa_adv_examples.png', nrow=4)

    acc_clean = correct_clean / total * 100
    acc_adv = correct_adv / total * 100
    asr = 1 - acc_adv / 100

    print(f"原始准确率: {acc_clean:.2f}%")
    print(f"对抗准确率: {acc_adv:.2f}%")
    print(f"攻击成功率 (ASR): {asr:.4f}")

    # 结果写入日志
    result_path = "../record/"
    os.makedirs(result_path, exist_ok=True)
    with open(result_path + '201_danaapp_results.txt', 'a') as f:
        f.write(f"攻击算法: DANAAPP\n")
        f.write(f"扰动范围: eps={eps:.6f}\n")
        f.write(f"原始准确率: {acc_clean:.2f}%\n")
        f.write(f"对抗准确率: {acc_adv:.2f}%\n")
        f.write(f"攻击成功率: {asr:.4f}\n")
        f.write(f"第二种攻击成功率: {np.mean(success_rates):.4f}\n\n")

# 运行测试
dummy_input = torch.randn(1, 3, 224, 224).to(device)
with torch.no_grad():
    output = model(dummy_input)
print(output.shape)  # 应为 [1, 30]

test_danaapp_effect(model, test_loader, attack, device)

# 可视化对抗图像
print(">> 显示部分对抗样本")
img = plt.imread('danaa_adv_examples.png')
plt.imshow(img)
plt.axis('off')
plt.title("DANAAPP Adversarial Examples")
plt.show()
