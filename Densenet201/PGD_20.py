import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm

# 数据预处理及加载
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

test_data_path = '../dataset/AID_dataset/AID-82/val'

test_dataset = datasets.ImageFolder(root=test_data_path, transform=transform)

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"测试集类别： {test_dataset.classes}")

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 定义 PGD 攻击函数
def pgd_attack(model, images, labels, criterion, eps=8/255, alpha=2/255, iters=20):
    original_images = images.clone().detach().to(device)
    images = original_images.clone().detach().requires_grad_(True).to(device)

    for _ in range(iters):
        outputs = model(images)
        loss = criterion(outputs, labels)

        model.zero_grad()
        grad = torch.autograd.grad(loss, images, retain_graph=False, create_graph=False)[0]

        adv_images = images + alpha * grad.sign()
        adv_images = torch.clamp(adv_images, min=0, max=1)
        adv_images = torch.clamp(adv_images, min=original_images - eps, max=original_images + eps)

        images = adv_images.clone().detach().requires_grad_(True)

    return images.detach()


# 定义攻击成功率评估函数（关键修改：将攻击生成部分移出 no_grad）
def evaluate_attack_success(model, attack_func, test_loader, device, target_model=None):
    model.eval()
    if target_model is None:
        target_model = model  # 默认是白盒攻击
    target_model.eval()

    correct_clean = 0
    correct_adv = 0
    total = 0

    criterion = nn.CrossEntropyLoss()

    for images, labels in tqdm(test_loader, desc="Evaluating Attack"):
        images, labels = images.to(device), labels.to(device)

        # Clean Accuracy
        with torch.no_grad():
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct_clean += (preds == labels).sum().item()

        # Generate adversarial examples （不能放在 no_grad 中！）
        adv_images = attack_func(model, images, labels, criterion)

        # Evaluate on target model
        with torch.no_grad():
            adv_outputs = target_model(adv_images)
            _, adv_preds = torch.max(adv_outputs, 1)
            correct_adv += (adv_preds != labels).sum().item()  # 成功误导才算成功攻击

        total += labels.size(0)

    acc_clean = correct_clean / total
    asr = correct_adv / total

    print(f"Clean Accuracy: {acc_clean:.4f}")
    print(f"Attack Success Rate (ASR): {asr:.4f}")

    return asr


# 加载模型并调用攻击进行测试

# 加载 EfficientNet-B3 干净模型（源模型）
def load_model(model_path):
    model = models.densenet201(pretrained=False)
    num_ftrs = model.classifier.in_features  # 1920
    model.classifier = torch.nn.Linear(num_ftrs, 30)
    state_dict = torch.load(model_path)
    model.load_state_dict(state_dict)
    # model = torch.nn.Sequential(Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),model.to(device)).eval()
    return model.to(device).eval()

# 可选：加载 ResNet50 模型用于迁移攻击测试
# model_resnet50 = models.resnet50(pretrained=True)
# model_resnet50.fc = nn.Linear(2048, num_classes)
# model_resnet50.load_state_dict(torch.load('best_resnet50.pth'))
# model_resnet50 = model_resnet50.to(device)
# model_resnet50.eval()

# 白盒攻击成功率（ASR）
print("White-box ASR on Densenet201:")
model_path = '../home/models/AID_densenet201.pth'
model = load_model(model_path)
whitebox_asr = evaluate_attack_success(model, pgd_attack, test_loader, device)
