import torchvision
import torchvision.transforms as transforms
import torch
from Model import Model
from torchvision.transforms.autoaugment import AutoAugment, AutoAugmentPolicy
import os
import shutil


torch.set_num_threads(5)
torch.set_num_interop_threads(2)

transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    AutoAugment(AutoAugmentPolicy.CIFAR10),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
trainset = torchvision.datasets.CIFAR100(root='./data', train=True,
                                        download=True, transform=transform)

testset = torchvision.datasets.CIFAR100(root='./data', train=False,
                                       download=True, transform=transform)

model = torch.load('saved_models/model_v3.1.pt', weights_only=False)

try:
    shutil.rmtree("epoch_bests")
except:
    pass
os.makedirs("epoch_bests", exist_ok=False)
print("epoch_bests folder created")


try:
    model.fit(trainset, epochs=200000, learn_rte=0.0001, bat_size=64, loss_tresh=0.6, testset=testset, cutoffs=30)
finally:
    torch.save(model, 'model.pt')
    print("model saved")