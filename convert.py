import torchvision
import torchvision.transforms as transforms
import torch
from Model import Model


model = Model()
model.load_state_dict(torch.load('46_save.pt'))
torch.save(model, 'model_v3.1.pt')
print("model saved")