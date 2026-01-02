import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import os

class Model(nn.Module):

    def conv_block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.MaxPool2d(2)
        )

    def __init__(self):
        super(Model, self).__init__()
        
        self.features = nn.Sequential(
            Model.conv_block(3, 64),
            Model.conv_block(64, 128),
            Model.conv_block(128, 256),
            Model.conv_block(256, 512)
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 100)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def predict(self, inputs):
        self.eval()
        with torch.no_grad():
            outputs = self(inputs)
            _, preds = torch.max(outputs, 1)
        return preds

    def fit(self, trainset, epochs=2, learn_rte=0.001, bat_size=4, loss_tresh=0, testset=None, cutoffs=None, save_pt=10):
        assert loss_tresh>0, "loss threshhold must be a float greater than 0"
        assert epochs>0, "number of epochs must be an integer greater than 0"
        assert bat_size>=1, "batch size must be an integer greater than or equal to 1"
        assert learn_rte>0, "learning rate must be a float greater than 0"

        exit = False

        trainloader = torch.utils.data.DataLoader(trainset, batch_size=bat_size,
                                          shuffle=True, num_workers=4, pin_memory=True, prefetch_factor=2)
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(self.parameters(), lr=learn_rte, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)


        testloader = None
        if testset:
            testloader = torch.utils.data.DataLoader(testset, batch_size=bat_size,
                                shuffle=False, num_workers=2, pin_memory=True)
        
        train_len = len(trainloader)

        num_same =1
        p_loss = 99999.0
        saved = False
        
        for epoch in range(epochs):
            self.train() 
            if exit:
                break 
            running_loss = 0.0
            
            for i, data in enumerate(trainloader, 0):
                inputs, labels = data

                optimizer.zero_grad()

                lam = torch.distributions.Beta(1.0, 1.0).sample().item()
                index = torch.randperm(inputs.size(0))
                inputs_mixed = lam * inputs + (1 - lam) * inputs[index]
                labels_a, labels_b = labels, labels[index]

                outputs = self(inputs_mixed)
                loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)

                loss.backward()
                optimizer.step()
                running_loss += loss.item()


            t_running_loss = 0.0

            avg_loss= running_loss/train_len
            avg_loss_val = -1.0

            if testset:
                self.eval()

                with torch.no_grad():
                    for j, t_data in enumerate(testloader, 0):
                        t_inputs, t_labels = t_data
                        outputs = self(t_inputs)
                        t_loss = criterion(outputs, t_labels)
                        t_running_loss += t_loss.item()

                avg_loss_val = t_running_loss/len(testloader)

                scheduler.step(epoch)

                if avg_loss_val >= p_loss:
                    num_same += 1

                    if cutoffs and not saved and (num_same >= cutoffs//save_pt):
                        saved = True
                        torch.save(self.state_dict(), os.path.join("epoch_bests",f'{epoch + 1}_save.pt'))
                        print("model saved")
                else:
                    saved = False
                    num_same = 1
                    p_loss = avg_loss_val
            else:
                scheduler.step(epoch)

                if round(avg_loss,3) >= p_loss:
                    num_same += 1
                else:
                    num_same = 1
                    p_loss = avg_loss
            
            if (epoch + 1) % 5 == 0 or exit or epoch == 0:
                print(f'{epoch + 1}: Validation loss: {avg_loss_val:.4f}, Training loss: {avg_loss:.4f}')
            
            if (testset and avg_loss_val < loss_tresh) or ((not testset) and (avg_loss < loss_tresh)) or ( (cutoffs) and (num_same >= cutoffs) ):
                print(f'Early stopping: validation loss {avg_loss_val:.4f} compared to threshold {loss_tresh}, training loss {avg_loss:.4f} compared to {loss_tresh} cutoffs {num_same} compared to {cutoffs}')
                exit = True
                break
            running_loss = 0.0

        print('Finished Training')