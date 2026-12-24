import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import numpy as np

class ChannelAttention(nn.Module):
    def __init__(self, in_ch, r=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, in_ch//r),
            nn.ReLU(),
            nn.Linear(in_ch//r, in_ch),
            nn.Sigmoid()
        )
    def forward(self, x):
        b,c,_,_ = x.size()
        att = self.avg_pool(x).view(b,c)
        att = self.fc(att).view(b,c,1,1)
        return x * att


class ResidualBlock(nn.Module):
    def __init__(self, ch, dropout_p=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(ch)
        self.drop = nn.Dropout2d(dropout_p)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class GeneCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(1, 32, 7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            ChannelAttention(32),
            ResidualBlock(32, 0.3),
            nn.MaxPool2d(2, 2)
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, 5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ChannelAttention(64),
            ResidualBlock(64),
            nn.MaxPool2d(2, 2)
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            ResidualBlock(128)
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        feat_map = self.stage3(x)
        g = self.gap(feat_map).flatten(1)
        logits = self.fc(g)
        return logits, g


class CLTGITMeanTeacher:
    def __init__(self, alpha_ema=0.95, lambda_consist=0.1, lr=1e-4, device="cuda"):
        self.device = torch.device(device)
        self.alpha = alpha_ema
        self.lamb = lambda_consist
        self.student = GeneCNN().to(self.device)
        self.teacher = GeneCNN().to(self.device)
        for p in self.teacher.parameters():
            p.requires_grad = False
        for t_p, s_p in zip(self.teacher.parameters(), self.student.parameters()):
            t_p.data.copy_(s_p.data)
        self.opt = torch.optim.Adam(self.student.parameters(), lr=lr)

        self.weak_aug = T.Compose([
            T.RandomHorizontalFlip(p=0.3),
            T.RandomVerticalFlip(p=0.3),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        ])
        self.strong_aug = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            T.Lambda(lambda t: t + torch.normal(0, 0.03, t.shape, device=t.device)),
            T.RandomErasing(p=0.5, scale=(0.02, 0.15))
        ])

    def ema_update_teacher(self):
        for t_p, s_p in zip(self.teacher.parameters(), self.student.parameters()):
            t_p.data = self.alpha * t_p.data + (1.0 - self.alpha) * s_p.data

    def focal_loss(self, logits, labels, alpha=0.25, gamma=2.0):
        ce = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce)
        return (alpha * torch.pow((1 - pt), gamma) * ce).mean()

    def consistency_loss(self, fs, ft):
        return self.lamb * F.mse_loss(fs, ft)

    def train_iter(self, x_raw, label, epoch):
        x_weak = self.weak_aug(x_raw)
        x_strong = self.strong_aug(x_raw)
        x_weak, x_strong = x_weak.to(self.device), x_strong.to(self.device)
        label = label.to(self.device)

        self.opt.zero_grad()
        with torch.no_grad():
            _, ft = self.teacher(x_weak)
        logit_s, fs = self.student(x_strong)

        l_focal = self.focal_loss(logit_s, label)
        if epoch >= 21:
            loss = l_focal + self.consistency_loss(fs, ft)
        else:
            loss = l_focal

        loss.backward()
        self.opt.step()
        self.ema_update_teacher()
        return loss.item()

    @torch.no_grad()
    def infer(self, x):
        x = x.to(self.device)
        logits, _ = self.student(x)
        prob = torch.softmax(logits, dim=1)
        return prob
