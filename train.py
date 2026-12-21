import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import time
import argparse
import json
import random


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


def ConvMixer(dim, depth, kernel_size=5, patch_size=2, n_classes=10):
    return nn.Sequential(
        nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size),
        nn.GELU(),
        nn.BatchNorm2d(dim),
        *[nn.Sequential(
                Residual(nn.Sequential(
                    nn.Conv2d(dim, dim, kernel_size, groups=dim, padding="same"),
                    nn.GELU(),
                    nn.BatchNorm2d(dim)
                )),
                nn.Conv2d(dim, dim, kernel_size=1),
                nn.GELU(),
                nn.BatchNorm2d(dim)
        ) for i in range(depth)],
        nn.AdaptiveAvgPool2d((1,1)),
        nn.Flatten(),
        nn.Linear(dim, n_classes)
    )


class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.stride, self.pad = stride, c_out - c_in

    def shortcut(self, x):
        if self.stride == 1 and self.pad == 0:
            return x
        x = x[:, :, ::self.stride, ::self.stride]
        return nn.functional.pad(x, (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))


def ResNetCifar(depth=44, n_classes=10):
    n = (depth - 2) // 6
    layers = [nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]
    c_in = 16
    for c_out, stride in ((16, 1), (32, 2), (64, 2)):
        for i in range(n):
            layers.append(BasicBlock(c_in, c_out, stride if i == 0 else 1))
            c_in = c_out
    layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(64, n_classes)]
    return nn.Sequential(*layers)


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, dim=128, depth=5, heads=4, mlp_dim=256, patch_size=4, n_classes=10):
        super().__init__()
        n_tokens = (32 // patch_size) ** 2 + 1
        self.embed = nn.Conv2d(3, dim, patch_size, patch_size)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.blocks = nn.Sequential(*[ViTBlock(dim, heads, mlp_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1) + self.pos
        x = self.norm(self.blocks(x))
        return self.head(x[:, 0])


def build_model(args):
    if args.model == 'resnet44':
        return ResNetCifar(44)
    if args.model == 'vit':
        return ViT(args.vit_dim, args.vit_depth, args.vit_heads, args.vit_mlp, args.vit_psize)
    return ConvMixer(args.hdim, args.depth, patch_size=args.psize, kernel_size=args.conv_ks, n_classes=10)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', type=str, default=None)

    parser.add_argument('--batch-size', default=512, type=int)
    parser.add_argument('--scale', default=0.75, type=float)
    parser.add_argument('--reprob', default=0.25, type=float)
    parser.add_argument('--ra-m', default=8, type=int)
    parser.add_argument('--ra-n', default=1, type=int)
    parser.add_argument('--jitter', default=0.1, type=float)

    parser.add_argument('--hdim', default=256, type=int)
    parser.add_argument('--depth', default=8, type=int)
    parser.add_argument('--psize', default=2, type=int)
    parser.add_argument('--conv-ks', default=5, type=int)

    parser.add_argument('--wd', default=0.01, type=float)
    parser.add_argument('--clip-norm', action='store_true')
    parser.add_argument('--epochs', default=25, type=int)
    parser.add_argument('--lr-max', default=0.01, type=float)
    parser.add_argument('--workers', default=2, type=int)
    parser.add_argument('--seed', type=int, default=None, help='Random seed for training')

    parser.add_argument('--device', choices=('cuda', 'mps', 'cpu'), default='cuda')

    parser.add_argument('--model', choices=('convmixer', 'resnet44', 'vit'), default='convmixer')
    parser.add_argument('--aug', choices=('strong', 'weak'), default='strong')
    parser.add_argument('--holdout', default=0, type=int)
    parser.add_argument('--accum', default=1, type=int)
    parser.add_argument('--vit-dim', default=128, type=int)
    parser.add_argument('--vit-depth', default=5, type=int)
    parser.add_argument('--vit-heads', default=4, type=int)
    parser.add_argument('--vit-mlp', default=256, type=int)
    parser.add_argument('--vit-psize', default=4, type=int)
    args = parser.parse_args()
    if args.name is None:
        args.name = {'convmixer': 'ConvMixer', 'resnet44': 'ResNet-44', 'vit': 'ViT'}[args.model]

    device = torch.device(args.device)
    use_cuda = device.type == 'cuda'
    if device.type == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable. Check your macOS and PyTorch installation.')
    print(f'Device: {device} | PyTorch: {torch.__version__} | torchvision: {torchvision.__version__}')
    print("Training config: " + json.dumps(vars(args), sort_keys=True))

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if use_cuda:
            torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2471, 0.2435, 0.2616)

    if args.aug == 'weak':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std)
        ])
    else:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(args.scale, 1.0), ratio=(1.0, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandAugment(num_ops=args.ra_n, magnitude=args.ra_m),
            transforms.ColorJitter(args.jitter, args.jitter, args.jitter),
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std),
            transforms.RandomErasing(p=args.reprob)
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std)
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=train_transform)
    if args.holdout:
        order = torch.randperm(len(trainset), generator=torch.Generator().manual_seed(0)).tolist()
        evalset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                               download=True, transform=test_transform)
        testset = torch.utils.data.Subset(evalset, order[:args.holdout])
        trainset = torch.utils.data.Subset(trainset, order[args.holdout:])
        print(f'Holdout: training on {len(trainset)} images, evaluating on {len(testset)} held-out train images')
    else:
        testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                               download=True, transform=test_transform)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size,
                                              shuffle=True, num_workers=args.workers,
                                              persistent_workers=device.type == 'mps' and args.workers > 0)

    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size,
                                             shuffle=False, num_workers=args.workers,
                                             persistent_workers=device.type == 'mps' and args.workers > 0)


    model = build_model(args)
    print(f'Model: {args.model} | Parameters: {sum(p.numel() for p in model.parameters())} | Augmentation: {args.aug}')
    if use_cuda:
        model = nn.DataParallel(model)
    model = model.to(device)


    lr_schedule = lambda t: np.interp([t], [0, args.epochs*2//5, args.epochs*4//5, args.epochs],
                                      [0, args.lr_max, args.lr_max/20.0, 0])[0]

    opt = optim.AdamW(model.parameters(), lr=args.lr_max, weight_decay=args.wd)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=use_cuda)


    for epoch in range(args.epochs):
        start = time.time()
        train_loss, train_acc, n = 0, 0, 0
        for i, (X, y) in enumerate(trainloader):
            model.train()
            X, y = X.to(device), y.to(device)

            lr = lr_schedule(epoch + (i + 1)/len(trainloader))
            opt.param_groups[0].update(lr=lr)

            opt.zero_grad()
            for Xc, yc in zip(X.chunk(args.accum), y.chunk(args.accum)):
                with torch.autocast('cuda', enabled=use_cuda):
                    output = model(Xc)
                    loss = criterion(output, yc)

                scaler.scale(loss * yc.size(0) / y.size(0)).backward()
                train_loss += loss.item() * yc.size(0)
                train_acc += (output.max(1)[1] == yc).sum().item()
            if args.clip_norm:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            n += y.size(0)

        model.eval()
        test_acc, m = 0, 0
        with torch.no_grad():
            for i, (X, y) in enumerate(testloader):
                X, y = X.to(device), y.to(device)
                with torch.autocast('cuda', enabled=use_cuda):
                    output = model(X)
                test_acc += (output.max(1)[1] == y).sum().item()
                m += y.size(0)

        print(f'[{args.name}] Epoch: {epoch} | Train Acc: {train_acc/n:.4f}, Test Acc: {test_acc/m:.4f}, Time: {time.time() - start:.1f}, lr: {lr:.6f}')


if __name__ == '__main__':
    main()
