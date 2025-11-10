import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ViT_B_16_Weights
import os
import shutil
import argparse
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
import random
import numpy as np
import sys
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
from torch.utils.tensorboard import SummaryWriter
import time

# 修复损坏图像问题
ImageFile.LOAD_TRUNCATED_IMAGES = True

def fix_seed(seed, deterministic=False):
    """Fix random seed for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = True

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=10, verbose=False, delta=0, path='checkpoint.pth', trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
            verbose (bool): If True, prints a message for each validation loss improvement.
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
            path (str): Path for the checkpoint to be saved to.
            trace_func (function): trace print function.
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        
    def __call__(self, val_loss, model, epoch):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, epoch)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, epoch)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, epoch):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'val_loss': val_loss
        }, self.path)
        self.val_loss_min = val_loss

class DualPathDiffuse(Dataset):
    """DualPathDiffuse dataset that combines original images and synthetic images."""
    
    def __init__(self, orig_root, syn_root, syn_multiplier=1, transform=None, is_train=True):
        """
        Args:
            orig_root: Root directory of original dataset
            syn_root: Root directory of synthetic images (with class folders)
            syn_multiplier: Number of synthetic images per original image (1, 2, etc.)
            transform: Image transforms
            is_train: Whether this is for training
        """
        self.orig_dataset = ImageFolder(orig_root)
        self.syn_root = syn_root
        self.syn_multiplier = syn_multiplier
        self.transform = transform
        self.is_train = is_train
        
        # 获取类别到文件夹名称的映射
        self.class_to_idx = self.orig_dataset.class_to_idx
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        
        # Build synthetic image paths (only for training set)
        self.syn_paths = []
        self.missing_syn_images = []
        self.corrupted_images = []
        
        if self.is_train:
            print("Building synthetic image paths for training set...")
            
            for idx, (orig_path, label) in enumerate(tqdm(self.orig_dataset.samples, desc="Scanning synthetic images")):
                orig_filename = os.path.splitext(os.path.basename(orig_path))[0]
                class_name = self.idx_to_class[label]
                
                class_syn_dir = os.path.join(syn_root, class_name)
                
                found_any = False
                for i in range(1, syn_multiplier + 1):
                    syn_filename = f"{orig_filename}_{i}.png"
                    syn_path = os.path.join(class_syn_dir, syn_filename)
                    
                    if os.path.exists(syn_path):
                        if self._is_valid_image(syn_path):
                            self.syn_paths.append((syn_path, label))
                            found_any = True
                        else:
                            self.corrupted_images.append(syn_path)
                    else:
                        for ext in ['.jpg', '.jpeg', '.JPG', '.JPEG']:
                            alt_syn_filename = f"{orig_filename}_{i}{ext}"
                            alt_syn_path = os.path.join(class_syn_dir, alt_syn_filename)
                            if os.path.exists(alt_syn_path) and self._is_valid_image(alt_syn_path):
                                self.syn_paths.append((alt_syn_path, label))
                                found_any = True
                                break
                
                if not found_any:
                    self.missing_syn_images.append({
                        'original_path': orig_path,
                        'class_name': class_name,
                        'original_filename': orig_filename
                    })
        
        # 记录数据集统计信息
        self.orig_count = len(self.orig_dataset)
        self.syn_count = len(self.syn_paths)
        self.total_count = self.orig_count + self.syn_count if is_train else self.orig_count
        
        print(f"\nDualPathDiffuse Dataset Statistics:")
        print(f"  Original images: {self.orig_count}")
        if self.is_train:
            print(f"  Synthetic images: {self.syn_count}")
            print(f"  Missing synthetic images: {len(self.missing_syn_images)}")
            print(f"  Corrupted synthetic images: {len(self.corrupted_images)}")
    
    def _is_valid_image(self, image_path):
        """检查图像文件是否可读"""
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except (IOError, SyntaxError, OSError) as e:
            print(f"Warning: Corrupted image {image_path}: {e}")
            return False
    
    def __len__(self):
        return self.total_count
    
    def __getitem__(self, index):
        max_retries = 3
        img_path = None
        label = None
        is_synthetic = 0  # 默认值
        
        try:
            if self.is_train:
                if index < self.orig_count:
                    # Original image
                    img_path, label = self.orig_dataset.samples[index]
                    is_synthetic = 0
                else:
                    # Synthetic image
                    syn_index = index - self.orig_count
                    img_path, label = self.syn_paths[syn_index]
                    is_synthetic = 1
            else:
                # Testing - only original images
                img_path, label = self.orig_dataset.samples[index]
                is_synthetic = 0
            
            # 加载图像
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            
            return image, label, is_synthetic
            
        except (OSError, IOError, SyntaxError) as e:
            print(f"Error loading image {img_path} on attempt 1: {e}")
            # 创建黑色图像作为替代
            if self.transform:
                image = self.transform(Image.new('RGB', (224, 224), color='black'))
            else:
                image = torch.zeros(3, 224, 224)
            return image, label, is_synthetic

def setup_multigpu_training(net, device_ids=None):
    """设置多GPU训练"""
    if device_ids is None:
        device_ids = list(range(torch.cuda.device_count()))
    
    if len(device_ids) > 1:
        print(f"Using {len(device_ids)} GPUs: {device_ids}")
        net = nn.DataParallel(net, device_ids=device_ids)
        batch_size_multiplier = len(device_ids)
    else:
        print("Using single GPU")
        batch_size_multiplier = 1
    
    return net, batch_size_multiplier

def train(epoch, net, trainloader, optimizer, criterion, device, train_log_file, args, writer=None, warmup_scheduler=None):
    """Training function for DualPathDiffuse."""
    print('\nEpoch: %d' % epoch)
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    
    # 用于统计原始图像和合成图像的数量
    orig_count = 0
    syn_count = 0
    
    progress_bar = tqdm(trainloader, ncols=100, desc=f'Epoch {epoch}')
    
    scaler = torch.amp.GradScaler('cuda')
    
    for batch_idx, (inputs, targets, is_synthetic) in enumerate(progress_bar):
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        is_synthetic = is_synthetic.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        with torch.amp.autocast('cuda'):
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            if isinstance(loss, tuple):
                loss = torch.mean(torch.stack(loss))
            else:
                loss = loss.mean()
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Warmup scheduler step for ViT
        if warmup_scheduler is not None:
            warmup_scheduler.dampen()
        
        train_loss += loss.item()
        
        if isinstance(outputs, tuple):
            outputs = torch.cat(outputs, dim=0)
            targets = torch.cat(targets, dim=0)
            is_synthetic = torch.cat(is_synthetic, dim=0)
        
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        orig_count += (is_synthetic == 0).sum().item()
        syn_count += (is_synthetic == 1).sum().item()
        
        if batch_idx % 10 == 0:
            progress_bar.set_postfix({
                'Loss': f'{train_loss/(batch_idx+1):.3f}',
                'Acc': f'{100.*correct/total:.1f}%'
            })
        
        if writer is not None and batch_idx % 10 == 0:
            writer.add_scalar('Train/Loss_batch', loss.item(), epoch * len(trainloader) + batch_idx)
            writer.add_scalar('Train/Acc_batch', 100. * correct / total, epoch * len(trainloader) + batch_idx)
    
    train_acc = 100. * correct / total
    train_loss = train_loss / (batch_idx + 1)
    
    print(f'Epoch {epoch}: Loss={train_loss:.4f}, Acc={train_acc:.2f}%')
    print(f'Training samples - Original: {orig_count}, Synthetic: {syn_count}, Total: {total}')
    
    if writer is not None:
        writer.add_scalar('Train/Loss', train_loss, epoch)
        writer.add_scalar('Train/Accuracy', train_acc, epoch)
        writer.add_scalar('Train/Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
        writer.add_scalar('Train/Original_Count', orig_count, epoch)
        writer.add_scalar('Train/Synthetic_Count', syn_count, epoch)
    
    # 写入训练日志文件
    with open(train_log_file, 'a+') as file:
        file.write(f'{epoch}, {optimizer.param_groups[0]["lr"]:.6f}, {train_loss:.4f}, {train_acc:.3f}, {orig_count}, {syn_count}\n')
    
    return train_loss, train_acc

def test(epoch, net, testloader, criterion, device, test_log_file, writer=None):
    """Test function for model evaluation."""
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        progress_bar = tqdm(testloader, ncols=60, desc=f'Test {epoch}')
        
        for batch_idx, (inputs, targets, _) in enumerate(progress_bar):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            with torch.amp.autocast('cuda'):
                outputs = net(inputs)
                loss = criterion(outputs, targets)
            
            if isinstance(outputs, tuple):
                outputs = torch.cat(outputs, dim=0)
                targets = torch.cat(targets, dim=0)
            
            test_loss += loss.mean().item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            if batch_idx % 20 == 0:
                progress_bar.set_postfix({'Acc': f'{100.*correct/total:.1f}%'})
    
    acc = 100. * correct / total
    test_loss = test_loss / (batch_idx + 1)
    
    print(f'Test {epoch}: Loss={test_loss:.4f}, Acc={acc:.2f}%')
    
    if writer is not None:
        writer.add_scalar('Test/Loss', test_loss, epoch)
        writer.add_scalar('Test/Accuracy', acc, epoch)
    
    # 写入测试日志文件
    with open(test_log_file, 'a+') as file:
        file.write(f'{epoch}, {test_loss:.4f}, {acc:.3f}\n')
    
    return test_loss, acc

def save_checkpoint(state, exp_dir, filename='checkpoint.pth', args=None):
    """Save the model checkpoint."""
    os.makedirs(exp_dir, exist_ok=True)
    filepath = os.path.join(exp_dir, filename)
    
    # 如果提供了args，也保存到checkpoint中
    if args is not None:
        state['args'] = args
    
    torch.save(state, filepath)
    print(f'Model saved to {filepath}')

def save_training_args(exp_dir, args):
    """保存训练参数到文件"""
    args_file = os.path.join(exp_dir, 'training_args.txt')
    
    with open(args_file, 'w') as f:
        f.write("=" * 50 + "\n")
        f.write("        TRAINING CONFIGURATION\n")
        f.write("=" * 50 + "\n\n")
        
        # 保存所有参数
        for arg in vars(args):
            value = getattr(args, arg)
            f.write(f"{arg:20} : {value}\n")
        
        f.write("\n" + "=" * 50 + "\n")
        f.write(f"Saved at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n")
    
    print(f"Training arguments saved to: {args_file}")

def save_final_results(exp_dir, best_acc, total_training_time, args):
    """保存最终训练结果到txt文件"""
    result_file = os.path.join(exp_dir, 'final_results.txt')
    
    with open(result_file, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("           TRAINING FINAL RESULTS\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("📊 PERFORMANCE SUMMARY\n")
        f.write(f"   Best Test Accuracy: {best_acc:.2f}%\n\n")
        
        f.write("⚙️ TRAINING CONFIGURATION\n")
        f.write(f"   Dataset: {args.dataset}\n")
        f.write(f"   Model: {args.model}\n")
        f.write(f"   Image Size: {args.size}\n")
        f.write(f"   Synthetic Multiplier: {args.syn_multiplier}\n")
        f.write(f"   Learning Rate: {args.lr}\n")
        f.write(f"   Batch Size: {args.batch_size}\n")
        f.write(f"   Random Seed: {args.seed}\n")
        f.write(f"   Number of Classes: {args.num_classes}\n")
        f.write(f"   Number of Workers: {args.num_workers}\n")
        f.write(f"   Mixed Precision: {args.amp}\n")
        f.write(f"   Early Stopping: {args.early_stop}\n")
        f.write(f"   Early Stopping Patience: {args.patience}\n\n")
        
        f.write("⏰ TRAINING TIME\n")
        f.write(f"   Total training time: {total_training_time:.2f} seconds\n")
        f.write(f"   Total training time: {total_training_time/3600:.2f} hours\n\n")
        
        f.write("📁 OUTPUT DIRECTORY\n")
        f.write(f"   {exp_dir}\n\n")
        
        f.write("📈 HOW TO VIEW RESULTS\n")
        f.write("   1. Training logs: training_log.csv\n")
        f.write("   2. Test logs: test_log.csv\n")
        f.write("   3. Training arguments: training_args.txt\n")
        f.write("   4. TensorBoard: tensorboard --logdir=tensorboard_logs\n")
        f.write("   5. Best model: best_model.pth\n")
        f.write("   6. Final results: final_results.txt (this file)\n")
        
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"Results generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n")
    
    print(f"Final results saved to: {result_file}")

def resume_training(net, optimizer, scheduler, checkpoint_path):
    """Resume training from checkpoint."""
    # 检查文件是否存在
    if not os.path.isfile(checkpoint_path):
        print(f"❌ Checkpoint file not found: {checkpoint_path}")
        print(f"   Current working directory: {os.getcwd()}")
        print(f"   Absolute path: {os.path.abspath(checkpoint_path)}")
        return net, optimizer, scheduler, 0, 0.0
    
    print(f"✅ Loading checkpoint '{checkpoint_path}'")
    checkpoint = torch.load(checkpoint_path)
    
    # 打印checkpoint信息用于调试
    print(f"📋 Checkpoint keys: {list(checkpoint.keys())}")
    if 'epoch' in checkpoint:
        print(f"📅 Previous epoch: {checkpoint['epoch']}")
    if 'best_acc' in checkpoint:
        print(f"🏆 Previous best accuracy: {checkpoint['best_acc']:.2f}%")
    
    # Load model state dict
    if 'net' in checkpoint:
        if isinstance(net, nn.DataParallel):
            net.module.load_state_dict(checkpoint['net'])
        else:
            net.load_state_dict(checkpoint['net'])
        print("✅ Model state loaded")
    else:
        print("❌ No model state found in checkpoint")
    
    # Load optimizer state dict if available
    if 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        print("✅ Optimizer state loaded")
    else:
        print("❌ No optimizer state found in checkpoint")
    
    # Load scheduler state dict if available
    if 'scheduler' in checkpoint and scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler'])
        print("✅ Scheduler state loaded")
    elif scheduler is not None:
        print("❌ No scheduler state found in checkpoint")
    
    start_epoch = checkpoint.get('epoch', 0) + 1  # 从下一轮开始
    best_acc = checkpoint.get('best_acc', 0.0)
    
    print(f"🔄 Resuming from epoch {start_epoch}, previous best accuracy: {best_acc:.2f}%")
    
    return net, optimizer, scheduler, start_epoch, best_acc

def main():
    parser = argparse.ArgumentParser(description='PyTorch Training with DualPathDiffuse')
    parser.add_argument('--dataset', default='cub', choices=['cub','car','aircraft'], help='Dataset to use')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility')
    parser.add_argument("-g", "--gpu", default="0", type=int, help='GPU device ID')
    parser.add_argument('--model', type=str, choices=['resnet18', 'resnet50', 'densenet121', 'vit'], 
                        default='resnet18', help='Neural network model')
    parser.add_argument('--resume', '-r', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--resume_checkpoint', type=str, default=None,
                       help='Specific checkpoint file to resume from')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--syn_multiplier', type=int, default=1, 
                       help='Number of synthetic images per original image')
    parser.add_argument('--size', default=448, type=int, help='Input image size')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size per GPU')
    parser.add_argument('--num_workers', type=int, default=16, help='Number of data loading workers')
    parser.add_argument('--amp', action='store_true', default=True, help='Use mixed precision training')
    parser.add_argument('--early_stop', action='store_true', default=True, help='Enable early stopping')
    parser.add_argument('--patience', type=int, default=10, help='Patience for early stopping')
    
    # Path configuration
    parser.add_argument('--dataset_root', type=str, default="/root/autodl-tmp/dataset/origin",
                       help='Dataset root directory. Uses DATASET_ROOT env var if not provided.')
    parser.add_argument('--syn_root', type=str, default="/root/autodl-tmp/gemma_sd/gen_CUB/images",
                       help='Synthetic images root directory')
    
    args = parser.parse_args()
    
    # 设置路径
    dataset_root = args.dataset_root or os.environ.get('DATASET_ROOT', './datasets')
    
    # Set GPU device
    torch.cuda.set_device(args.gpu)
    fix_seed(seed=args.seed, deterministic=True)
    
    # Create experiment directory
    exp_dir = f"dualpathdiffuse_{args.dataset}_{args.model}_{args.size}_syn{args.syn_multiplier}"
    exp_dir = os.path.join("results", 'dualpathdiffuse_results', exp_dir)
    print(f"Saving results to {exp_dir}")
    os.makedirs(exp_dir, exist_ok=True)
    
    # 保存训练参数 - 在创建实验目录后立即保存
    save_training_args(exp_dir, args)
    
    # 创建TensorBoard writer
    log_dir = os.path.join(exp_dir, 'tensorboard_logs')
    writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard logs saved to: {log_dir}")
    print(f"To view TensorBoard, run: tensorboard --logdir={log_dir}")
    
    # Save current script
    shutil.copyfile(__file__, os.path.join(exp_dir, "train_dualpathdiffuse.py"))
    
    # 创建分开的日志文件
    train_log_file = os.path.join(exp_dir, 'training_log.csv')
    test_log_file = os.path.join(exp_dir, 'test_log.csv')
    
    # 初始化日志文件（如果不是恢复训练）
    if not os.path.exists(train_log_file) or not args.resume:
        with open(train_log_file, 'w') as file:
            file.write('Epoch, Learning_Rate, Loss, Accuracy, Orig_Count, Syn_Count\n')
    
    if not os.path.exists(test_log_file) or not args.resume:
        with open(test_log_file, 'w') as file:
            file.write('Epoch, Loss, Accuracy\n')
    
    # Dataset configuration
    NUM_CLASSES_DICT = {'cub': 200, 'aircraft': 100, 'car': 196}
    DATASETNAME_DICT = {'cub': 'CUB_200_2011', 'aircraft': 'Aircraft', 'car': 'StanfordCar'}
    
    nb_class = NUM_CLASSES_DICT[args.dataset]
    dataset_name = DATASETNAME_DICT[args.dataset]
    args.num_classes = nb_class
    
    # Model setup - 按照参考代码的方式处理 ViT
    IMG_SIZE_DICT = {
        "224": {"resize": 256, "crop_size": 224},
        "384": {"resize": 440, "crop_size": 384},
        "448": {"resize": 512, "crop_size": 448},
    }
    
    # ViT 特殊处理：强制使用 384 尺寸
    if args.model == 'vit':
        print("ViT model detected, forcing input size to 384")
        args.size = 384
    
    image_size, crop_size = IMG_SIZE_DICT[str(args.size)]['resize'], IMG_SIZE_DICT[str(args.size)]['crop_size']
    
    # 图像变换
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomCrop(crop_size, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop((crop_size, crop_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    
    # 数据集路径
    orig_dir = os.path.join(dataset_root, dataset_name)
    orig_train_dir = os.path.join(orig_dir, 'train')
    orig_test_dir = os.path.join(orig_dir, 'test')
    
    print("Loading datasets...")
    # Create datasets
    train_set = DualPathDiffuse(
        orig_root=orig_train_dir,
        syn_root=args.syn_root,
        syn_multiplier=args.syn_multiplier,
        transform=train_transform,
        is_train=True
    )
    
    test_set = DualPathDiffuse(
        orig_root=orig_test_dir,
        syn_root=args.syn_root, 
        syn_multiplier=args.syn_multiplier,
        transform=test_transform,
        is_train=False
    )
    
    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 模型加载 - 按照参考代码的方式处理 ViT
    if args.model == 'resnet18':
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Linear(net.fc.in_features, nb_class)
    elif args.model == 'resnet50':
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        net.fc = nn.Linear(net.fc.in_features, nb_class)
    elif args.model == 'densenet121':
        net = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1)
        net.classifier = nn.Linear(net.classifier.in_features, nb_class)
    elif args.model == 'vit':
        # 按照参考代码的方式加载 ViT
        net = torchvision.models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1)
        net.heads.head = nn.Linear(net.heads.head.in_features, nb_class)
        print("Using ViT-B/16 with SWAG pre-trained weights and 384x384 input")
    else:
        raise NotImplementedError(f"Model {args.model} not implemented")
    
    net = net.to(device)
    
    # 多GPU设置
    net, batch_size_multiplier = setup_multigpu_training(net)
    
    # 数据加载器
    effective_batch_size = args.batch_size * batch_size_multiplier
    print(f"Effective batch size: {effective_batch_size} ({args.batch_size} per GPU × {batch_size_multiplier} GPUs)")
    
    trainloader = DataLoader(
        train_set, 
        batch_size=effective_batch_size, 
        shuffle=True, 
        num_workers=min(16, args.num_workers),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True
    )
    
    testloader = DataLoader(
        test_set, 
        batch_size=effective_batch_size * 2,
        shuffle=False, 
        num_workers=min(8, args.num_workers),
        pin_memory=True,
        persistent_workers=True
    )
    
    # 优化器和损失函数 - 为 ViT 使用专门的配置
    if args.model == 'vit':
        # ViT 专用配置（按照参考代码）
        lr = 0.001  # 更小的学习率
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            net.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=5e-4,
        )
        # Cosine 学习率调度
        total_steps = 120 * len(trainloader.dataset) // effective_batch_size
        scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
        
        # Warmup 调度（需要安装 pytorch_warmup）
        try:
            import pytorch_warmup as warmup
            warmup_scheduler = warmup.LinearWarmup(
                optimizer, warmup_period=max(int(0.1 * total_steps), 1)
            )
            print("Using warmup scheduler for ViT")
        except ImportError:
            print("Warning: pytorch_warmup not installed, skipping warmup")
            warmup_scheduler = None
        
        epochs = 120  # 更少的训练轮次
    else:
        # CNN 模型的配置
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            net.parameters(),
            lr=args.lr * batch_size_multiplier,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True
        )
        scheduler = MultiStepLR(optimizer, milestones=[150, 225], gamma=0.1)
        warmup_scheduler = None
        epochs = 300
    
    # 训练参数
    start_epoch = 0
    best_acc = 0.0
    
    # 断点续训逻辑
    if args.resume:
        if args.resume_checkpoint:
            checkpoint_path = args.resume_checkpoint
            # 如果提供的是相对路径，转换为绝对路径
            if not os.path.isabs(checkpoint_path):
                checkpoint_path = os.path.join(os.getcwd(), checkpoint_path)
        else:
            # 尝试自动查找checkpoint文件
            possible_checkpoints = [
                os.path.join(exp_dir, 'best_model.pth'),
                os.path.join(exp_dir, 'checkpoint.pth'),
                os.path.join(exp_dir, 'checkpoint_epoch_0.pth')
            ]
            checkpoint_path = None
            for cp in possible_checkpoints:
                if os.path.exists(cp):
                    checkpoint_path = cp
                    break
        
        if checkpoint_path:
            net, optimizer, scheduler, start_epoch, best_acc = resume_training(
                net, optimizer, scheduler, checkpoint_path
            )
        else:
            print("❌ No checkpoint file found for resuming training")
    
    # 初始化早停
    early_stopping = None
    if args.early_stop:
        early_stopping_path = os.path.join(exp_dir, 'early_stopping_checkpoint.pth')
        early_stopping = EarlyStopping(patience=args.patience, verbose=True, path=early_stopping_path)
    
    print(f"\nStarting training from epoch {start_epoch} to {epochs}")
    print(f"Best accuracy so far: {best_acc:.2f}%")
    print(f"Using {trainloader.num_workers} data loading workers")
    print(f"Mixed precision training: {args.amp}")
    print(f"Early stopping: {args.early_stop} (patience: {args.patience})")
    if args.model == 'vit':
        print("ViT specific configuration:")
        print(f"  Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"  Epochs: {epochs}")
        print(f"  Scheduler: CosineAnnealingLR")
        print(f"  Warmup: {'Enabled' if warmup_scheduler is not None else 'Disabled'}")
    
    # 记录训练开始时间
    total_start_time = time.time()
    
    # 训练循环
    for epoch in range(start_epoch, epochs):
        epoch_start_time = time.time()
        
        # 训练 - 传入train_log_file和warmup_scheduler
        train_loss, train_acc = train(epoch, net, trainloader, optimizer, criterion, device, train_log_file, args, writer, warmup_scheduler)
        
        # 测试 - 传入test_log_file
        test_loss, acc = test(epoch, net, testloader, criterion, device, test_log_file, writer)
        
        # 更新学习率（ViT 使用 Cosine 调度，CNN 使用 MultiStep 调度）
        scheduler.step()
        
        epoch_time = time.time() - epoch_start_time
        print(f'Epoch {epoch} completed in {epoch_time:.2f}s')
        
        # 保存最佳模型
        if acc > best_acc:
            print('Saving best model...')
            best_acc = acc
            state = {
                'net': net.module.state_dict() if isinstance(net, nn.DataParallel) else net.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'acc': acc,
                'epoch': epoch,
                'best_acc': best_acc,
            }
            save_checkpoint(state, exp_dir, 'best_model.pth', args)
        
        # 早停检查
        if early_stopping is not None:
            early_stopping(test_loss, net, epoch)
            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch}")
                break
        
        # 定期保存checkpoint
        if epoch % 10 == 0:
            state = {
                'net': net.module.state_dict() if isinstance(net, nn.DataParallel) else net.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'acc': acc,
                'epoch': epoch,
                'best_acc': best_acc,
            }
            save_checkpoint(state, exp_dir, f'checkpoint_epoch_{epoch}.pth')
    
    # 计算总训练时间
    total_training_time = time.time() - total_start_time
    
    # 保存最终结果到txt文件
    save_final_results(exp_dir, best_acc, total_training_time, args)
    
    # 关闭TensorBoard writer
    writer.close()
    
    print(f"\nTraining completed! Best accuracy: {best_acc:.2f}%")
    print(f"Total training time: {total_training_time/3600:.2f} hours")
    print(f"All results saved to: {exp_dir}")
    print(f"TensorBoard logs saved to: {log_dir}")
    print(f"To view TensorBoard, run: tensorboard --logdir={log_dir}")

if __name__ == "__main__":
    main()