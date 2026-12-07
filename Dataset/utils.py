import os
import sys
import torch
import pandas as pd
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch.utils.data as data
import torch.nn.functional as F
from Dataset.init_dataset import Cifar10FL,Cifar100FL
from torch.autograd import Variable
import torchvision.transforms as transforms
import random
from torchvision import datasets
from Dataset.sampling import iid_sampling, non_iid_dirichlet_sampling
from PIL import ImageFilter
from pathlib import Path


Seed = 0
seed = Seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
Project_Path = r'/home/fangxiuwen/'

class TwoCropTransform:
    """Create two crops of the same image"""
    def __init__(self, transform, transform_weak):
        self.transform = transform
        self.transform_weak = transform_weak
    def __call__(self, x):
        return [self.transform(x), self.transform_weak(x)]
    
class GaussianBlur(object):
    """Gaussian blur augmentation in SimCLR https://arxiv.org/abs/2002.05709"""
    def __init__(self, sigma=[.1, 2.]):
        self.sigma = sigma
    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x

class IndexedDataset(torch.utils.data.Dataset):
    """
    包装Dataset，返回(image, label, index)以便在shuffle=True时也能跟踪样本的真实索引
    """
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        data, label = self.dataset[idx]
        return data, label, idx


def init_logs(log_level=logging.INFO, log_path=None, sub_name=None):
    """
    初始化日志配置
    :param log_level: 日志级别
    :param log_path: 日志目录路径（如果为None则自动使用项目根目录下的Logs文件夹）
    :param sub_name: 日志文件名后缀
    :return: logger对象
    """
    # 获取logger实例
    logger = logging.getLogger(__name__)
    logger.setLevel(log_level)

    # 设置默认日志路径（项目根目录下的Logs文件夹）
    if log_path is None:
        project_root = Path(__file__).parent.parent  # 自动获取项目根目录
        log_path = str(project_root / "Logs")

    # 确保日志目录存在
    os.makedirs(log_path, exist_ok=True)

    # 生成日志文件名
    filename = os.path.splitext(os.path.basename(sys.argv[0]))[0]  # 获取当前脚本名（不带扩展名）
    if sub_name:
        log_name = f"{filename}_{sub_name}.log"
    else:
        log_name = f"{filename}.log"

    # 完整的日志文件路径
    logfile = os.path.join(log_path, log_name)

    # 创建文件handler
    fh = logging.FileHandler(logfile, mode='w')
    fh.setLevel(log_level)

    # 创建控制台handler
    console = logging.StreamHandler()
    console.setLevel(log_level)

    # 定义输出格式
    formatter = logging.Formatter(
        "%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s"
    )
    fh.setFormatter(formatter)
    console.setFormatter(formatter)

    # 添加handler
    logger.addHandler(fh)
    logger.addHandler(console)

    return logger

def mkdirs(dirpath):
    try:
        os.makedirs(dirpath)
    except Exception as _:
        pass

def load_cifar10_data(datadir, noise_type=None, noise_rate=0):
    transform = transforms.Compose([transforms.ToTensor()])
    cifar10_train_ds = Cifar10FL(datadir, train=True, download=True, transform=transform, noise_type=noise_type, noise_rate=noise_rate)
    cifar10_test_ds = Cifar10FL(datadir, train=False, download=True, transform=transform)
    X_train, y_train = cifar10_train_ds.data, cifar10_train_ds.target
    X_test, y_test = cifar10_test_ds.data, cifar10_test_ds.target
    return (X_train, y_train, X_test, y_test)

def load_cifar100_data(datadir, noise_type=None, noise_rate=0):
    transform = transforms.Compose([transforms.ToTensor()])
    cifar100_train_ds = Cifar100FL(datadir, train=True, download=True, transform=transform, noise_type=noise_type, noise_rate=noise_rate)
    cifar100_test_ds = Cifar100FL(datadir, train=False, download=True, transform=transform)
    X_train, y_train = cifar100_train_ds.data, cifar100_train_ds.target
    X_test, y_test = cifar100_test_ds.data, cifar100_test_ds.target
    return (X_train, y_train, X_test, y_test)

def partition_data(dataset, datadir, partition, num_classes, num_users, dirichlet_beta=1.0):
    if dataset == 'cifar10':
        X_train, y_train, X_test, y_test = load_cifar10_data(datadir)
    elif dataset == 'cifar100':
        X_train, y_train, X_test, y_test = load_cifar100_data(datadir)
    if partition == 'iid':
        net_dataidx_map = iid_sampling(y_train, num_users)
    elif partition == 'noniid':
        net_dataidx_map = non_iid_dirichlet_sampling(y_train, num_classes, num_users, dirichlet_beta=dirichlet_beta)
    return y_train, net_dataidx_map

def generate_proxy_data_indexs(dataset,datadir,size):
    if dataset == 'cifar10':
        X_train, y_train, X_test, y_test = load_cifar10_data(datadir)
    if dataset =='cifar100':
        X_train, y_train, X_test, y_test = load_cifar100_data(datadir)
    n_train = y_train.shape[0]
    all_idxs = [i for i in range(n_train)] # initial user and index for whole dataset
    idxs = np.random.choice(all_idxs, size, replace=False) # 'replace=False' make sure that there is no repeat
    return idxs

#-------Origin dataloader--------
def get_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=None, noise_type=None, noise_rate=0):
#-------Origin dataloader--------
    if dataset == 'cifar10':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: F.pad(
                Variable(x.unsqueeze(0), requires_grad=False),
                (4, 4, 4, 4), mode='reflect').data.squeeze()),
            transforms.ToPILImage(),
            transforms.ColorJitter(),
            transforms.RandomCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]], std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
        ])
        train_ds = Cifar10FL(datadir, dataidxs=dataidxs, train=True, transform=transform_train, noise_type=noise_type, noise_rate=noise_rate)
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]], std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
        ])
        test_ds = Cifar10FL(datadir, train=False, transform=transform_test)
    if dataset =='cifar100':
        transform_train = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343], 
                                std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        ])
        train_ds = Cifar100FL(datadir, dataidxs=dataidxs, train=True, transform=transform_train, noise_type=noise_type, noise_rate=noise_rate)
        transform_test = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343], 
                                std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        ])
        test_ds = Cifar100FL(datadir, train=False, transform=transform_test)
    if dataset == 'tinyimagenet':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        if dataidxs is None:
            train_ds = datasets.ImageFolder(datadir+'/train', transform=transform_train)
        else:
            train_ds = datasets.ImageFolder(datadir+'/train', transform=transform_train)
            train_ds = torch.utils.data.Subset(train_ds, dataidxs)
    train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, drop_last=True, shuffle=True,num_workers=4)
    test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, drop_last=True, shuffle=False,num_workers=4)
    return train_dl, test_dl, train_ds, test_ds

def get_indexed_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=None, noise_type=None, noise_rate=0):
    """
    带索引的DataLoader：返回(image, label, index)，即使shuffle=True也能跟踪样本真实索引
    用于Stage2训练时正确维护每个样本的p_clean_history
    """
    if dataset == 'cifar10':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: F.pad(
                Variable(x.unsqueeze(0), requires_grad=False),
                (4, 4, 4, 4), mode='reflect').data.squeeze()),
            transforms.ToPILImage(),
            transforms.ColorJitter(),
            transforms.RandomCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]], std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
        ])
        train_ds = Cifar10FL(datadir, dataidxs=dataidxs, train=True, transform=transform_train, noise_type=noise_type, noise_rate=noise_rate)
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]], std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
        ])
        test_ds = Cifar10FL(datadir, train=False, transform=transform_test)
    if dataset =='cifar100':
        transform_train = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343], 
                                std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        ])
        train_ds = Cifar100FL(datadir, dataidxs=dataidxs, train=True, transform=transform_train, noise_type=noise_type, noise_rate=noise_rate)
        transform_test = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343], 
                                std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        ])
        test_ds = Cifar100FL(datadir, train=False, transform=transform_test)
    if dataset == 'tinyimagenet':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        if dataidxs is None:
            train_ds = datasets.ImageFolder(datadir+'/train', transform=transform_train)
        else:
            train_ds = datasets.ImageFolder(datadir+'/train', transform=transform_train)
            train_ds = torch.utils.data.Subset(train_ds, dataidxs)
    
    # 包装为IndexedDataset，返回(image, label, index)
    indexed_train_ds = IndexedDataset(train_ds)
    train_dl = data.DataLoader(dataset=indexed_train_ds, batch_size=train_bs, drop_last=True, shuffle=True, num_workers=4)
    test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, drop_last=True, shuffle=False, num_workers=4)
    return train_dl, test_dl, train_ds, test_ds

#-------Origin dataloader--------
def get_proxy_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=None, noise_type=None, noise_rate=0):
#-------Origin dataloader--------
    if dataset == 'cifar10':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: F.pad(
                Variable(x.unsqueeze(0), requires_grad=False),
                (4, 4, 4, 4), mode='reflect').data.squeeze()),
            transforms.ToPILImage(),
            transforms.ColorJitter(),
            transforms.RandomCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]], std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
        ])
        train_ds = Cifar10FL(datadir, dataidxs=dataidxs, train=True, transform=transform_train, noise_type=noise_type, noise_rate=noise_rate)
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]], std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
        ])
        test_ds = Cifar10FL(datadir, train=False, transform=transform_test)
    if dataset =='cifar100':
        transform_train = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343], 
                                std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        ])
        train_ds = Cifar100FL(datadir, dataidxs=dataidxs, train=True, transform=transform_train, noise_type=noise_type, noise_rate=noise_rate)
        transform_test = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343], 
                                std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        ])
        test_ds = Cifar100FL(datadir, train=False, transform=transform_test)
    if dataset == 'tinyimagenet':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        if dataidxs is None:
            train_ds = datasets.ImageFolder(datadir+'/train', transform=transform_train)
        else:
            train_ds = datasets.ImageFolder(datadir+'/train', transform=transform_train)
            train_ds = torch.utils.data.Subset(train_ds, dataidxs)
    train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, drop_last=True, shuffle=False)
    test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, drop_last=True, shuffle=False)
    return train_dl, test_dl, train_ds, test_ds

def get_public_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=None):
    if dataset =='cifar100':
        transform_train = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343], 
                                std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        ])
        train_ds = Cifar100FL(datadir, dataidxs=dataidxs, train=True, transform=transform_train)
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343], 
                                std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        ])
        test_ds = Cifar100FL(datadir, train=False, transform=transform_test)
    train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, drop_last=True, shuffle=True,num_workers=4)
    test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, drop_last=True, shuffle=False,num_workers=4)
    return train_dl, test_dl, train_ds, test_ds

if __name__ =='__main__':
    logger = init_logs()
    public_data_indexs = generate_proxy_data_indexs(dataset='cifar100',datadir='./cifar_100',size=5000)
    train_dl, test_dl, train_ds, test_ds = get_dataloader(dataset='cifar100',datadir='./cifar_100',train_bs=256,test_bs=512,dataidxs=public_data_indexs)
    print(len(train_ds))
    # loss_list = [[1,2,3,4,5],[2,3,4,5,6]]
    # loss_name = 'test'
    # draw_epoch_loss(loss_list,loss_name,savepath='./sda.png')