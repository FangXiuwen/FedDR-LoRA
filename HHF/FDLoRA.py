import os
import csv
import os.path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import sys

sys.path.append("..")
from Dataset.utils import init_logs, partition_data, get_dataloader, get_indexed_dataloader, generate_proxy_data_indexs, mkdirs, \
    get_proxy_dataloader
from Network.Models_Def.lora_fxw import LoRA_ViT_timm
import torch.nn.functional as F
import torch.optim as optim
from random import sample
import torch.nn as nn
import numpy as np
from numpy import *
import random
import copy
import torch
import torch.backends.cudnn
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter

import torchvision.models as models

from numpy.linalg import svd
from scipy.stats import entropy
import timm
from collections import OrderedDict
from torch.nn.utils import parameters_to_vector, vector_to_parameters

# GPU显存占位器
class GPUMemoryReserver:
    """GPU显存占位器 - 用于在测试阶段保留显存"""
    def __init__(self, device):
        self.device = device
        self.placeholder = None
    
    def reserve(self, size_mb):
        """
        预留指定大小的显存
        Args:
            size_mb: 要预留的显存大小(MB)
        """
        if self.placeholder is not None:
            self.release()
        
        # 计算需要分配的元素数量（float32每个元素4字节）
        num_elements = int(size_mb * 1024 * 1024 / 4)
        self.placeholder = torch.empty(num_elements, dtype=torch.float32, device=self.device)
        actual_mb = self.placeholder.element_size() * self.placeholder.numel() / (1024**2)
        print(f"Reserved {actual_mb:.2f} MB GPU memory as placeholder")
        return self.placeholder
    
    def release(self):
        """释放占位的显存"""
        if self.placeholder is not None:
            del self.placeholder
            self.placeholder = None
            torch.cuda.empty_cache()
            print("Released reserved GPU memory")
    
    def __del__(self):
        self.release()

# 20clients
'''
Global Parameters
'''
Seed = 0
TrainBatchSize = 128
TestBatchSize = 256
Pretrain_Epoch = 40
CommunicationEpoch = 40
Pariticpant_Params = {
    'loss_funnction': 'CE',
    'optimizer_name': 'SGD',
    'learning_rate': 0.01  # vit0.001 lora0.01
}
"""Noise Setting"""
Noise_type = 'symmetric'  # ['pairflip','symmetric',None]
Noise_rate = 0.4
"""Heterogeneous Model Setting"""
# Nets_Name_List = ['ResNet10','ResNet10','ResNet10','ResNet10','ResNet10',
#                   'ResNet12','ResNet12','ResNet12','ResNet12','ResNet12',
#                   'ShuffleNet','ShuffleNet','ShuffleNet','ShuffleNet','ShuffleNet',
#                   'Mobilenetv2','Mobilenetv2','Mobilenetv2','Mobilenetv2','Mobilenetv2']
# Nets_Name_List = ['ResNet10','ResNet12','ShuffleNet','Mobilenetv2']
# N_Participants = len(Nets_Name_List)
N_Participants = 10
"""Homogeneous Model Setting"""
# Nets_Name_List = ['ResNet12','ResNet12','ResNet12','ResNet12']
"""Private Dataset Setting"""
Private_Dataset_Name = 'cifar100'  # ['cifar10']
Private_Dataset_Dir = '../Dataset/cifar_100'
Private_Output_Channel = 100
Data_Partition = 'noniid'  # ['iid', 'noniid']
Noniid_Dirichlet_Beta = 0.5
"""Training method"""
Training_Method = 'lora_fedavg_childtuning_try1'  # ['lora_altfedavg', 'ftt_fedavg', 'lora_fedavg', 'adapter_fedavg', 'bitfit_fedavg']
"""Model Save Setting"""
Model_Save_Dir = '../Model_Storage/' + Private_Dataset_Name + '_' + Data_Partition + str(
    Noniid_Dirichlet_Beta) + '_' + str(Noise_type) + str(Noise_rate) + '/' + Training_Method
"""Hyperparameters"""
EmaAlpha = 0.8 #0.8
# Stage3 GCE超参数
SoftLabelTemp = 1.0
softlabel_conf = 0.5
GceQ = 0.9  # GCE损失的q参数（建议0.5-0.7）
Lambda_NegLearn = {'pairflip': 0.01, 'symmetric': 0.3}[Noise_type]  # 负学习损失权重（控制远离噪声分支的强度）
Neg_Learn_Temp = 0.9
# 负学习损失类型选择: 'top1' or 'kl'
Neg_Learn_Type = 'kl'  # 'top1': top-1抑制; 'kl': 负KL散度(推荐) 

pretrain_model_dir = '/data/fxw_data/Test/'+Noise_type+str(Noise_rate)+'/'

def evaluate_network(network, dataloader, logger, branch="clean"):
    network.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for batch_data in dataloader:
            # 兼容两种格式：(images, labels) 或 (images, labels, indices)
            if len(batch_data) == 3:
                images, labels, _ = batch_data
            else:
                images, labels = batch_data
            images = images.to(device)
            labels = labels.to(device)
            outputs = network(images, branch=branch)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        acc = 100 * correct / total
        logger.info('Test Accuracy of the model on the test images: {} %'.format(acc))
    return acc

def update_model_via_private_data_stage2_origin(device, network, private_dataloader, loss_function, optimizer_method, learning_rate, logger):
    """
    Stage2 训练函数（原始版本，不含正交正则化）
    """
    if loss_function == 'CE':
        criterion = nn.CrossEntropyLoss()
    criterion.to(device)
    
    
    # 为clean分支创建优化器（包含linear_a, linear_b, head2）
    clean_params = []
    for blk in network.lora_vit.blocks:
        clean_params.append({'params': blk.attn.qkv.linear_a_q.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_a_v.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_b_q.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_b_v.parameters()})
    clean_params.append({'params': network.head2.parameters()})
    
    # 为noisy分支创建优化器（包含noisy_linea_b, head1）
    noisy_params = []
    for blk in network.lora_vit.blocks:
        noisy_params.append({'params': blk.attn.qkv.noisy_linea_b_q.parameters()})
        noisy_params.append({'params': blk.attn.qkv.noisy_linea_b_v.parameters()})
    noisy_params.append({'params': network.head1.parameters()})
    
    if optimizer_method == 'Adam':
        optimizer_clean = optim.Adam(clean_params, lr=learning_rate)
        optimizer_noisy = optim.Adam(noisy_params, lr=learning_rate)
    elif optimizer_method == 'SGD':
        optimizer_clean = optim.SGD(clean_params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
        optimizer_noisy = optim.SGD(noisy_params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_method}")

    participant_local_loss_batch_list = []
    total_clean_samples = 0  # 统计干净样本总数
    
    for batch_idx, (images, labels) in enumerate(private_dataloader):
        images = images.to(device)
        labels = labels.to(device)
    
        # 使用clean分支和noisy分支分别计算loss
        with torch.no_grad(): 
            clean_outputs = network(images, branch="clean")
            clean_loss_all = F.cross_entropy(clean_outputs, labels, reduction='none')
            noisy_outputs = network(images, branch="noisy")
            noisy_loss_all = F.cross_entropy(noisy_outputs, labels, reduction='none')
    
        del clean_outputs, noisy_outputs
        torch.cuda.empty_cache()  

        # 根据loss大小创建mask
        clean_mask = noisy_loss_all >= clean_loss_all
        noisy_mask = clean_loss_all > noisy_loss_all
        
        # 累计干净样本数量
        total_clean_samples += clean_mask.sum().item()
    
        total_loss = 0.0
        
        # 训练clean分支
        if clean_mask.any():
            optimizer_clean.zero_grad()
            clean_outputs_selected = network(images[clean_mask], branch="clean")
            clean_loss = F.cross_entropy(clean_outputs_selected, labels[clean_mask])
            clean_loss.backward()
            optimizer_clean.step()
            total_loss += clean_loss.item()
            del clean_outputs_selected, clean_loss

        # 训练noisy分支（使用独立的优化器）
        if noisy_mask.any():
            optimizer_noisy.zero_grad()
            noisy_outputs_selected = network(images[noisy_mask], branch="noisy")
            noisy_loss = F.cross_entropy(noisy_outputs_selected, labels[noisy_mask])
            noisy_loss.backward()
            optimizer_noisy.step()
            total_loss += noisy_loss.item()
            del noisy_outputs_selected, noisy_loss
        
        participant_local_loss_batch_list.append(total_loss)
    
        del clean_loss_all, noisy_loss_all, clean_mask, noisy_mask
        torch.cuda.empty_cache() 
    
        logger.info('Private Train : [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
            batch_idx * len(images), len(private_dataloader.dataset),
            100. * batch_idx / len(private_dataloader), total_loss))
    
    return network, participant_local_loss_batch_list, total_clean_samples


def update_model_via_private_data_stage2(device, network, private_dataloader, loss_function, optimizer_method, learning_rate, logger, temperature=1.0, p_clean_history=None, ema_alpha=0.1):
    """
    Stage2 训练函数（基于概率的样本分配版本）
    
    Args:
        private_dataloader: 数据加载器，应该使用IndexedDataset包装以返回(image, label, index)
        temperature: 温度参数，控制概率分布的平滑程度（默认1.0）
                    - temperature > 1: 概率分布更平滑，更多样本会被同时考虑
                    - temperature < 1: 概率分布更尖锐，更倾向于选择loss小的分支
        p_clean_history: 历史p_clean值字典，用于融合历史信息
                        通过样本的真实索引进行对应
        ema_alpha: EMA的alpha参数，控制当前值的权重（默认0.95）
                   - p_clean_new = alpha * p_clean_current + (1-alpha) * p_clean_history
                   - alpha越大，越重视当前epoch的预测
                   - alpha越小，越重视历史累积的预测
    """
    if loss_function == 'CE':
        criterion = nn.CrossEntropyLoss()
    criterion.to(device)
    
    
    # 为clean分支创建优化器（包含linear_a, linear_b, head2）
    clean_params = []
    for blk in network.lora_vit.blocks:
        clean_params.append({'params': blk.attn.qkv.linear_a_q.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_a_v.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_b_q.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_b_v.parameters()})
    clean_params.append({'params': network.head2.parameters()})
    
    # 为noisy分支创建优化器（包含noisy_linea_b, head1）
    noisy_params = []
    for blk in network.lora_vit.blocks:
        noisy_params.append({'params': blk.attn.qkv.noisy_linea_b_q.parameters()})
        noisy_params.append({'params': blk.attn.qkv.noisy_linea_b_v.parameters()})
    noisy_params.append({'params': network.head1.parameters()})
    
    if optimizer_method == 'Adam':
        optimizer_clean = optim.Adam(clean_params, lr=learning_rate)
        optimizer_noisy = optim.Adam(noisy_params, lr=learning_rate)
    elif optimizer_method == 'SGD':
        optimizer_clean = optim.SGD(clean_params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
        optimizer_noisy = optim.SGD(noisy_params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_method}")

    participant_local_loss_batch_list = []
    total_clean_samples = 0  # 统计干净样本总数
    
    # 初始化历史p_clean tensor（如果是第一次调用）
    if p_clean_history is None:
        dataset_size = len(private_dataloader.dataset)
        p_clean_history = {
            'values': torch.zeros(dataset_size, device=device),  # 存储p_clean值
            'initialized': torch.zeros(dataset_size, dtype=torch.bool, device=device)  # 标记是否已初始化
        }
    
    for batch_idx, batch_data in enumerate(private_dataloader):
        # 解包数据：(images, labels, indices) 如果是IndexedDataset，否则 (images, labels)
        if len(batch_data) == 3:
            images, labels, sample_indices = batch_data
            sample_indices = sample_indices.to(device)
        else:
            images, labels = batch_data
            # 如果没有索引，回退到旧的假设（但这不应该发生在stage2）
            batch_size = images.size(0)
            sample_indices = torch.arange(batch_idx * batch_size, batch_idx * batch_size + batch_size, device=device)
        
        images = images.to(device)
        labels = labels.to(device)
    
        # 使用clean分支和noisy分支分别计算loss
        with torch.no_grad(): 
            clean_outputs = network(images, branch="clean")
            clean_loss_all = F.cross_entropy(clean_outputs, labels, reduction='none')
            noisy_outputs = network(images, branch="noisy")
            noisy_loss_all = F.cross_entropy(noisy_outputs, labels, reduction='none')
    
        del clean_outputs, noisy_outputs
        torch.cuda.empty_cache()  

        # 基于概率创建mask
        # 计算每个样本属于clean分支的概率
        with torch.no_grad():
            # 方法1：线性归一化（容易产生极端值）
            # p_clean_current = noisy_loss_all / (clean_loss_all + noisy_loss_all)
            
            # 方法2：基于loss差值 + sigmoid + temperature（更平滑）
            # loss差值越大，说明分支间差异越明显；temperature控制平滑度
            loss_diff = noisy_loss_all - clean_loss_all  # clean分支更好 → 正值 → p_clean > 0.5
            p_clean_current = torch.sigmoid(loss_diff / temperature)  # 使用temperature平滑
            
            # 使用真实的样本索引（而不是假设的batch位置）
            batch_indices = sample_indices
            
            # 获取历史p_clean值和初始化标记
            p_clean_hist = p_clean_history['values'][batch_indices]
            is_initialized = p_clean_history['initialized'][batch_indices]
            
            # 向量化EMA更新：
            # - 第一次见到的样本：直接使用当前值
            # - 已见过的样本：EMA融合 p_new = alpha * p_current + (1-alpha) * p_history
            p_clean_fused = torch.where(
                is_initialized,
                ema_alpha * p_clean_current + (1 - ema_alpha) * p_clean_hist,  # 已见过：EMA融合
                p_clean_current  # 第一次见：直接用当前值，不引入任何先验
            )
            
            # 向量化更新历史记录
            p_clean_history['values'][batch_indices] = p_clean_fused.detach()
            p_clean_history['initialized'][batch_indices] = True  # 标记为已初始化
            
            # 基于融合后的概率阈值判断（等价于原始的 noisy_loss >= clean_loss）
            clean_mask = p_clean_fused >= 0.5
            noisy_mask = ~clean_mask
        
        # 累计干净样本数量
        total_clean_samples += clean_mask.sum().item()
    
        total_loss = 0.0
        
        # 训练clean分支
        if clean_mask.any():
            optimizer_clean.zero_grad()
            clean_outputs_selected = network(images[clean_mask], branch="clean")
            clean_loss = F.cross_entropy(clean_outputs_selected, labels[clean_mask])
            clean_loss.backward()
            optimizer_clean.step()
            total_loss += clean_loss.item()
            del clean_outputs_selected, clean_loss

        # 训练noisy分支（使用独立的优化器）
        if noisy_mask.any():
            optimizer_noisy.zero_grad()
            noisy_outputs_selected = network(images[noisy_mask], branch="noisy")
            noisy_loss = F.cross_entropy(noisy_outputs_selected, labels[noisy_mask])
            noisy_loss.backward()
            optimizer_noisy.step()
            total_loss += noisy_loss.item()
            del noisy_outputs_selected, noisy_loss
        
        participant_local_loss_batch_list.append(total_loss)
    
        del clean_loss_all, noisy_loss_all, clean_mask, noisy_mask
        torch.cuda.empty_cache() 
    
        logger.info('Private Train : [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
            batch_idx * len(images), len(private_dataloader.dataset),
            100. * batch_idx / len(private_dataloader), total_loss))
    
    return network, participant_local_loss_batch_list, total_clean_samples, p_clean_history

def generalized_cross_entropy(pred, soft_labels, q=0.7):
    """
    Generalized Cross Entropy (GCE) 损失函数
    
    GCE公式: L_GCE = (1 - (p * y)^q) / q
    其中 p 是预测概率分布，y 是目标标签分布
    
    Args:
        pred: 模型预测的logits [batch_size, num_classes]
        soft_labels: 软标签分布 [batch_size, num_classes]
        q: GCE参数，控制损失的鲁棒性 (0 < q <= 1)
           - q → 0: 接近MAE，对噪声最鲁棒
           - q = 1: 退化为标准CE
           - 推荐 q = 0.7 用于PLL
    
    Returns:
        loss: GCE损失值
    """
    # 将logits转换为概率
    pred_probs = F.softmax(pred, dim=1)  # [batch_size, num_classes]
    
    # 计算 p * y 的和（每个样本在目标类别上的预测概率）
    pred_on_target = (pred_probs * soft_labels).sum(dim=1)  # [batch_size]
    
    # 防止数值问题，添加小的epsilon
    pred_on_target = torch.clamp(pred_on_target, min=1e-7, max=1.0)
    
    # 计算 GCE 损失: (1 - pred^q) / q
    if q == 0:
        # 当q=0时，极限情况为 -log(pred)，等价于MAE
        loss = -torch.log(pred_on_target)
    else:
        loss = (1.0 - torch.pow(pred_on_target, q)) / q
    
    return loss.mean()

def negative_learning_loss(clean_logits, noisy_logits, temperature=1.0):
    """
    负学习损失 (Negative Learning Loss / Non-Target Suppression)
    
    核心思想：
    找出噪声模型最确信的那个"错误类别"，强迫干净模型在该类别上的预测概率越低越好。
    通过学习"什么是错的"来增强模型的鲁棒性。
    Loss = -log(1 - P_clean(noise_top1))
    
    Args:
        clean_logits: 干净分支的logits [batch_size, num_classes]
        noisy_logits: 噪声分支的logits [batch_size, num_classes]
        temperature: 温度参数，控制softmax的平滑程度（默认1.0）
    
    Returns:
        neg_learn_loss: 负学习损失值
    """
    # 1. 这一步很重要：噪声模型只是提供参照，必须切断梯度！
    # 否则优化器可能会修改噪声模型的参数来迎合损失函数
    with torch.no_grad():
        noisy_probs = F.softmax(noisy_logits / temperature, dim=1)
        # 找到噪声模型预测概率最高的那个类别（把它当做最大的"坑"）
        noise_top1_labels = torch.argmax(noisy_probs, dim=1)  # [batch_size]

    # 2. 计算干净模型的概率分布
    clean_probs = F.softmax(clean_logits / temperature, dim=1)

    # 3. 提取干净模型在这些"坑"位置的预测概率
    # gather 需要 index 维度匹配，所以要 view(-1, 1)
    # [batch_size, 1]
    clean_prob_at_noise_label = clean_probs.gather(1, noise_top1_labels.view(-1, 1))
    
    # 4. 计算损失
    # 我们希望 clean_prob_at_noise_label 越小越好
    # 即 (1 - prob) 越大越好
    # 即 -log(1 - prob) 越小越好
    # 最小值是 0 (当 prob=0 时)，最大值是无穷 (当 prob=1 时)
    
    epsilon = 1e-7  # 防止 log(0)
    loss = -torch.log(1.0 - clean_prob_at_noise_label + epsilon)
    
    return loss.mean()

def negative_kl_divergence_loss(clean_logits, noisy_logits, temperature=1.0):
    """
    负KL散度损失 (Negative KL Divergence Loss)
    
    核心思想：
    最大化 Clean 分支和 Noisy 分支的预测分布差异，让 Clean 模型学会"远离错误"。
    Loss = -KL(Clean || Noisy) = -Σ P_clean(i) * log(P_clean(i) / P_noisy(i))
    最小化该损失 = 最大化KL散度 = 拉大两个分布的距离
    
    理论基础：
    - KL散度是信息论中衡量两个分布差异的标准方法
    - 负KL散度在对比学习、知识反蒸馏中广泛应用
    - 利用完整的分布信息（所有100个类别），而不只是top-1
    - 温度参数控制分布的平滑程度和差异的度量尺度
    
    优势：
    1. 理论基础扎实：基于信息论的KL散度
    2. 充分利用信息：考虑完整的概率分布，而非单个类别
    3. 梯度质量好：在整个分布空间提供有意义的梯度
    4. 文献支持多：在对比学习、多样性正则化中广泛使用
    
    Args:
        clean_logits: 干净分支的logits [batch_size, num_classes]
        noisy_logits: 噪声分支的logits [batch_size, num_classes]
        temperature: 温度参数（默认1.0）
                    - temperature > 1: 更关注分布的整体差异（更平滑）
                    - temperature = 1: 标准设置
                    - temperature < 1: 更关注高概率区域的差异（更尖锐）
    
    Returns:
        neg_kl_loss: 负KL散度损失值
    """
    # epsilon floor: 防止概率为 0 时 log(0) = -inf，同时重新归一化保持概率和为 1
    eps = 1e-6

    # 1. 计算noisy分支的概率分布（作为"错误"的参考，不需要梯度）
    with torch.no_grad():
        noisy_probs = F.softmax(noisy_logits / temperature, dim=1)
        # floor smoothing: 将概率 clip 到 [eps, 1]，然后重新归一化
        noisy_probs = noisy_probs.clamp(min=eps)
        noisy_probs = noisy_probs / noisy_probs.sum(dim=1, keepdim=True)

    # 2. 计算clean分支的概率分布（需要梯度，用于优化）
    clean_probs = F.softmax(clean_logits / temperature, dim=1)
    # clean_probs 同样做 floor smoothing（保证 log(clean) 也不爆）
    clean_probs = clean_probs.clamp(min=eps)
    clean_probs = clean_probs / clean_probs.sum(dim=1, keepdim=True)

    # 3. 计算 KL(Clean || Noisy)
    # KL散度公式：KL(P||Q) = Σ P(i) * log(P(i) / Q(i))
    # PyTorch的kl_div函数：kl_div(log(Q), P) = Σ P * (log(P) - log(Q))
    kl_divergence = F.kl_div(
        noisy_probs.log(),      # log(Q)，已经过 floor smoothing，不会出现 -inf
        clean_probs,            # P，需要梯度
        reduction='batchmean',
        log_target=False
    )

    # 4. 返回负KL散度
    # 最小化 -KL = 最大化 KL = 拉大两个分布的差异
    # 梯度方向：鼓励 clean 在 noisy 高概率的地方降低概率，低概率的地方提高概率
    return -kl_divergence

def weighted_negative_learning_loss(clean_logits, noisy_logits, temperature=1.0):
    """
    软加权负学习损失 (Soft Weighted Negative Learning)
    
    目的：让 Clean Model 通过"负样本学习"远离 Noisy Model 的错误预测分布。
    机制：利用 Noisy Model 的 Soft Labels 作为权重，按比例抑制 Clean Model 的对应类别。
    核心：学习"什么是错的"（负学习）而不是"模仿什么"（蒸馏）。
    """
    
    # 1. 获取噪声模型的“错误分布信息”
    # detach() 非常重要！我们只想优化干净模型，不想改变噪声模型。
    with torch.no_grad():
        # 这里可以使用较低的温度（如 0.5）来让噪声分布更尖锐，
        # 这样能更集中火力攻击那些高概率的错误。
        noisy_probs = F.softmax(noisy_logits / temperature, dim=1)
        # noisy_probs 形状: [batch, classes]，每一行和为1
    
    # 2. 获取干净模型的预测分布
    clean_probs = F.softmax(clean_logits / temperature, dim=1)
    
    # 3. 计算“抑制损失”的核心
    # 目标：最小化 P_clean -> 最大化 (1 - P_clean) -> 最小化 -log(1 - P_clean)
    # 含义：对于任何一个类别 k，这个 loss 越小，说明 clean model 预测该类的概率越接近 0
    epsilon = 1e-7
    suppression_loss = -torch.log(1.0 - clean_probs + epsilon)
    
    # 4. 融合信息（加权）
    # 如果 Noisy Model 认为某类概率很高 (p大)，我们就给那个类的抑制损失很大的权重。
    # 如果 Noisy Model 认为某类概率很低 (p小)，我们就几乎不抑制它。
    # 这一步利用了噪声模型的【所有输出信息】。
    weighted_loss = noisy_probs * suppression_loss
    
    # 5. 求和与平均
    # sum(dim=1): 把该样本所有类别的抑制效果加起来
    # mean(): 对 batch 内所有样本取平均
    return weighted_loss.sum(dim=1).mean()

def generate_logit_adjusted_soft_labels(device, teacher_model, private_dataloader, p_clean_history, logger, temperature=1.0):
    """
    使用干净分支生成软标签（带温度缩放）
    
    核心思想：
    使用 Teacher 模型的干净分支预测作为软标签，通过温度参数控制概率分布的平滑程度。
    
    操作步骤：
    1. 获取干净模型的 Logits: Z_clean
    2. 应用温度缩放的 Softmax: P = softmax(Z_clean / T)
    3. 使用 P 作为软标签
    
    Args:
        device: 训练设备
        teacher_model: Teacher 模型（包含 clean 和 noisy 两个分支）
        private_dataloader: 数据加载器
        p_clean_history: 历史 p_clean 值（用于区分干净/噪声样本）
        logger: 日志记录器
        temperature: 温度参数（默认 1.0），控制 softmax 的平滑程度
                    - temperature = 1.0: 标准 softmax
                    - temperature > 1.0: 更平滑的概率分布（更均匀）
                    - temperature < 1.0: 更尖锐的概率分布（更集中）
    
    Returns:
        soft_labels_dict: 软标签字典 {sample_index: soft_label_tensor}
    """
    logger.info(f"Stage3: Generating soft labels from clean branch (temperature={temperature})...")
    
    # 占用18000MB显存，防止被其他进程占用
    logger.info("Reserving 18000 MB GPU memory for soft label generation...")
    memory_reserver = GPUMemoryReserver(device)
    memory_reserver.reserve(18000)
    
    # ✅ 创建专门的 dataloader：drop_last=False 确保遍历所有样本
    import torch.utils.data as data
    dataloader_full = data.DataLoader(
        dataset=private_dataloader.dataset,
        batch_size=private_dataloader.batch_size,
        drop_last=False,  # 关键：不丢弃任何样本
        shuffle=False,    # 不需要 shuffle，因为只是推理
        num_workers=4
    )
    
    dataset_size = len(dataloader_full.dataset)
    num_classes = teacher_model.head2.out_features
    
    soft_labels_dict = {}
    num_noisy = 0
    num_clean = 0
    
    teacher_model.eval()
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(dataloader_full):
            if len(batch_data) == 3:
                images, labels, sample_indices = batch_data
                sample_indices = sample_indices.to(device)
            else:
                images, labels = batch_data
                batch_size = images.size(0)
                sample_indices = torch.arange(batch_idx * batch_size, batch_idx * batch_size + batch_size, device=device)
            
            images = images.to(device)
            labels = labels.to(device)
            
            batch_indices = sample_indices
            p_clean_fused = p_clean_history['values'][batch_indices]
            is_initialized = p_clean_history['initialized'][batch_indices]
            
            valid_mask = is_initialized
            clean_mask = valid_mask & (p_clean_fused >= softlabel_conf)
            noisy_mask = valid_mask & (p_clean_fused < softlabel_conf)
            
            if noisy_mask.any():
                noisy_images = images[noisy_mask]
                noisy_indices = batch_indices[noisy_mask]
                
                # ========== 干净分支软标签生成（带温度缩放） ==========
                # Step 1: 获取干净分支的 Logits (Z_clean)
                z_clean = teacher_model(noisy_images, branch="clean")  # [batch, num_classes]
                
                # Step 2: 应用温度缩放的 Softmax 得到概率分布
                # temperature > 1: 更平滑的分布；temperature < 1: 更尖锐的分布
                p_final = F.softmax(z_clean / temperature, dim=1)  # [batch, num_classes]
                
                # Step 3: 将概率分布作为软标签存储
                for i, idx in enumerate(noisy_indices):
                    soft_labels_dict[idx.item()] = p_final[i].clone()
                
                num_noisy += noisy_mask.sum().item()
            
            num_clean += clean_mask.sum().item()
    
    logger.info(f"Generated soft labels from clean branch for {num_noisy} noisy samples (clean samples: {num_clean})")
    
    # 释放占用的显存
    logger.info("Releasing reserved GPU memory after soft label generation...")
    memory_reserver.release()
    
    return soft_labels_dict

def update_model_via_private_data_stage3(device, network, private_dataloader, loss_function, optimizer_method, learning_rate, logger, p_clean_history=None, soft_labels_dict=None):
    """
    Stage3 训练函数（PLL思想 + 负学习）
    
    核心思想：
    1. 干净样本 (p_clean >= softlabel_conf)：使用原始标签 + GCE损失训练
    2. 噪声样本 (p_clean < softlabel_conf)：
       - 使用Teacher模型预先生成的软标签（固定，不可学习）
       - 使用 GCE (Generalized Cross Entropy) 损失函数训练
       - 添加负学习损失：让干净分支通过"学习什么是错的"来远离噪声分支的预测
    
    损失函数：
        L_total = L_gce(所有样本) + lambda * L_neg_learn(噪声样本)
        - L_gce: 所有样本的广义交叉熵损失（干净样本用one-hot，噪声样本用软标签）
        - L_neg_learn: 噪声样本的负学习损失（干净分支远离噪声分支）
        - lambda: 负学习损失的权重系数
    
    Args:
        device: 训练设备
        network: 网络模型
        private_dataloader: 数据加载器
        loss_function: 损失函数类型
        optimizer_method: 优化器类型
        learning_rate: 学习率
        logger: 日志记录器
        p_clean_history: 历史p_clean值（用于区分干净/噪声样本）
        soft_labels_dict: 软标签字典 {sample_index: soft_label_tensor}
    """
    if loss_function == 'CE':
        criterion = nn.CrossEntropyLoss()
    criterion.to(device)
    
    # 确保必要参数存在
    if p_clean_history is None:
        raise ValueError("p_clean_history must be provided for stage3")
    if soft_labels_dict is None:
        raise ValueError("soft_labels_dict must be provided for stage3 (use generate_top2_soft_labels to initialize)")
    
    # 只训练clean分支（linear_a, linear_b, head2）
    clean_params = []
    for blk in network.lora_vit.blocks:
        clean_params.append({'params': blk.attn.qkv.linear_a_q.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_a_v.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_b_q.parameters()})
        clean_params.append({'params': blk.attn.qkv.linear_b_v.parameters()})
    clean_params.append({'params': network.head2.parameters()})
    
    if optimizer_method == 'Adam':
        optimizer_clean = optim.Adam(clean_params, lr=learning_rate)
    elif optimizer_method == 'SGD':
        optimizer_clean = optim.SGD(clean_params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_method}")
    
    # ============ 训练循环 ============
    network.train()
    participant_local_loss_batch_list = []
    total_gce_loss = 0.0
    total_neg_learn_loss = 0.0
    num_batches = 0
    
    for batch_idx, batch_data in enumerate(private_dataloader):
        # 解包数据：(images, labels, indices)
        if len(batch_data) == 3:
            images, labels, sample_indices = batch_data
            sample_indices = sample_indices.to(device)
        else:
            images, labels = batch_data
            batch_size = images.size(0)
            sample_indices = torch.arange(batch_idx * batch_size, batch_idx * batch_size + batch_size, device=device)
        
        images = images.to(device)
        labels = labels.to(device)
        batch_indices = sample_indices
        
        # 前向传播：获取 Clean 分支的 logits
        logits_clean = network(images, branch="clean")
        
        # ====== 为所有样本准备软标签（GCE需要） ======
        num_classes = logits_clean.size(1)
        all_soft_labels = []
        noisy_mask = torch.zeros(len(batch_indices), dtype=torch.bool, device=device)
        
        for i, idx in enumerate(batch_indices):
            idx_key = idx.item()
            
            if idx_key in soft_labels_dict:
                # 在字典中：使用预先生成的软标签（噪声样本）
                soft_label = soft_labels_dict[idx_key]
                noisy_mask[i] = True
            else:
                # 不在字典中：使用原始标签的one-hot编码（干净样本）
                soft_label = torch.zeros(num_classes, device=device)
                soft_label[labels[i]] = 1.0
            
            all_soft_labels.append(soft_label)
        
        # 堆叠成batch tensor
        soft_labels_batch = torch.stack(all_soft_labels, dim=0)  # [batch_size, num_classes]
        
        # ====== 对所有样本使用GCE损失 ======
        loss_gce = generalized_cross_entropy(logits_clean, soft_labels_batch, q=GceQ)
        
        # ====== 对噪声样本添加负学习损失 ======
        loss_neg_learn_value = 0.0  # 用于记录数值
        if noisy_mask.any() and Lambda_NegLearn > 0:
            # 只对噪声样本计算负学习损失
            noisy_images = images[noisy_mask]
            noisy_logits_clean = logits_clean[noisy_mask]
            
            # 获取噪声分支的预测（不需要梯度，只作为"远离"的目标）
            with torch.no_grad():
                noisy_logits_noisy = network(noisy_images, branch="noisy")
            
            # 根据配置选择负学习损失类型
            if Neg_Learn_Type == 'top1':
                # 方法1: Top-1抑制（原始方法）
                loss_neg_learn_tensor = negative_learning_loss(
                    noisy_logits_clean, 
                    noisy_logits_noisy, 
                    temperature=Neg_Learn_Temp
                )
            elif Neg_Learn_Type == 'kl':
                # 方法2: 负KL散度（推荐，利用完整分布信息）
                loss_neg_learn_tensor = negative_kl_divergence_loss(
                    noisy_logits_clean, 
                    noisy_logits_noisy, 
                    temperature=Neg_Learn_Temp
                )
            else:
                raise ValueError(f"Unknown Neg_Learn_Type: {Neg_Learn_Type}. Must be 'top1' or 'kl'.")
            
            loss_neg_learn_value = loss_neg_learn_tensor.item()
            # 累计统计
            total_neg_learn_loss += loss_neg_learn_value
            
            # ====== 总损失 ======
            total_loss = loss_gce + Lambda_NegLearn * loss_neg_learn_tensor
        else:
            # 没有噪声样本或者不使用负学习，只用GCE损失
            total_loss = loss_gce
        
        # 反向传播
        optimizer_clean.zero_grad()
        total_loss.backward()
        optimizer_clean.step()
        
        # 记录损失（先保存值再删除tensor）
        total_loss_value = total_loss.item()
        loss_gce_value = loss_gce.item()
        participant_local_loss_batch_list.append(total_loss_value)
        total_gce_loss += loss_gce_value
        num_batches += 1
        
        # 清理显存
        del logits_clean, soft_labels_batch, loss_gce, total_loss
        torch.cuda.empty_cache()
        
        logger.info('Stage3 PLL+GCE+NegLearn: [{}/{} ({:.0f}%)]\tTotal Loss: {:.6f} (GCE: {:.6f}, NegLearn: {:.6f})'.format(
            batch_idx * len(images), len(private_dataloader.dataset),
            100. * batch_idx / len(private_dataloader), 
            total_loss_value, 
            loss_gce_value,
            loss_neg_learn_value))
    
    # 输出epoch统计信息
    avg_gce = total_gce_loss / num_batches
    avg_neg_learn = total_neg_learn_loss / num_batches if Lambda_NegLearn > 0 else 0.0
    logger.info(f'Stage3 Epoch Summary - Avg GCE Loss: {avg_gce:.6f}, Avg NegLearn Loss: {avg_neg_learn:.6f}')
    
    return network, participant_local_loss_batch_list


def update_model_via_private_data_stage1(device, network, private_dataloader, loss_function, optimizer_method, learning_rate, logger, forget_rate):
    if loss_function == 'CE':
        criterion = nn.CrossEntropyLoss()
    criterion.to(device)
    if optimizer_method == 'Adam':
        optimizer = optim.Adam(network.parameters(), lr=learning_rate)
    elif optimizer_method == 'SGD':
        optimizer = optim.SGD(network.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_method}")

    participant_local_loss_batch_list = []

    for batch_idx, (images, labels) in enumerate(private_dataloader):
        images = images.to(device)
        labels = labels.to(device)

        outputs = network(images, branch="clean")

        with torch.no_grad():
            loss_global = F.cross_entropy(outputs, labels, reduction='none')
            ind_1_sorted = torch.argsort(loss_global.data)
            remember_rate = 1 - forget_rate
            num_remember = int(remember_rate * len(loss_global))
            ind_global_update = ind_1_sorted[:num_remember]
        
        loss = F.cross_entropy(outputs[ind_global_update], labels[ind_global_update])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        participant_local_loss_batch_list.append(loss.item())

        logger.info('Stage1 Private Train Clean Branch: [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
            batch_idx * len(images), len(private_dataloader.dataset),
            100. * batch_idx / len(private_dataloader), loss.item()))

    return network, participant_local_loss_batch_list

def train_noisy_branch(device, network, private_dataloader, optimizer_method, learning_rate, num_epochs, logger, forget_rate):
    """
    训练noisy分支的函数
    
    Args:
        device: 训练设备
        network: 神经网络模型
        train_dl: 训练数据加载器
        optimizer_method: 优化器类型 ('SGD' 或 'Adam')
        learning_rate: 学习率
        num_epochs: 训练轮数
        forget_rate: 遗忘率（选择loss最大的样本比例）
        logger: 日志记录器
    
    Returns:
        network: 训练后的网络
    """
    # 1. 冻结 linear_a 参数
    for blk in network.lora_vit.blocks:
        for p in blk.attn.qkv.linear_a_q.parameters():
            p.requires_grad = False
        for p in blk.attn.qkv.linear_a_v.parameters():
            p.requires_grad = False
    
    # 2. 创建noisy分支的参数列表
    noisy_params = []
    for blk in network.lora_vit.blocks:
        noisy_params.append({'params': blk.attn.qkv.noisy_linea_b_q.parameters()})
        noisy_params.append({'params': blk.attn.qkv.noisy_linea_b_v.parameters()})
    noisy_params.append({'params': network.head1.parameters()})
    
    # 3. 创建优化器
    if optimizer_method == 'Adam':
        optimizer_noisy = optim.Adam(noisy_params, lr=learning_rate)
    elif optimizer_method == 'SGD':
        optimizer_noisy = optim.SGD(noisy_params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_method}")
    
    # 4. 训练noisy分支
    for epoch in range(num_epochs):
        for batch_idx, (images, labels) in enumerate(private_dataloader):
            images = images.to(device)
            labels = labels.to(device)
            
            # 使用clean分支计算loss，选择loss最大的样本
            with torch.no_grad():
                global_outputs = network(images, branch="clean") 
                loss_global = F.cross_entropy(global_outputs, labels, reduction='none')
                ind_1_sorted = torch.argsort(loss_global, descending=True)
                remember_rate = 1 - forget_rate
                num_remember = int(remember_rate * len(loss_global))
                ind_global_update = ind_1_sorted[:num_remember].detach()
            
            # 使用noisy分支训练选定的样本
            outputs = network(images, branch="noisy")
            loss = F.cross_entropy(outputs[ind_global_update], labels[ind_global_update])
            
            optimizer_noisy.zero_grad()
            loss.backward() 
            optimizer_noisy.step()
            
            logger.info('Stage1 Private Train Noisy Branch: [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                batch_idx * len(images), len(private_dataloader.dataset),
                100. * batch_idx / len(private_dataloader), loss.item()))
    
    # 5. 解冻 linear_a 参数
    for blk in network.lora_vit.blocks:
        for p in blk.attn.qkv.linear_a_q.parameters():
            p.requires_grad = True
        for p in blk.attn.qkv.linear_a_v.parameters():
            p.requires_grad = True
    
    return network


if __name__ == '__main__':
    import torch

    logger = init_logs()
    logger.info("Random Seed and Server Config")
    seed = Seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device_ids = [0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    logger.info("Initialize Participants' Data idxs")
    _, net_dataidx_map = partition_data(dataset=Private_Dataset_Name, datadir=Private_Dataset_Dir,
                                        partition=Data_Partition,
                                        num_classes=Private_Output_Channel, num_users=N_Participants,
                                        dirichlet_beta=Noniid_Dirichlet_Beta)
    net_datanum_map = {}
    data_total_num = 0
    for key, value in net_dataidx_map.items():
        net_datanum_map[key] = len(value)
        data_total_num += len(value)
    logger.info(net_datanum_map)

    logger.info("Load Participants' Models")
    all_models = []
    for i in range(N_Participants):
        network = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            num_classes=Private_Output_Channel

        )
        if 'lora' in Training_Method:
            network = LoRA_ViT_timm(vit_model=network, r=4, alpha=4, num_classes=Private_Output_Channel)
        all_models.append(network)

    # network = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=Private_Output_Channel, pretrained_cfg_overlay=dict(file="../Network/Models_Def/vit_base_patch16_224.bin"))
    # if 'lora' in Training_Method:
    #     network = LoRA_ViT_timm(vit_model=network, r=4, alpha=4, num_classes=Private_Output_Channel)
    # elif 'adapter' in Training_Method:
    #     network = Adapter_ViT_timm(vit_model=network, reduction_factor=16, num_classes=Private_Output_Channel)
    # elif 'bitfit' in Training_Method:
    #     network = BitFit_ViT_timm(vit_model=network, num_classes=Private_Output_Channel)
    # for i in range(N_Participants):
    #     all_models.append(copy.deepcopy(network))
    averaged_weights = OrderedDict()
    for i in range(N_Participants):
        local_weights = all_models[i].state_dict()
        for key in all_models[0].state_dict().keys():
            if i == 0:
                averaged_weights[key] = net_datanum_map[i] / data_total_num * local_weights[key]
            else:
                averaged_weights[key] += net_datanum_map[i] / data_total_num * local_weights[key]
                
    for i in range(N_Participants):
        all_models[i].load_state_dict(averaged_weights)


    col_loss_list = []
    local_loss_list = []
    acc_list = []

    # 创建记录文件
    training_loss_file = os.path.join(Model_Save_Dir, 'training_loss.csv')
    test_accuracy_file = os.path.join(Model_Save_Dir, 'test_accuracy.csv')

    # 初始化记录列表
    epoch_training_losses = []  # 记录每个epoch的平均训练损失
    epoch_test_accuracies = []  # 记录每个epoch的平均测试精度
    para_sensitivity = []
    rate_schedule = np.ones(10) * 0.9
    rate_schedule[:10] = np.linspace(0, 0.9, 10)
 

   
    # 为每个participant初始化p_clean历史（用于stage2，初始化为None）
    participant_p_clean_history = {i: None for i in range(N_Participants)}
    # 为每个participant初始化软标签字典（用于stage3，初始化为None）
    participant_soft_labels_dict = {i: None for i in range(N_Participants)}
    
    # 分级检查预训练模型
    stage2_save_dir = pretrain_model_dir+'stage2'
    stage1_save_dir = pretrain_model_dir+'stage1'
    
    def check_pretrain_models(save_dir, num_participants):
        """检查指定目录下是否存在所有participant的预训练模型"""
        if not os.path.exists(save_dir) or not os.path.isdir(save_dir):
            logger.info(f'Directory {save_dir} does not exist')
            return False
        
        existing_files = os.listdir(save_dir)
        logger.info(f'Files in {save_dir}: {existing_files}')
        
        file_exists_list = []
        for i in range(num_participants):
            file_path = os.path.join(save_dir, f'pretrain_model_participant_{i}.pth')
            exists = os.path.exists(file_path)
            file_exists_list.append(exists)
        
        all_exist = all(file_exists_list)
        logger.info(f'All models exist in {save_dir}: {all_exist}')
        return all_exist
    
    # 1. 优先检查 stage2 模型
    logger.info('=' * 50)
    logger.info('Step 1: Checking for Stage2 pretrained models...')
    stage2_exists = check_pretrain_models(stage2_save_dir, N_Participants)
    
    if stage2_exists:
        # 加载 stage2 模型和 p_clean_history
        logger.info('Found Stage2 pretrained models, loading...')
        for participant_index in range(N_Participants):
            # 加载模型
            model_path = os.path.join(stage2_save_dir, f'pretrain_model_participant_{participant_index}.pth')
            all_models[participant_index].load_state_dict(torch.load(model_path))
            logger.info(f'Loaded Stage2 model for participant {participant_index}')
            
            # 加载 p_clean_history
            history_path = os.path.join(stage2_save_dir, f'p_clean_history_participant_{participant_index}.pth')
            if os.path.exists(history_path):
                participant_p_clean_history[participant_index] = torch.load(history_path)
                logger.info(f'Loaded p_clean_history for participant {participant_index}')
            else:
                logger.warning(f'p_clean_history not found for participant {participant_index}, will initialize as None')
        
        start_epoch = 20  # 从 epoch 20 开始（进入 stage3）
        logger.info('Will start training from epoch 20 (Stage3)')
    else:
        # 2. 检查 stage1 模型
        logger.info('=' * 50)
        logger.info('Step 2: Checking for Stage1 pretrained models...')
        stage1_exists = check_pretrain_models(stage1_save_dir, N_Participants)
        
        if stage1_exists:
            # 加载 stage1 模型
            logger.info('Found Stage1 pretrained models, loading...')
            for participant_index in range(N_Participants):
                model_path = os.path.join(stage1_save_dir, f'pretrain_model_participant_{participant_index}.pth')
                all_models[participant_index].load_state_dict(torch.load(model_path))
                logger.info(f'Loaded Stage1 model for participant {participant_index}')
            
            start_epoch = 10  # 从 epoch 10 开始（进入 stage2）
            logger.info('Will start training from epoch 10 (Stage2)')
        else:
            # 3. 从头开始训练
            logger.info('=' * 50)
            logger.info('No pretrained models found, will train from scratch (Stage1)')
            start_epoch = 0
    
    logger.info('=' * 50)
    
    # 初始化GPU显存占位器
    gpu_memory_reserver = GPUMemoryReserver(device)
    # 配置：训练需要15000MB，测试需要8000MB，所以测试时预留 15000-8000=7000MB
    RESERVED_MEMORY_MB = 7000  # 测试阶段要保留的显存大小

    for epoch_index in range(start_epoch, CommunicationEpoch):
        
        logger.info("The " + str(epoch_index) + " th Communication Epoch")

        '''
        Update Participants' Models via Private Data
        '''
        logger.info('Train Local Models')
        # 训练阶段：释放占位显存，确保有足够显存用于训练
        logger.info('Releasing reserved memory for training...')
        gpu_memory_reserver.release()
        
        local_loss_batch_list = []
        net_clean_num_map = {}  # 记录每个客户端的干净样本数量

        for participant_index in range(N_Participants):
            network = all_models[participant_index].to(device)

            private_dataidx = net_dataidx_map[participant_index]
            
            # Stage2 使用带索引的 DataLoader，Stage1 使用普通 DataLoader
            if epoch_index > 9:
                train_dl, _, train_ds, _ = get_indexed_dataloader(dataset=Private_Dataset_Name, datadir=Private_Dataset_Dir,
                                                          train_bs=TrainBatchSize, test_bs=TestBatchSize,
                                                          dataidxs=net_dataidx_map[participant_index],
                                                          noise_type=Noise_type, noise_rate=Noise_rate)
            else:
                train_dl, _, train_ds, _ = get_dataloader(dataset=Private_Dataset_Name, datadir=Private_Dataset_Dir,
                                                          train_bs=TrainBatchSize, test_bs=TestBatchSize,
                                                          dataidxs=net_dataidx_map[participant_index],
                                                          noise_type=Noise_type, noise_rate=Noise_rate)
            network.train()
            if epoch_index <= 9:
                # 没有预训练模型时，执行stage1训练
                #####################训练clean分支###############
                network, private_loss_batch_list = update_model_via_private_data_stage1(device=device, network=network,
                                                                             private_dataloader=train_dl,
                                                                             loss_function=Pariticpant_Params[
                                                                                 'loss_funnction'],
                                                                             optimizer_method=Pariticpant_Params[
                                                                                 'optimizer_name'],
                                                                             learning_rate=Pariticpant_Params[
                                                                                 'learning_rate'], logger=logger,forget_rate=rate_schedule[epoch_index])
                mean_private_loss_batch = mean(private_loss_batch_list)
                local_loss_batch_list.append(mean_private_loss_batch)
                ##############训练noisy分支#####################
                if epoch_index==9:
                    network = train_noisy_branch(
                        device=device,
                        network=network,
                        private_dataloader=train_dl,
                        optimizer_method=Pariticpant_Params['optimizer_name'],
                        learning_rate=Pariticpant_Params['learning_rate'],
                        num_epochs=10,
                        logger=logger,
                        forget_rate=0.9
                    )


            elif epoch_index > 9 and epoch_index <= 19:
                network, private_loss_batch_list, clean_sample_count, p_clean_history = update_model_via_private_data_stage2(
                    device=device, 
                    network=network,
                    private_dataloader=train_dl,
                    loss_function=Pariticpant_Params['loss_funnction'],
                    optimizer_method=Pariticpant_Params['optimizer_name'],
                    learning_rate=Pariticpant_Params['learning_rate'], 
                    logger=logger,
                    temperature=1.0,
                    p_clean_history=participant_p_clean_history[participant_index],
                    ema_alpha=EmaAlpha
                )
                # 更新该participant的历史记录
                participant_p_clean_history[participant_index] = p_clean_history
                
                mean_private_loss_batch = mean(private_loss_batch_list)
                local_loss_batch_list.append(mean_private_loss_batch)
                # 记录每个客户端的干净样本数量
                net_clean_num_map[participant_index] = clean_sample_count
                logger.info(f'Participant {participant_index} clean samples: {clean_sample_count}')
            
            elif epoch_index > 19:
                # 在第一个stage3 epoch（epoch_index == 20）时生成Top-2软标签
                if participant_soft_labels_dict[participant_index] is None:
                    logger.info(f'Generating Top-2 soft labels for participant {participant_index} (first Stage3 epoch)')
                    
                    # 直接使用当前模型作为Teacher（不需要deepcopy）
                    # 因为 generate_top2_soft_labels 内部有 torch.no_grad() 保护
                    participant_soft_labels_dict[participant_index] = generate_logit_adjusted_soft_labels(
                        device=device,
                        teacher_model=network,  # 直接使用 network
                        private_dataloader=train_dl,
                        p_clean_history=participant_p_clean_history[participant_index],
                        logger=logger,
                        temperature=SoftLabelTemp  # 温度参数，可调整（>1更平滑，<1更尖锐）
                    )
                
                # 使用新的Stage3训练函数（PLL + GCE）
                network, private_loss_batch_list = update_model_via_private_data_stage3(
                    device=device, 
                    network=network,
                    private_dataloader=train_dl,
                    loss_function=Pariticpant_Params['loss_funnction'],
                    optimizer_method=Pariticpant_Params['optimizer_name'],
                    learning_rate=Pariticpant_Params['learning_rate'], 
                    logger=logger,
                    p_clean_history=participant_p_clean_history[participant_index],
                    soft_labels_dict=participant_soft_labels_dict[participant_index]
                )
                
                mean_private_loss_batch = mean(private_loss_batch_list)
                local_loss_batch_list.append(mean_private_loss_batch)


        local_loss_list.append(local_loss_batch_list)

        # 计算并记录当前epoch的平均训练损失
        epoch_avg_loss = sum(local_loss_batch_list) / len(local_loss_batch_list)
        epoch_training_losses.append(epoch_avg_loss)
        logger.info(f'Epoch {epoch_index} average training loss: {epoch_avg_loss:.6f}')

        logger.info('Evaluate Models in the ' + str(epoch_index) + 'th Communication Epoch')
        # 测试阶段：预留显存防止被其他人占用
        logger.info(f'Reserving {RESERVED_MEMORY_MB} MB GPU memory for testing phase...')
        gpu_memory_reserver.reserve(RESERVED_MEMORY_MB)
        
        acc_epoch_list = []
        for participant_index in range(N_Participants):
            private_dataset_dir = Private_Dataset_Dir
            _, test_dl, _, _ = get_dataloader(dataset=Private_Dataset_Name, datadir=Private_Dataset_Dir,
                                              train_bs=TrainBatchSize, test_bs=TestBatchSize)
            network = all_models[participant_index].to(device)
            accuracy = evaluate_network(network=network, dataloader=test_dl, logger=logger)
            acc_epoch_list.append(accuracy)
        acc_list.append(acc_epoch_list)
        accuracy_avg = sum(acc_epoch_list) / N_Participants
        logger.info('Average Test Accuracy of the models on the test images: {} %'.format(accuracy_avg))

        # 记录当前epoch的平均测试精度
        epoch_test_accuracies.append(accuracy_avg)

        '''
        Model Aggregation (FedAvg)
        '''
        logger.info('Model Aggregation (FedAvg)')
        '''
        FedAvg
        '''
        # 计算干净样本和噪声样本总量（仅在stage2阶段有效，stage1使用数据量）
        if epoch_index > 9 and net_clean_num_map:
            clean_total_num = sum(list(net_clean_num_map.values()))
            # 计算每个客户端的 noisy 样本数量
            net_noisy_num_map = {i: net_datanum_map[i] - net_clean_num_map[i] for i in range(N_Participants)}
            noisy_total_num = sum(list(net_noisy_num_map.values()))
            logger.info(f'Clean samples per client: {net_clean_num_map}, Total: {clean_total_num}')
            logger.info(f'Noisy samples per client: {net_noisy_num_map}, Total: {noisy_total_num}')
        else:
            clean_total_num = 0
            noisy_total_num = 0
            net_noisy_num_map = {}

        averaged_weights = OrderedDict()
        for i in range(N_Participants):
            local_weights = all_models[i].state_dict()

            # 计算聚合权重：
            # - Stage2 (10 <= epoch <= 19): clean分支用clean样本比例，noisy分支用noisy样本比例
            # - Stage1 和 Stage3: 统一使用数据量比例
            if epoch_index > 9 and epoch_index <= 19 and clean_total_num > 0:
                # Stage2: 按 clean/noisy 样本数加权
                clean_agg_weight = net_clean_num_map[i] / clean_total_num
                noisy_agg_weight = net_noisy_num_map[i] / noisy_total_num if noisy_total_num > 0 else net_datanum_map[i] / data_total_num
            else:
                # Stage1 (epoch <= 9) 和 Stage3 (epoch > 19): 按数据量加权
                clean_agg_weight = net_datanum_map[i] / data_total_num
                noisy_agg_weight = net_datanum_map[i] / data_total_num
            
            if epoch_index <= 19:
                # Stage1 & Stage2: 聚合 clean 和 noisy 分支
                for key in all_models[0].state_dict().keys():
                    # clean 分支参数：使用 clean 样本比例
                    if "linear_b" in key:
                        if i == 0:
                            averaged_weights[key] = clean_agg_weight * local_weights[key]
                        else:
                            averaged_weights[key] += clean_agg_weight * local_weights[key]
                    elif "head2" in key:
                        if i == 0:
                            averaged_weights[key] = clean_agg_weight * local_weights[key]
                        else:
                            averaged_weights[key] += clean_agg_weight * local_weights[key]
                    # noisy 分支参数：使用 noisy 样本比例
                    elif "noisy_linea_b" in key:
                        if i == 0:
                            averaged_weights[key] = noisy_agg_weight * local_weights[key]
                        else:
                            averaged_weights[key] += noisy_agg_weight * local_weights[key]
                    elif "head1" in key:
                        if i == 0:
                            averaged_weights[key] = noisy_agg_weight * local_weights[key]
                        else:
                            averaged_weights[key] += noisy_agg_weight * local_weights[key]
            else:
                # Stage3: 只聚合 clean 分支，noisy 分支不聚合
                for key in all_models[0].state_dict().keys():
                    # clean 分支参数：使用数据量比例
                    if "linear_b" in key:
                        if i == 0:
                            averaged_weights[key] = clean_agg_weight * local_weights[key]
                        else:
                            averaged_weights[key] += clean_agg_weight * local_weights[key]
                    elif "head2" in key:
                        if i == 0:
                            averaged_weights[key] = clean_agg_weight * local_weights[key]
                        else:
                            averaged_weights[key] += clean_agg_weight * local_weights[key]
                    # noisy 分支不聚合，跳过

        for i in range(N_Participants):
          client_state = all_models[i].state_dict()
          if epoch_index <= 19:
              # Stage1 & Stage2: 聚合 clean 和 noisy 分支
              mixed_state = {
                    key: averaged_weights[key] if ("linear_b" in key or "head2" in key or "noisy_linea_b" in key or "head1" in key) else client_state[key]
                    for key in client_state
              }
          else:
              # Stage3: 只聚合 clean 分支，noisy 分支保持本地参数
              mixed_state = {
                    key: averaged_weights[key] if ("linear_b" in key or "head2" in key) else client_state[key]
                    for key in client_state
              }
          all_models[i].load_state_dict(mixed_state, strict=True)

        # 在 stage1 最后一个 epoch（聚合之后）保存预训练模型
        if epoch_index == 9:
            logger.info('Saving Stage1 pretrained models after aggregation (epoch 9)...')
            os.makedirs(stage1_save_dir, exist_ok=True)
            for participant_index in range(N_Participants):
                pretrain_model_path = os.path.join(stage1_save_dir, f'pretrain_model_participant_{participant_index}.pth')
                torch.save(all_models[participant_index].state_dict(), pretrain_model_path)
                logger.info(f'Saved Stage1 model for participant {participant_index} to {pretrain_model_path}')
        
        # 在 stage2 最后一个 epoch（聚合之后）保存预训练模型和p_clean_history
        if epoch_index == 19:
            logger.info('Saving Stage2 pretrained models and p_clean_history after aggregation (epoch 19)...')
            os.makedirs(stage2_save_dir, exist_ok=True)
            for participant_index in range(N_Participants):
                # 保存模型
                pretrain_model_path = os.path.join(stage2_save_dir, f'pretrain_model_participant_{participant_index}.pth')
                torch.save(all_models[participant_index].state_dict(), pretrain_model_path)
                logger.info(f'Saved Stage2 model for participant {participant_index} to {pretrain_model_path}')
                
                # 保存 p_clean_history
                if participant_p_clean_history[participant_index] is not None:
                    history_path = os.path.join(stage2_save_dir, f'p_clean_history_participant_{participant_index}.pth')
                    torch.save(participant_p_clean_history[participant_index], history_path)
                    logger.info(f'Saved p_clean_history for participant {participant_index} to {history_path}')

        """
        Evaluate Models in the final round
        """
        if epoch_index >=0:
            acc_epoch_list = []
            logger.info('Final Evaluate Models')
            # 最终测试阶段：同样预留显存
            logger.info(f'Reserving {RESERVED_MEMORY_MB} MB GPU memory for final testing phase...')
            gpu_memory_reserver.reserve(RESERVED_MEMORY_MB)
            
            for participant_index in range(N_Participants):  # 改成2 拿来测试 N_Participants
                _, test_dl, _, _ = get_dataloader(dataset=Private_Dataset_Name, datadir=Private_Dataset_Dir,
                                                  train_bs=TrainBatchSize, test_bs=TestBatchSize)
                network = all_models[participant_index].to(device)
                accuracy = evaluate_network(network=network, dataloader=test_dl, logger=logger)
                acc_epoch_list.append(accuracy)
            accuracy_avg = sum(acc_epoch_list) / N_Participants
            logger.info('Average Test Accuracy of the models on the test images: {} %'.format(accuracy_avg))

            logger.info('Save Models')
            mkdirs(Model_Save_Dir)
            for participant_index in range(N_Participants):
                network = all_models[participant_index].to(device)
                torch.save(network.state_dict(), Model_Save_Dir + '/' + 'model_' + str(participant_index) + '.ckpt')



        """
        保存训练记录
        """
        logger.info('Saving training records')
        mkdirs(Model_Save_Dir)

        # 保存训练损失记录
        with open(training_loss_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'Average Training Loss'])
            for epoch, loss in enumerate(epoch_training_losses):
                writer.writerow([epoch, loss])

        # 保存测试精度记录
        with open(test_accuracy_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'Average Test Accuracy'])
            for epoch, acc in enumerate(epoch_test_accuracies):
                writer.writerow([epoch, acc])

        logger.info(f'Training records saved to {Model_Save_Dir}')