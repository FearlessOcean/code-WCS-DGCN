import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

"""
Module: DGCN (Directed Graph Convolutional Network)
Implementation for Fault Diagnosis and Classification.

数学原理说明:
传统的 GCN 邻接矩阵 A 是对称的（无向图）。
在有向图中，A != A.T。本实现采用双向聚合策略：
1. In-degree Aggregation:  H_in  = σ(D_in^-1 * A * H * W_in)   -- 捕捉前驱节点影响
2. Out-degree Aggregation: H_out = σ(D_out^-1 * A.T * H * W_out) -- 捕捉后继节点反馈
3. Fusion: H_next = ReLU(H_in + H_out + Bias)
"""

class DGCNLayer(nn.Module):
    """
    针对有向图定制的卷积层 (Directed Graph Convolutional Layer)
    
    Attributes:
        in_channels (int): 输入特征维度 (Input feature dimension)
        out_channels (int): 输出特征维度 (Output feature dimension)
        adj_in (Tensor): 经过入度标准化的邻接矩阵 (Row-normalized Adjacency)
        adj_out (Tensor): 经过出度标准化的邻接矩阵 (Column-normalized Adjacency)
    """
    def __init__(self, in_channels, out_channels, adj_weighted):
        super(DGCNLayer, self).__init__()
        
        # 内部处理：将输入的加权邻接矩阵转为 PyTorch FloatTensor
        adj = torch.FloatTensor(adj_weighted)
        
        # --- 1. 邻接矩阵预处理 (Graph Preprocessing) ---
        # 目的：消除节点度数差异带来的量级影响，保证数值稳定性
        
        # 计算入度矩阵 (In-degree): 每一列的和代表指向该节点的权重总和
        d_in = torch.sum(adj, dim=0)
        d_in_inv = torch.pow(d_in + 1e-9, -1) # 1e-9 用于防止分母为0
        # 得到入度标准化矩阵 A_in = A * D_in^-1
        adj_in_norm = adj * d_in_inv.unsqueeze(0)
        
        # 计算出度矩阵 (Out-degree): 每一行的和代表该节点发出的权重总和
        d_out = torch.sum(adj, dim=1)
        d_out_inv = torch.pow(d_out + 1e-9, -1)
        # 得到出度标准化矩阵 A_out = A.T * D_out^-1
        adj_out_norm = adj.t() * d_out_inv.unsqueeze(0)
        
        # 使用 register_buffer 存储邻接矩阵，使其成为模型状态的一部分但不可训练
        # 这样做在 model.to(device) 时，邻接矩阵会自动随之移动到 GPU 或 CPU
        self.register_buffer('adj_in', adj_in_norm)
        self.register_buffer('adj_out', adj_out_norm)
        
        # --- 2. 可学习参数初始化 (Trainable Parameters) ---
        # 为入度和出度分别定义独立的线性变换权重
        self.weight_in = nn.Parameter(torch.empty(in_channels, out_channels))
        self.weight_out = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
        # 使用 Xavier 初始化，有利于深层网络的梯度流动
        nn.init.xavier_uniform_(self.weight_in)
        nn.init.xavier_uniform_(self.weight_out)
        
    def forward(self, x):
        """
        前向传播计算
        
        Args:
            x (Tensor): 输入特征, 形状为 [Batch_Size, Num_Nodes, In_Channels]
            
        Returns:
            Tensor: 卷积后的特征, 形状为 [Batch_Size, Num_Nodes, Out_Channels]
        """
        # 1. 计算入度方向的特征聚合: Z_in = (A_in * X) * W_in
        # torch.matmul 负责图结构的聚合，后面的 @ 负责特征维度的线性变换
        out_in = torch.matmul(self.adj_in, x) @ self.weight_in
        
        # 2. 计算出度方向的特征聚合: Z_out = (A_out * X) * W_out
        out_out = torch.matmul(self.adj_out, x) @ self.weight_out
        
        # 3. 双向特征融合并施加非线性激活函数
        # 加法融合体现了对系统流向的全面建模
        return torch.relu(out_in + out_out + self.bias)

class DGCNModel(nn.Module):
    """
    完整的 DGCN 故障诊断深度学习模型
    
    架构设计:
    - 2层 DGCN 层用于捕捉图结构的局部和二阶拓扑特征
    - 全连接分类层用于最终的故障等级判断
    """
    def __init__(self, num_nodes, feature_dim, hidden_dim, num_classes, adj_weighted, dropout_rate=0.3):
        super(DGCNModel, self).__init__()
        
        # 图卷积部分：提取空间拓扑特征
        self.conv1 = DGCNLayer(feature_dim, hidden_dim, adj_weighted)
        self.conv2 = DGCNLayer(hidden_dim, hidden_dim, adj_weighted)
        
        # 分类器部分：将提取到的高维图特征转化为类别概率
        # 这里的输入维度为：节点数 * 隐藏层维度 (Flatten 操作)
        self.classifier = nn.Sequential(
            nn.Linear(num_nodes * hidden_dim, 128),
            nn.BatchNorm1d(128),  # 加入批归一化，加速收敛并提高模型稳定性
            nn.ReLU(),
            nn.Dropout(p=dropout_rate), # 随机丢弃部分神经元，增强模型的泛化能力
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        """
        Args:
            x (Tensor): [Batch, Nodes, Features]
        """
        # 第一层卷积提取基础空间特征
        x = self.conv1(x)
        
        # 第二层卷积捕捉更深层的关联性
        x = self.conv2(x)
        
        # 将 [Batch, Nodes, Hidden] 的多维特征展平为 [Batch, Nodes * Hidden]
        # 这一步是为了接入全连接层
        x = x.view(x.size(0), -1)
        
        # 最终输出各故障类别的得分 (Logits)
        return self.classifier(x)

# --------------------------------------------------------------------------
# 单元测试 (Unit Test)
# --------------------------------------------------------------------------
if __name__ == "__main__":
    # 模拟 32 个节点的系统
    N, F, C = 32, 1, 5
    dummy_adj = np.random.rand(N, N) # 模拟随机带权重的拓扑图
    
    # 检查 GPU 是否可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 初始化模型
    model = DGCNModel(N, F, 128, C, dummy_adj).to(device)
    
    # 模拟一批输入数据 (Batch Size = 8)
    sample_input = torch.randn(8, N, F).to(device)
    
    # 打印模型结构
    print("--- DGCN Model Architecture ---")
    print(model)
    
    # 执行前向预测
    output = model(sample_input)
    print(f"\nInput Shape: {sample_input.shape}")
    print(f"Output Shape: {output.shape} (Expected: [8, 5])")
    print("\nModel validation successful.")
