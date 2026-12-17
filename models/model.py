import dgl, torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn.pytorch import GraphConv
import math
import torch.nn.init as init

class UUGCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats, bias=False, activation=None):
        # 用户-用户图卷积层
        super(UUGCNLayer, self).__init__()
        self._in_feats = in_feats
        self._out_feats = out_feats

        # 使用 DGL 提供的 GraphConv 实现图卷积操作
        self.gc = GraphConv(in_feats, out_feats, norm='both', weight=True, bias=bias)
        self._activation = activation

    def forward(self, graph, u_f):
        with graph.local_scope():
            h = self.gc(graph, u_f)  # GraphConv 自动进行线性变换 + 图聚合
            if self._activation is not None:
                h = self._activation(h)
            return h

class GCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats, bias=False, activation=None):
        """
        用户-物品图卷积层，使用 GraphConv 内置权重，不再手动定义 u_w / v_w
        """
        super(GCNLayer, self).__init__()
        self._in_feats = in_feats
        self._out_feats = out_feats

        # 使用 DGL 的 GraphConv 进行图卷积操作，并启用内置权重
        self.gc = GraphConv(in_feats, out_feats, norm='both', weight=True, bias=bias)
        self._activation = activation

    def forward(self, graph, u_f, v_f):
        with graph.local_scope():
            # 将用户和物品特征拼接为完整节点特征
            node_f = torch.cat([u_f, v_f], dim=0)
            h = self.gc(graph, node_f)  # 自动进行线性变换 + 图聚合
            if self._activation is not None:
                h = self._activation(h)
            return h

class GCNModel(nn.Module):
    def __init__(self, args, n_user, n_item):
        super(GCNModel, self).__init__()
        self.n_user = n_user
        self.n_item = n_item
        self.n_hid = args.n_hid # 隐藏层维度
        self.n_layers = args.n_layers   # 交互图的图卷积层数
        self.s_layers = args.s_layers   # 社交图的图卷积层数
        self.embedding_dict = self.init_weight(n_user, n_item, self.n_hid)  # 初始化用户和物品的嵌入向量
        self.act = nn.LeakyReLU(0.5, inplace=True)  # LeakyReLU 激活函数，斜率 0.5
        self.layers = nn.ModuleList()   # 存放用户-物品图的多层 GCN 层
        self.uu_Layers = nn.ModuleList()    # 存放用户-用户图的多层 UU-GCN 层

        # 构建用户-物品图的多层 GCN 网络
        for i in range(self.n_layers):
            self.layers.append(GCNLayer(self.n_hid, self.n_hid, bias=False, activation=self.act))
        # 构建用户-用户图的多层 UU-GCN 网络
        for i in range(self.s_layers):
            self.uu_Layers.append(UUGCNLayer(self.n_hid, self.n_hid, bias=False, activation=self.act))

    def init_weight(self, userNum, itemNum, hid_dim):
        # 初始化用户和物品的嵌入向量，维度是hid_dim，使用 Xavier 均匀分布初始化方法。
        initializer = nn.init.xavier_uniform_   # 初始化器

        embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(userNum, hid_dim))),
            'item_emb': nn.Parameter(initializer(torch.empty(itemNum, hid_dim))),
        })
        return embedding_dict

    def forward(self, uigraph, uugraph, isTrain=True):
        """
        前向传播函数，用于图神经网络的消息传递与节点表示学习。
        参数:
            uigraph: 用户-物品交互图（DGLGraph 对象）
            uugraph: 用户-用户社交图（DGLGraph 对象）
        返回:
            ui_embeddings: 经过用户-物品图多层传播后的最终用户+物品嵌入
            uu_embeddings: 经过用户-用户图多层传播后的最终用户嵌入
        """
        # uigraph = dgl.add_self_loop(uigraph)
        # uugraph = dgl.add_self_loop(uugraph)
        # 初始化完整的节点嵌入：将用户嵌入和物品嵌入拼接在一起
        init_embedding = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], dim=0)
        init_user_embedding = self.embedding_dict['user_emb']
        all_embeddings = [init_embedding]           # 存储每一层用户-物品图传播后的完整嵌入
        all_uu_embeddings = [init_user_embedding]   # 存储每一层用户-用户图传播后的用户嵌入

        # 用户-物品
        embeddings = init_embedding
        for layer in self.layers:
            # 将当前嵌入拆分为用户部分和物品部分，传入 GCNLayer 进行传播
            embeddings = layer(uigraph, embeddings[:self.n_user], embeddings[self.n_user:])
            norm_embeddings = F.normalize(embeddings, p=2, dim=1)   # L2 归一化嵌入向量，防止梯度爆炸并提升泛化能力
            all_embeddings.append(norm_embeddings)
        ui_embeddings = sum(all_embeddings) # 所有层的输出进行累加（类似残差连接或集成），得到最终的用户+物品嵌入

        # 用户-用户
        embeddings = init_user_embedding
        for layer in self.uu_Layers:
            embeddings = layer(uugraph, embeddings)
            norm_embeddings = F.normalize(embeddings, p=2, dim=1)
            all_uu_embeddings.append(norm_embeddings)
        uu_embeddings = sum(all_uu_embeddings)
        # 返回最终的用户+物品嵌入 和 用户嵌入，供后续推荐任务使用
        return ui_embeddings, uu_embeddings


class ResidualBlock(nn.Module):
    """改进的残差块：使用自适应特征融合和预激活结构"""
    def __init__(self, in_dim, out_dim, time_dim, cond_dim):
        super().__init__()
        # 特征变换分支（预激活结构）
        self.norm1 = nn.LayerNorm(in_dim)
        self.linear1 = nn.Linear(in_dim, out_dim)

        # 动态门控融合机制（时间+条件）
        self.fusion_gate = nn.Sequential(
            nn.Linear(time_dim + cond_dim, out_dim),
            nn.Sigmoid()
        )

        # 第二层变换
        self.norm2 = nn.LayerNorm(out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)

        # 残差连接处理
        self.shortcut = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)

        # 自适应缩放因子
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, time_emb, cond_emb):
        # 预激活结构
        residual = self.shortcut(x)
        # 第一层变换
        h = self.linear1(F.gelu(self.norm1(x)))

        # 融合时间+条件信息
        fusion_input = torch.cat([time_emb, cond_emb], dim=-1)
        gate = self.fusion_gate(fusion_input)
        h = h * (1 + gate)  # 门控增强

        # 第二层变换
        h = self.linear2(F.gelu(self.norm2(h)))

        # 自适应残差连接
        return residual + self.scale * h

class OptimizedDDNet(nn.Module):
    """增强的扩散去噪网络：U-Net架构+多级特征融合"""

    def __init__(self, in_dims, out_dims, emb_size, cond_dim=64):
        super(OptimizedDDNet, self).__init__()
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.time_emb_dim = emb_size
        self.cond_dim = cond_dim

        # 时间嵌入处理
        self.time_embed = nn.Sequential(
            nn.Linear(self.time_emb_dim, 2 * self.time_emb_dim),
            nn.SiLU(),
            nn.Linear(2 * self.time_emb_dim, self.time_emb_dim),
        )
        # 条件嵌入增强
        self.condition_enhancer = nn.Sequential(
            nn.Linear(cond_dim, 2 * cond_dim),
            nn.SiLU(),
            nn.Linear(2 * cond_dim, cond_dim),
        )
        # 编码器堆叠
        self.encoder = nn.ModuleList()
        for i in range(len(in_dims) - 1):
            self.encoder.append(ResidualBlock(
                in_dims[i], in_dims[i + 1],
                self.time_emb_dim, cond_dim
            ))

        # 瓶颈转换层
        self.bottleneck = ResidualBlock(
            in_dims[-1], out_dims[0],
            self.time_emb_dim, cond_dim
        )

        # 解码器堆叠（带跳跃连接）
        self.decoder = nn.ModuleList()
        for i in range(len(out_dims) - 1):
        # 输入维度 = 当前特征 + 对应编码器特征
            in_dim = out_dims[i] + in_dims[-(i + 2)]
            self.decoder.append(ResidualBlock(
                in_dim, out_dims[i + 1],
                self.time_emb_dim, cond_dim
            ))

        # 输出适配层
        self.final_proj = nn.Linear(out_dims[-1], out_dims[-1])
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, timesteps, cond):
        # 时间嵌入处理
        time_emb = timestep_embedding(timesteps, self.time_emb_dim)
        time_emb = self.time_embed(time_emb)
        # 条件嵌入增强
        cond = self.condition_enhancer(cond)

        # 编码器路径（保存中间特征）
        encoder_features = [x]
        h = x
        for i, block in enumerate(self.encoder):
            h = block(h, time_emb, cond)
            encoder_features.append(h)

        # 瓶颈层
        h = self.bottleneck(h, time_emb, cond)

        # 解码器路径（融合编码器特征）
        for i, block in enumerate(self.decoder):
            # 跳跃连接：融合当前解码特征与对应编码特征
            skip_feature = encoder_features[-(i + 2)]  # 对称位置特征
            h = torch.cat([h, skip_feature], dim=-1)
            h = block(h, time_emb, cond)

        # 最终输出适配
        return self.final_proj(h)

def timestep_embedding(timesteps, dim, max_period=10000):
    # 我们将分别用 cos 和 sin 各表示一半维度
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(timesteps.device)  #一个线性序列，=[1.0000, 0.3162, 0.1000, 0.0316, 0.0100, 0.0032, 0.0010, 0.0003]
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2: # 如果 dim 是奇数，则在最后补一个 0，使最终维度等于 dim
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding