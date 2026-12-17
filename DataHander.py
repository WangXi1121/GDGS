import numpy as np
from torch.utils.data import DataLoader
import torch.utils.data as data
import scipy.sparse as sp
from param import args
import  pickle
import torch, dgl

class DataHandler:
    def __init__(self):
        # 根据命令行参数指定的数据集名称（args.dataset）设置对应的数据路径
        predir = ''
        if args.dataset == 'yelp':
            predir = './datasets/yelp/'
            self.datapath = predir + 'dataset.pkl'
        elif args.dataset == 'ciao':
            predir = './datasets/ciao/'
            self.datapath = predir + 'dataset.pkl'
        elif args.dataset == 'epinions':
            predir = './datasets/epinions/'
            self.datapath = predir + 'dataset.pkl'
        self.predir = predir

    def loadOneFile(self,data_path):
        # 加载数据集
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        return data

    def LoadData(self):
        # 加载整个数据集，返回的是一个包含训练、测试等信息的字典
        self.dataset = self.loadOneFile(self.datapath)
        trnMat = self.dataset['train']
        tstMat = self.dataset['test']
        valMat = self.dataset['val']
        # 封装dataset对象
        trainset = TrainData(trnMat)
        testset = TestData(tstMat, trnMat)
        valset = TestData(valMat, trnMat)
        # 获取用户和物品数量并赋值
        self.n_user, self.n_item = self.dataset['userCount'], self.dataset['itemCount']
        args.user, args.item = self.n_user, self.n_item
        # 构建训练、测试、验证数据集的数据加载器对象
        self.trainloader = DataLoader(
            dataset=trainset,
            batch_size=args.batch_size,
            shuffle=True,
        )
        self.valloader = DataLoader(
            dataset=valset,
            batch_size=args.test_batch_size,
            shuffle=False,
        )
        self.testloader = DataLoader(
            dataset=testset,
            batch_size=args.test_batch_size,
            shuffle=False,
        )
        # 使用dgl从稀疏矩阵构建  社交图
        self.uu_graph = dgl.from_scipy(self.dataset['trust'])
        # 获取用户-物品交互矩阵（CSR格式），用于构建  二分图
        self.uimat = self.dataset['train'].tocsr()
        # 调用 makeBiAdj 方法构建用户-物品二分图
        self.ui_graph = self.makeBiAdj(self.uimat, self.n_user, self.n_item)
        self.ui_graph = dgl.add_self_loop(self.ui_graph)
        self.uu_graph = dgl.add_self_loop(self.uu_graph)

        # 新增：构建基于共同交互物品的社交图 uu_co_graph
        self.refined_social_graph()

    def makeBiAdj(self, mat, n_user, n_item):
        # 创建两个 零 矩阵：a 为用户-用户矩阵，b 为物品-物品矩阵
        a = sp.csr_matrix((n_user, n_user))
        b = sp.csr_matrix((n_item, n_item))
        # sp.hstack，sp.vstack分别表示水平堆叠和垂直堆叠
        # mat上左角是用户-用户形状的全零矩阵，上右角是用户-物品矩阵，下左角是物品-用户矩阵（即用户-物品矩阵的转置），下右角是物品-物品形状的全零矩阵。
        mat = sp.vstack([sp.hstack([a, mat]), sp.hstack([mat.transpose(), b])]) # [m+n,m+n]
        mat = (mat != 0) * 1.0  #原始矩阵中的非零元素表示用户与物品之间存在交互，
        mat = mat.tocoo()   #转换为 COO 格式以便后续构建图结构
        edge_src,edge_dst = mat.nonzero()   # 获取非零元素的行和列索引
        # 创建一个 DGL 图对象，idtype 为 torch.int32，num_nodes 为 m+n
        ui_graph = dgl.graph(data=(edge_src, edge_dst),
                            idtype=torch.int32,
                             num_nodes=mat.shape[0]
                             )
        return ui_graph  #确实只是用户物品交互图。

    def refined_social_graph(self):
        # 获取数据并确保是CSR格式（支持高效行索引）
        social_adj = self.dataset['trust'].tocsr()  # 强制转换为CSR格式
        uimat = self.uimat

        # 计算共现矩阵（保持CSR格式）
        co_occurrence = (uimat @ uimat.T).tocsr()
        co_occurrence.setdiag(0)

        # 构建精炼图（CSR格式的逐元素乘法）
        refined_adj = social_adj.multiply(co_occurrence > 0)
        refined_adj.eliminate_zeros()

        # 检测孤立用户（使用CSR格式的快速行求和）
        refined_degrees = refined_adj.sum(axis=1).A1
        social_degrees = social_adj.sum(axis=1).A1
        isolated_users = np.where((refined_degrees == 0) & (social_degrees > 0))[0]

        if len(isolated_users) > 0:
            # CSR格式支持行切片索引
            isolated_rows = social_adj[isolated_users]  #

            # 提取非零元素的坐标和数据
            rows = np.repeat(isolated_users, isolated_rows.getnnz(axis=1))  # 复制次数=该用户的原始好友数量
            cols = isolated_rows.indices    # 直接提取CSR格式矩阵中所有非零元素的列索引
            data = np.ones_like(cols)   #全1数组

            # 构建恢复矩阵restore_adj，仅包含用户 isolte_users 的社交关系。合并到refined_adj中
            restore_adj = sp.csr_matrix((data, (rows, cols)), shape=social_adj.shape)
            refined_adj = refined_adj + restore_adj

        # 转换为DGL图
        self.uu_refined = dgl.from_scipy(refined_adj.tocoo())  # DGL需要COO格式
        self.uu_refined = dgl.add_self_loop(self.uu_refined)

class TrainData(data.Dataset):
    def __init__(self, coomat):
        # 从稀疏矩阵中提取所有非零元素的行索引（用户ID）和列索引（物品ID）
        self.rows = coomat.row
        self.cols = coomat.col
        # 将稀疏矩阵转换为字典形式 {key: (user, item),  value: 1}，便于快速查找是否存在某个交互
        self.dokmat = coomat.todok()
        # 初始化一个与正样本数量相同的数组，用来保存为每个正样本采样的负样本物品
        self.negs = np.zeros( len(self.rows) ).astype(np.int32)

    def negSampling(self):
        # 负采样函数：为每一个正样本生成一个未交互过的负样本物品
        for i in range(len(self.rows)):
            u = self.rows[i]
            while True:
                # 随机生成一个物品 ID 作为候选负样本
                iNeg = np.random.randint(args.item) # args.item来自DataHandler里
                if (u, iNeg) not in self.dokmat:    # 如果该用户 u 没有和这个物品 iNeg 发生过交互，则选中它作为负样本
                    break
            self.negs[i] = iNeg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        # 获取单个样本：返回用户ID、正样本物品ID、负样本物品ID
        return self.rows[idx], self.cols[idx], self.negs[idx]

class TestData(data.Dataset):
    def __init__(self, coomat, trnMat):
        # 将 训练集 用户-物品交互矩阵转换为 CSR 格式，并二值化为 0/1 矩阵（表示是否交互过）,不等于0的位置为1，即有交互的位置为1
        self.csrmat = (trnMat.tocsr() != 0) * 1.0

        # 初始化测试集中每个用户的正样本位置列表，也是测试集用户ID列表
        tstLocs = [None] * coomat.shape[0]
        # 用于记录所有有测试样本的用户ID
        tstUsrs = set()
        # 遍历测试集中的每一条交互记录（即稀疏矩阵中的非零元素）
        for i in range(len(coomat.data)):
            row = coomat.row[i] # 用户id
            col = coomat.col[i] # 物品id，也是位置
            # 如果该用户还没有初始化正样本列表，则创建一个空列表
            if tstLocs[row] is None:
                tstLocs[row] = list()
            # 将当前物品加入该用户的正样本列表中，将该用户加入测试用户集合中
            tstLocs[row].append(col)
            tstUsrs.add(row)
        # 将测试用户集合转换为 NumPy 数组，便于后续索引访问
        tstUsrs = np.array(list(tstUsrs))
        self.tstUsrs = tstUsrs   # 所有测试用户ID列表
        self.tstLocs = tstLocs   # 每个用户对应的测试正样本物品位置列表，两重列表

    def __len__(self):
        return len(self.tstUsrs)

    def __getitem__(self, idx):
        # 获取指定索引处的用户ID
        usr = self.tstUsrs[idx]

        # 获取该用户在 训练集 中交互过的所有物品的历史（转换为一维数组）
        mask_vec = np.reshape(self.csrmat[usr].toarray(), [-1])

        # 返回用户ID和其历史交互物品的掩码向量（用于后续评估时排除已交互物品）
        return usr, mask_vec


