import json
from datetime import datetime
import time
import numpy as np
import torch
import os
from param import args
from DataHander import DataHandler
from models.model import OptimizedDDNet, GCNModel
from utils import save_model, fix_random_seed_as
from tqdm import tqdm
from models.sde import VESDE
import logging
import sys
from torch_ema import ExponentialMovingAverage
import torch.nn.functional as F

flag= 1

def compute_bpr_loss(user_emb, pos_emb, neg_emb):
    # 计算 BPR 损失
    # 返回: bpr_loss (torch.Tensor): 标量损失值
    # 计算正负样本得分差
    pos_scores = torch.sum(user_emb * pos_emb, dim=-1)
    neg_scores = torch.sum(user_emb * neg_emb, dim=-1)
    bpr_loss = torch.nn.functional.softplus(neg_scores - pos_scores).mean() # 这直接计算了bprloss，把激活函数展开即可
    return bpr_loss

class Coach:
    def __init__(self, handler, args):

        self.args = args  # 保存全局参数配置
        self.device = torch.device('cuda' if self.args.cuda and torch.cuda.is_available() else 'cpu')
        self.handler = handler  # 保存数据处理器对象 handler
        # 从handler获取各项数据
        self.train_loader = self.handler.trainloader
        self.valloader = self.handler.valloader
        self.testloader = self.handler.testloader
        self.n_user, self.n_item = self.handler.n_user, self.handler.n_item

        self.uigraph = self.handler.ui_graph.to(self.device)
        self.uugraph = self.handler.uu_graph.to(self.device)
        self.uu_refined = self.handler.uu_refined.to(self.device)
        # 初始化 GCNModel（图卷积网络模型）并移动到设备
        self.GCNModel = GCNModel(self.args, self.n_user, self.n_item).to(self.device)

        ### 构建扩散模型部分 ###
        input_dims = [self.args.n_hid] + [128,256]  # [64，128,256]
        output_dims = [256,128] + [self.args.n_hid]  # [256,128，64]
        # 初始化 SDNet（扩散模型的去噪网络）并移动到设备
        self.SDNet = OptimizedDDNet(input_dims, output_dims, self.args.emb_size,self.args.n_hid).to(self.device)
        # 构建 DiffusionProcess 对象，定义扩散过程中的噪声调度等参数，并移动到设备
        self.vesde = VESDE(self.args.sigma_min, self.args.sigma_max, self.args.discretization_steps, self.device, self.args.snr,self.args.guidance_scale).to(self.device)
        #  EMA（指数移动平均）：用于平滑模型参数更新，提高生成质量
        self.ema = ExponentialMovingAverage(self.SDNet.parameters(), decay=self.args.ema_rate)
        # 设置两个优化器，学习率不同
        self.optimizer1 = torch.optim.Adam([
            {'params': self.GCNModel.parameters(), 'weight_decay': 0},
        ], lr=self.args.lr)
        self.optimizer2 = torch.optim.Adam([
            {'params': self.SDNet.parameters(), 'weight_decay': 0},
        ], lr=self.args.difflr)

        # 设置学习率调度器，每隔 args.decay_step 步按 gamma 缩放学习率
        self.scheduler1 = torch.optim.lr_scheduler.StepLR(
            self.optimizer1,
            step_size=self.args.decay_step,
            gamma=self.args.decay
        )
        self.scheduler2 = torch.optim.lr_scheduler.StepLR(
            self.optimizer2,
            step_size=10,
            gamma=self.args.decay
        )

        # 记录训练损失、验证集 recall 和 ndcg 指标
        self.train_loss = []
        self.his_recall = []
        self.his_ndcg = []
        # 记录每个 epoch 的平均损失，便于绘画分析
        self.sum_loss = []
        self.uue_losses = []
        self.reg_losses = []
        self.bpr_losses = []

    def get_neighbor_embeddings(self, batch_users, user_emb):
        """
        输入:
            batch_users: Tensor of shape (B,)
            user_emb: Tensor of shape (M, d)，所有用户的嵌入（已在 GPU 上）
        返回: neighbor_agg: Tensor of shape (B, d)，每个用户的邻居平均嵌入
        """
        g = self.uu_refined  # 使用共现社交图
        adj = g.adj()  # 保持稀疏格式，不转稠密
        # 提取当前 batch 用户的邻接行（稀疏矩阵）
        sub_adj = adj.index_select(0, batch_users)  # [B, M] 稀疏矩阵
        # 计算邻居聚合（稀疏矩阵乘法）
        neighbor_agg = sub_adj @ user_emb  # [B, d]
        # 计算度数（避免除零）
        degs = sub_adj.sum(dim=1).clamp(min=1).unsqueeze(-1)  # [B, 1]
        # 归一化
        neighbor_agg = neighbor_agg / degs  # [B, d]
        return neighbor_agg
    def train(self):
        # 配置日志记录（控制台 + 文件）
        log_format = '%(asctime)s %(message)s'
        # 配置日志记录器，输出到控制台
        logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S ')
        log_save = './History/' + args.dataset + '/'  # 日志文件保存路径
        log_file = args.save_name

        # 记录器实例
        logger = logging.getLogger()
        global flag
        if flag==1:
            fname = f'{log_file}.txt'
            # 添加 FileHandler，将日志同时写入本地文件
            fh = logging.FileHandler(os.path.join(log_save, fname))
            fh.setFormatter(logging.Formatter(log_format))
            logger.addHandler(fh)  # 将文件 handler 加入 logger
            flag = 0
        logger.info(self.args)
        logger.info('=======================')

        best_recall, best_ndcg, best_epoch, wait = 0, 0, 0, 0  # wait用于早停
        start_time = time.time()

        for self.epoch in range(1, args.epoch + 1):
            epoch_losses = self.train_one_epoch()  # 调用训练函数，返回损失值列表
            torch.cuda.empty_cache()  # 新增：清空废弃显存
            self.train_loss.append(epoch_losses)
            print('epoch {} done! elapsed {:.2f}.s, epoch_losses {}'.format(
                self.epoch, time.time() - start_time, epoch_losses
            ), flush=True)
            # 每隔 5 个 epoch 测试一次模型在验证集/测试集上的表现
            if self.epoch % 5 == 0:
                recall, ndcg = self.test(self.testloader)
                # 保存本次测试的平均 Recall 和 NDCG 历史记录
                self.his_recall.append(recall)
                self.his_ndcg.append(ndcg)
                cur_best = recall + ndcg > best_recall + best_ndcg
                if cur_best:
                    best_recall, best_ndcg, best_epoch = recall, ndcg, self.epoch
                    wait = 0
                else:
                    wait += 1
                # logger记录本次
                logger.info('+ epoch {} tested, elapsed {:.2f}s, Recall@{}: {:.4f}, NDCG@{}: {:.4f}, diff_lr:{:.6f}'.format(
                    self.epoch, time.time() - start_time, args.topk, recall, args.topk, ndcg, self.optimizer2.param_groups[0]["lr"]))
                # 如果设置了模型保存路径，并且当前模型为最优，则保存模型
                if args.model_dir and cur_best:
                    fname = os.path.join(args.model_dir, 'model.pth')
                    save_model(self.GCNModel, self.SDNet, fname, self.optimizer1, self.optimizer2)
            if wait >= args.patience:
                print(f'Early stop at epoch {self.epoch}, best epoch {best_epoch}')
                break
        # 如果启用了历史记录保存功能，将当前状态保存下来
        #self.saveHistory()
        logger.info(f'Best  Recall@{args.topk} {best_recall:.4f}, NDCG@{args.topk} {best_ndcg:.4f} \n')
        print(f'Best  Recall@{args.topk} {best_recall:.4f}, NDCG@{args.topk} {best_ndcg:.4f}', flush=True)
        #打印优化器的学习率
        return round(best_recall, 4), round(best_ndcg, 4)

    def train_one_epoch(self):
        self.SDNet.train()
        self.GCNModel.train()
        # 获取数据加载器并开始负采样
        dataloader = self.train_loader
        epoch_losses = [0] * 3
        dataloader.dataset.negSampling()
        tqdm_dataloader = tqdm(dataloader)
        since = time.time()

        for iteration, batch in enumerate(tqdm_dataloader):
            user_idx, pos_idx, neg_idx = batch
            user_idx = user_idx.long().cuda()
            pos_idx = pos_idx.long().cuda()
            neg_idx = neg_idx.long().cuda()
            #  前向传播：获取用户和物品嵌入表示.这里是所有的用户和物品
            uiEmbeds, uuEmbeds = self.GCNModel(self.uigraph, self.uugraph, True)
            uEmbeds = uiEmbeds[:self.n_user]  # 交互图的用户嵌入
            iEmbeds = uiEmbeds[self.n_user:]  # 交互图的物品嵌入
            # 获取当前 batch 的用户、正样本、负样本嵌入
            user = uEmbeds[user_idx]
            pos = iEmbeds[pos_idx]
            neg = iEmbeds[neg_idx]
            # 获取用户共同兴趣邻居的平均嵌入，实现随机丢弃条件
            neigh_agg = self.get_neighbor_embeddings(user_idx, uuEmbeds)
            batch_size = neigh_agg.shape[0]
            mask = np.random.rand(batch_size) < 0.2  # 生成10%概率的布尔掩码
            neigh_agg[torch.from_numpy(mask).to(neigh_agg.device)] = 0  # 应用掩码置零
            # 注意输入是社交图编码得到的，uu_terms字典，包括扩散损失，预测原始用户嵌入
            uuelbo = self.vesde.calculate_losses(self.SDNet, uuEmbeds[user_idx],neigh_agg).mean()

            user = user + uuEmbeds[user_idx]
            diffloss = uuelbo# 扩散损失项
            # 计算bpr损失
            bprLoss = compute_bpr_loss(user, pos, neg)
            regLoss = ((torch.norm(user) ** 2 + torch.norm(pos) ** 2 + torch.norm(neg) ** 2) * args.reg) /2/ args.batch_size  # 正则化 Loss：L2 正则化项，防止过拟合
            # 总损失 = 推荐损失 + 正则化损失 + 扩散损失
            loss = bprLoss + regLoss + args.y * diffloss
            losses = [bprLoss.item(), regLoss.item(), uuelbo.item()] # 包含4个损失

            # 反向传播与参数更新
            self.optimizer1.zero_grad()
            self.optimizer2.zero_grad()
            loss.backward()
            self.optimizer1.step()
            self.optimizer2.step()
            self.ema.update()  # 模型参数更新后，才更新ema参数
            # 累加当前 batch 的损失值到 epoch_losses 中
            epoch_losses = [x + y for x, y in zip(epoch_losses, losses)]    #逐个相加

        # 更新学习率
        if self.scheduler1 is not None:
            self.scheduler1.step()
            self.scheduler2.step()
        #  将三个 loss 分量合并为总 loss，并放在第一个位置
        epoch_losses = [sum(epoch_losses)] + epoch_losses
        self.sum_loss.append(epoch_losses[0])
        self.bpr_losses.append(epoch_losses[1])
        self.reg_losses.append(epoch_losses[2])
        self.uue_losses.append(epoch_losses[3])
        time_elapsed = time.time() - since
        print('Training complete in {:.4f}s'.format(time_elapsed))
        return epoch_losses

    def calcRes(self, predicted, test_items, user_ids):
        # 推荐的物品的位置,每个用户对应的测试正样本物品位置列表（两重列表），用户id
        assert predicted.shape[0] == len(user_ids)  # B
        total_recall = total_ndcg = 0
        for i in range(len(user_ids)):  #对每个用户
            recommended = list(predicted[i])
            actual = test_items[user_ids[i]]
            num_interact = len(actual)  # 测试集中该用户实际交互的物品数量
            # 计算IDCG
            num_positions = min(num_interact, args.topk)  # 真实交互物品数量和 topk 中较小的那个，决定了最多能有多少个命中位置
            maxdcg = np.sum([1.0 / np.log2(loc + 2) for loc in range(num_positions)])
            recall = dcg = 0  # 初始化当前用户的 recall 和 dcg
            # 遍历该用户在测试集中的每一个真实交互物品
            for val in actual:
                if val in recommended:
                    recall += 1
                    dcg += 1.0 / (np.log2(recommended.index(val) + 2))  # dcg公式,真实交互的物品在推荐列表里的位置，按公式计算
            recall = recall / num_interact  # 除以用户真实交互物品总数，查全率
            ndcg = dcg / maxdcg  # 计算当前用户的 ndcg
            total_recall += recall
            total_ndcg += ndcg
        return total_recall, total_ndcg  # 返回当前 batch 的累计 Recall 和 NDCG

    def test(self, dataloader):
        self.SDNet.eval()
        self.GCNModel.eval()
        Recall, NDCG = [0] * 2
        num = dataloader.dataset.__len__()  # 总共需要处理的样本数（用户数）

        since = time.time()
        with torch.no_grad():
            # 前向传播获取所有用户和物品的嵌入表示
            uiEmbeds, uuEmbeds = self.GCNModel(self.uigraph, self.uugraph, True)
            uEmbeds = uiEmbeds[:self.n_user]  # 交互图的用户嵌入
            iEmbeds = uiEmbeds[self.n_user:]  # 交互图的物品嵌入
            tqdm_dataloader = tqdm(dataloader)

            for iteration, batch in enumerate(tqdm_dataloader, start=1):
                user_idx, trainMask = batch  # 返回用户ID和其历史交互物品的掩码向量
                user_idx = user_idx.long().cuda()
                trainMask = trainMask.cuda()

                uiemb = uEmbeds[user_idx]  # 获取当前 batch 的交互图用户嵌入
                uuemb = uuEmbeds[user_idx]  # 获取当前 batch的社交嵌入用于扩散模型输入
                # 获取用户共同兴趣邻居的平均嵌入，实现随机丢弃条件
                neigh_agg = self.get_neighbor_embeddings(user_idx, uuEmbeds)
                with self.ema.average_parameters():
                    # 使用扩散模型对用户嵌入进行去噪预测（增强表达能力）,对应论文infrence
                    user_predict = self.vesde.sample(self.SDNet, uuemb, neigh_agg)

                # 更新用户表示
                user = user_predict+uiemb
                # 预测评分矩阵：用户与所有物品的内积得分
                allPreds = torch.mm(user, torch.transpose(iEmbeds, 1, 0))
                # 屏蔽掉训练集中已交互过的物品（防止推荐重复）.trainMask有交互的位置为1
                allPreds = allPreds * (1 - trainMask) - trainMask * 1e8  # 将已交互的位置设为极小值
                #  从allPreds 中找出每个用户得分最高的前 args.topk 个物品（item），并返回它们的索引。[B,topk]
                _, topLocs = torch.topk(allPreds, args.topk)

                recall, ndcg = self.calcRes(topLocs.cpu().numpy(), dataloader.dataset.tstLocs, user_idx)
                Recall += recall
                NDCG += ndcg
            time_elapsed = time.time() - since
            print('Testing complete in {:.4f}s'.format(time_elapsed))
            # 计算测试集平均 Recall 和 NDCG
            Recall = Recall / num
            NDCG = NDCG / num
        return Recall, NDCG

    def saveHistory(self):
        # 保存损失记录
        loss_history = {
            'total_loss': self.train_loss,
            'sum_loss':self.sum_loss,
            'bpr_loss': self.bpr_losses,
            'reg_loss': self.reg_losses,
            'uue_loss': self.uue_losses,
            'Recall': self.his_recall,
            'NDCG': self.his_ndcg
        }

        # 获取当前时间戳，用于生成唯一的文件名
        timestamp = datetime.now().strftime("%m%d_%H%M")
        desc = args.save_name
        fname = f'{timestamp}_{desc}.json'
        save_path = os.path.join('./History', args.dataset, fname)
        with open(save_path, 'w') as fs:
            json.dump(loss_history, fs, indent=4)

if __name__ == "__main__":
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda  # 设置可见的CUDA设备
    fix_random_seed_as(args.seed)  # 固定所有与深度学习实验相关的随机数种子

    handler = DataHandler()  # 创建数据处理器实例`handler`，用于加载和处理实验所需的数据集。
    handler.LoadData()  # 调用`handler`对象的`LoadData`方法，加载数据集，设置dataloader对象，创建社交图和用户物品交互图
    app = Coach(handler,args)  # Coach 类负责模型的训练逻辑以及与数据的交互。
    app.train()  # 调用训练函数

    # 网格搜索
    # grid_search()
