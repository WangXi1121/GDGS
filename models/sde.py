import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VESDE(nn.Module):
    def __init__(self, sigma_min, sigma_max, discretization_steps, device, snr, guidance_scale ,corr_steps=1):
        super(VESDE, self).__init__()
        self.device = device
        self.sigma_min = torch.tensor(sigma_min, device=self.device)
        self.sigma_max = torch.tensor(sigma_max, device=self.device)
        self.N = discretization_steps
        self.sigmas = self.discrete_sigmas()
        self.T = torch.tensor(1, device=self.device)
        self.eps= 1e-5
        self.snr = snr
        self.corr_steps = corr_steps
        self.guidance_scale = guidance_scale  # 新增：引导强度参数

    def discrete_sigmas(self):
        # sigmas序列
        return torch.exp( torch.linspace(torch.log(self.sigma_min), torch.log(self.sigma_max), self.N, device=self.device) )

    def perturbation_kernel(self, x0, t):
        # 返回扰动后（扰动核p(xt|x0)）的均值和标准差
        std = self.sigma_min * (self.sigma_max / self.sigma_min) ** t   # 和t同形状,[B,]
        mean = x0
        return mean, std

    def calculate_losses(self, model, emb_s, cond):
        # 计算loss
        # 得分网络，用户embed，
        # 随机采样B个时间步 t ∈ [eps, T]
        t = torch.rand(emb_s.shape[0], device=self.device) * (self.T - self.eps) + self.eps #[B,]
        # 从标准正态分布中采样 z噪声
        noise = torch.randn_like(emb_s)
        # 获取当前时间步下的扰动核参数
        mean, std = self.perturbation_kernel(emb_s, t)
        perturbed_data = mean + noise * std.unsqueeze(1)
        #根据是否使用连续时间模型，决定输入模型的参数是 t 还是 std。经过NCSNpp,得到预估的分数
        score = model(perturbed_data, t, cond)    # [B,d]
        # 损失函数，将权重放二阶范数里面，就是+noise，只是代码写的问题
        losses = torch.square(score * std.unsqueeze(1) +  noise)
        losses = 0.5 * torch.sum(losses, dim=-1)    #[B,1],最终的损失函数
        return losses
    def sample(self, model, emb_s, cond):
        with torch.no_grad():
            # 生成无条件嵌入
            uncond_cond = torch.zeros_like(cond)
            # 先对输入的用户embedding emb_s进行加噪
            batch_size = emb_s.shape[0]
            init_x = torch.randn_like(emb_s, device=self.device) * self.sigma_max
            time_steps = torch.linspace(self.T, self.eps, self.N, device=self.device)
            x = init_x  # 当前样本初始化
            for time in time_steps:
                batch_time_step = torch.ones(batch_size, device=self.device) * time  # 当前时间步
                # 校正步骤：使用Langevin MCMC进行校正，同时返回无噪声版本的样本
                corrected_x, corrected_x_no_noise = self.corrector(model, x, batch_time_step, cond, uncond_cond)
                # 预测步骤：使用反向扩散SDE方法预测下一步
                predicted_x, predicted_x_no_noise = self.predictor(model, corrected_x, batch_time_step, cond, uncond_cond)
                # 更新当前样本为预测的结果
                x = predicted_x

            # 根据配置决定是否去除噪声，得到最终样本
            return predicted_x_no_noise    # 或者 predicted_x

    def corrector(self, model, x, t, cond, uncond_cond):
        # 执行 Langevin 校正步骤。
        alpha = torch.ones_like(t)
        for i in range(self.corr_steps):
            # 1. 计算有条件分数和无条件分数
            cond_grad = model(x, t, cond)  # 有条件梯度（使用真实条件）
            uncond_grad = model(x, t, uncond_cond)  # 无条件梯度（全零条件）
            # 2. CFG引导：融合两个梯度
            guided_grad = uncond_grad + self.guidance_scale * (cond_grad - uncond_grad)
            # 3. 后续Langevin步骤使用引导梯度
            noise = torch.randn_like(x)
            # 计算梯度和噪声的范数（用于调整步长），标量
            grad_norm = torch.norm(guided_grad.reshape(guided_grad.shape[0], -1), dim=-1).mean()
            noise_norm = torch.norm(noise.reshape(noise.shape[0], -1), dim=-1).mean()
            step_size = (self.snr * noise_norm / grad_norm) ** 2 * 2 * alpha # [B,]
            x_mean = x + step_size[:, None] * guided_grad  # 使用引导梯度更新
            x = x_mean + torch.sqrt(step_size * 2)[:, None] * noise
        return x, x_mean

    def predictor(self, model, x, t, cond, uncond_cond):
        # 使用反向扩散求解器
        k = (t * (self.N - 1) / self.T).type(torch.int32)
        sigma = self.sigmas[k]
        sigma_previous = torch.where(k == 0, torch.zeros_like(sigma), self.sigmas[k - 1])
        f = torch.zeros_like(x)
        g = torch.sqrt(sigma ** 2 - sigma_previous ** 2)[:, None]

        # 1. 计算引导梯度
        cond_grad = model(x, t, cond)
        uncond_grad = model(x, t, uncond_cond)
        guided_grad = uncond_grad + self.guidance_scale * (cond_grad - uncond_grad)

        # 2. 用引导梯度进行反向SDE预测
        drf = f - g **2 * guided_grad  # 使用引导梯度替代原梯度
        drg = g
        x_mean = x - drf
        x = x_mean + drg * torch.randn_like(x)
        return x, x_mean
