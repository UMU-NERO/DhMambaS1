import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ============================================================
# 0. 环境设置
# ============================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
# 兼容 Ablation 目录
if os.path.basename(current_dir) == 'Ablation':
    project_root = os.path.dirname(current_dir)
    sys.path.insert(0, project_root)
else:
    sys.path.insert(0, current_dir)

from models import create_model_from_config
# 导入需要修改的类
from models.zigzag import SS2D
from models.cross_mamba import CrossMamba
from models.blocks import VSSMBlock, DunhuangS7Block


# ============================================================
# 1. 定义 Patch 函数 (手术刀)
# ============================================================

def patched_ss2d_forward(self, x, style_code=None):
    """
    修改版 SS2D forward: 移除内部残差
    """
    # ... 前半部分逻辑保持一致 ...
    B, C, H, W = x.shape
    # identity = x  <-- 不再需要记录 identity

    # 输入归一化
    x_flat = x.permute(0, 2, 3, 1)
    x_flat = self.input_norm(x_flat)

    # 投影
    xz = self.in_proj(x_flat).permute(0, 3, 1, 2)
    x_inner, z = xz.chunk(2, dim=1)

    # 卷积 + 激活
    x_inner = self.act(self.conv2d(x_inner))

    # Zigzag 扫描
    x_scan, scan_info = self.scanner(x_inner)

    # ... SSM 参数准备 (省略中间计算，直接复制逻辑) ...
    x_scan_flat = x_scan.view(B * 4, -1, self.d_inner)
    x_dbl = self.x_proj(x_scan_flat)
    dt_rank_out, B_ssm, C_ssm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
    dt = self.dt_proj(dt_rank_out)

    D_val = self.D
    if self.is_style_aware and style_code is not None:
        style_code_expanded = style_code.repeat_interleave(4, dim=0)
        dt_mod = self.style_to_dt(style_code_expanded).unsqueeze(1)
        dt = dt + dt_mod * self.style_scale
        D_mod = self.style_to_D(style_code_expanded)
        D_val = D_val + D_mod * self.style_scale

    u = x_scan_flat.permute(0, 2, 1)
    dt = dt.permute(0, 2, 1)
    B_ssm = B_ssm.permute(0, 2, 1)
    C_ssm = C_ssm.permute(0, 2, 1)

    # 获取 A (注意 safe_exp 的导入问题，这里简化处理)
    # 假设 self.ssm_guard 存在
    A = -torch.exp(self.ssm_guard.constrain_A_log(self.A_log))

    # Selective Scan
    y = self._selective_scan(u, dt, A, B_ssm, C_ssm)

    if self.is_style_aware and style_code is not None:
        y = y + u * D_val.unsqueeze(-1)
    else:
        y = y + u * self.D.unsqueeze(0).unsqueeze(-1)

    y = y.permute(0, 2, 1).view(B, 4, -1, self.d_inner)
    out = self.scanner.inverse(y, scan_info)
    out = out * F.silu(z)

    out = out.permute(0, 2, 3, 1)
    out = self.out_proj(out)
    out = self.output_norm(out)
    out = self.dropout(out)
    out = out.permute(0, 3, 1, 2)

    # [关键修改] 直接返回 out，不要加 identity
    # 原始代码: out = identity + self.residual_scale * out
    return out


def patched_cross_mamba_forward(self, content_feat, style_feat):
    """
    修改版 CrossMamba forward: 移除内部残差
    """
    # ... 前半部分逻辑 ...
    B, C, H, W = content_feat.shape
    # identity = content_feat <-- 忽略

    # 序列化与拼接
    from einops import rearrange
    content_seq = rearrange(content_feat, 'b c h w -> b (h w) c')
    style_seq = rearrange(style_feat, 'b c h w -> b (h w) c')
    L_style = style_seq.shape[1]

    # Token Embedding
    style_token = self.token_type_embed(torch.zeros(1, dtype=torch.long, device=content_feat.device))
    content_token = self.token_type_embed(torch.ones(1, dtype=torch.long, device=content_feat.device))
    style_seq = style_seq + style_token
    content_seq = content_seq + content_token
    combined_seq = torch.cat([style_seq, content_seq], dim=1)
    combined_seq = self.input_norm(combined_seq)

    # Mamba SSM 处理
    xz = self.in_proj(combined_seq)
    x, z = xz.chunk(2, dim=-1)
    x = x.transpose(1, 2)
    x = self.conv1d(x)[:, :, :combined_seq.shape[1]]
    x = x.transpose(1, 2)
    x = F.silu(x)

    ssm_params = self.x_proj(x)
    dt_rank_out, B_ssm, C_ssm = torch.split(ssm_params, [self.dt_rank, self.d_state, self.d_state], dim=-1)
    dt = self.dt_proj(dt_rank_out)

    u = x.transpose(1, 2)
    dt = dt.transpose(1, 2)
    B_ssm = B_ssm.transpose(1, 2)
    C_ssm = C_ssm.transpose(1, 2)

    A = -torch.exp(self.ssm_guard.constrain_A_log(self.A_log))
    y_forward = self._selective_scan(u, dt, A, B_ssm, C_ssm, self.D)

    if self.use_bidirectional:
        u_flip = u.flip(-1)
        dt_flip = dt.flip(-1)
        B_flip = B_ssm.flip(-1)
        C_flip = C_ssm.flip(-1)
        A_backward = -torch.exp(self.ssm_guard.constrain_A_log(self.A_log_backward))
        y_backward = self._selective_scan(u_flip, dt_flip, A_backward, B_flip, C_flip, self.D_backward)
        y_backward = y_backward.flip(-1)
        y = (y_forward + y_backward) * 0.5
    else:
        y = y_forward

    y = y.transpose(1, 2)
    y = y * F.silu(z)
    out = self.out_proj(y)
    out = self.output_norm(out)
    out = self.dropout(out)

    # 分离
    out_content = out[:, L_style:, :]
    out_content = rearrange(out_content, 'b (h w) c -> b c h w', h=H, w=W)

    # [关键修改] 直接返回 out_content，不要加 identity
    # 原始代码: out_content = identity + self.res_scale * out_content
    return out_content


# ============================================================
# 2. 工具函数
# ============================================================

def apply_patches():
    print("⚡ Applying DEEP Monkey Patches to SS2D and CrossMamba...")
    # 替换类的方法
    SS2D.forward = patched_ss2d_forward
    CrossMamba.forward = patched_cross_mamba_forward

    # 同时为了保险，把外部 Block 的残差也断了 (虽然内部断了外部其实无所谓，但双保险)
    def block_forward_patch(self, x, *args, **kwargs):
        # 简单粗暴：直接调用内部组件，忽略残差
        if hasattr(self, 'mixer'):  # VSSMBlock
            x_norm = x.permute(0, 2, 3, 1)
            x_norm = self.norm1(x_norm)
            x_norm = x_norm.permute(0, 3, 1, 2)
            return self.mixer(x_norm)  # 直接返回 mixer 结果
        return x

    VSSMBlock.forward = block_forward_patch


def load_model(config_name, ckpt_path, device):
    print(f"Loading model: {config_name}...")
    try:
        model = create_model_from_config(config_name)
        model = model.to(device)
        model.eval()

        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=device)
            state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            model.load_state_dict(new_state_dict, strict=False)
            print("  -> Weights loaded.")
        else:
            print("  -> Using random weights.")
        return model
    except Exception as e:
        print(f"Error: {e}")
        return None


def compute_erf(model, image_size=256, num_samples=20, device='cuda'):
    model.eval()
    accum_grad = torch.zeros(image_size, image_size).to(device)
    center_h, center_w = image_size // 2, image_size // 2

    print(f"Computing ERF ({num_samples} samples)...")
    for _ in tqdm(range(num_samples)):
        content = torch.randn(1, 3, image_size, image_size).to(device).requires_grad_(True)
        style = torch.randn(1, 3, image_size, image_size).to(device)

        model.zero_grad()
        output = model(content, style)

        # 计算中心点梯度
        target = output[0, :, center_h, center_w].sum()
        target.backward()

        grad = content.grad.abs().sum(dim=1).squeeze(0)
        accum_grad += grad

    return accum_grad.cpu().numpy()


# ============================================================
# 3. 主程序
# ============================================================

def main():
    # 路径配置
    BASELINE_CKPT = '/root/autodl-tmp/DHmamba/Checkpoints/baseline_ablation/checkpoints/epoch_0110.pth'
    FULL_CKPT = '/root/autodl-tmp/DHmamba/Checkpoints/test_vlastXW/checkpoints/epoch_0110.pth'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 应用深度 Patch
    apply_patches()

    # 2. 计算
    print("\n--- Processing Baseline ---")
    model_base = load_model('ablation_baseline', BASELINE_CKPT, device)
    erf_base = compute_erf(model_base, device=device)
    del model_base

    print("\n--- Processing Full Model ---")
    model_full = load_model('base', FULL_CKPT, device)
    erf_full = compute_erf(model_full, device=device)
    del model_full

    # 3. 绘图
    print("\nPlotting...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    def preprocess(data):
        # 极值截断，防止个别噪点破坏对比度
        robust_max = np.percentile(data, 99)
        data = np.clip(data, 0, robust_max)
        data = np.log10(data + 1e-10)
        data = (data - data.min()) / (data.max() - data.min())
        return data

    sns.heatmap(preprocess(erf_base), ax=axes[0], cmap='inferno', square=True, cbar=False, xticklabels=False,
                yticklabels=False)
    axes[0].set_title("Baseline (Intrinsics)", fontsize=14)

    sns.heatmap(preprocess(erf_full), ax=axes[1], cmap='inferno', square=True, cbar=True, xticklabels=False,
                yticklabels=False)
    axes[1].set_title("Ours (Intrinsics)", fontsize=14)

    plt.savefig('erf_final_fix.png', dpi=300)
    print("✅ Done! Saved to erf_final_fix.png")


if __name__ == '__main__':
    main()