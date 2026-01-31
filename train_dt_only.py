import argparse
import sys
import os
import torch
from pathlib import Path

# ============================================================
# 0. 环境设置: 确保能导入项目模块
# ============================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
# 如果脚本在 Ablation 文件夹下，向上找一级目录
if os.path.basename(current_dir) == 'Ablation':
    project_root = os.path.dirname(current_dir)
    sys.path.insert(0, project_root)
else:
    sys.path.insert(0, current_dir)

from train import Trainer


def main():
    parser = argparse.ArgumentParser(description="Dh-SaMam Ablation: dt_only (Fixed Config)")

    # ============================================================
    # 1. 路径设置 (根据环境修改)
    # ============================================================
    parser.add_argument('--content_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainA')
    parser.add_argument('--style_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainB')
    # 输出目录区分开，便于对比
    parser.add_argument('--output_dir', type=str, default='/root/autodl-tmp/DHmamba/Checkpoints/ablation_dt_only_v1')

    # ============================================================
    # 2. 训练超参数
    # ============================================================
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--vgg_weights', type=str, default=None)

    # [关键修改] 默认关闭 AMP
    # 原因 1: 解决 losses/dunhuang_texture_loss.py 中 quantile 不支持 float16 的报错
    # 原因 2: Mamba 结构对数值精度敏感，FP32 训练更稳定
    parser.add_argument('--amp', action='store_true', help="Enable Mixed Precision Training")

    # 消融实验通常保持数据增强一致
    parser.add_argument('--use_aging', action='store_true', help="Enable aging augmentation")

    # 该参数将被下面的代码覆盖
    parser.add_argument('--model_config', type=str, default='base', help='Ignored')

    # 补充参数
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--log_interval', type=int, default=10)
    parser.add_argument('--sample_interval', type=int, default=5)
    parser.add_argument('--save_interval', type=int, default=10)

    args = parser.parse_args()

    # ============================================================
    # 3. [核心] 构造 dt_only 配置字典
    # ============================================================
    dt_only_config_dict = dict(
        # 基础架构
        dim=96,
        patch_size=4,
        enc_depths=[2, 2, 2],
        dec_depth=2,
        ssm_dim=16,
        representation_dim=64,
        use_hierarchical=True,
        use_multiscale_decoder=True,

        # === 核心消融设置 ===
        modulate_dt=True,  # <--- [ON] 开启 dt 调制 (本次实验重点)

        use_hsv_modulator=False,  # [OFF] 关闭 HSV
        use_color_gate=False,  # [OFF] 显式关闭 Gate (关键)
        use_color_skip=False,  # [OFF] 建议关闭 Skip 以隔离变量
        use_cross_mamba=False,  # [OFF] 关闭 CrossMamba
        # ====================

        strict_numerical=False
    )

    # 覆盖配置
    args.model_config = dt_only_config_dict

    # ============================================================
    # 4. 启动训练与验证
    # ============================================================
    print("=" * 60)
    print("Dh-SaMam Ablation Training: dt_only")
    print("=" * 60)
    print(f"Output Dir: {args.output_dir}")
    print(f"Precision:  {'AMP (Mixed)' if args.amp else 'FP32 (Stable)'}")
    print(f"Config Override:")
    print(f"  [+] modulate_dt:       {dt_only_config_dict['modulate_dt']} (Testing This)")
    print(f"  [-] use_hsv_modulator: {dt_only_config_dict['use_hsv_modulator']}")
    print(f"  [-] use_cross_mamba:   {dt_only_config_dict['use_cross_mamba']}")
    print("=" * 60)

    if args.amp:
        print("\n[警告] 检测到 AMP 已开启。")
        print("如果遇到 'quantile() input tensor must be either float or double' 错误，")
        print("请不要使用 --amp 参数，改用默认的 FP32 模式运行。")

    try:
        trainer = Trainer(args)

        # 内部状态二次验证
        model = trainer.model
        print("\n[Final Validation]")

        # 验证 dt 调制是否开启
        if model.modulate_dt:
            print("  ✅ 成功: dt 调制已开启 (modulate_dt=True)")
        else:
            print("  ❌ 错误: dt 调制未开启！")
            sys.exit(1)

        # 验证 HSV 是否关闭
        if not model.use_hsv_modulator:
            print("  ✅ 成功: HSV 已关闭 (use_hsv_modulator=False)")
        else:
            print("  ❌ 错误: HSV 意外开启！检查 use_color_gate 设置。")
            sys.exit(1)

        print("-" * 30)
        trainer.train()

    except Exception as e:
        print(f"\n[Error] Training interrupted: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()