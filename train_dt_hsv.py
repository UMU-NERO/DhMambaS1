import argparse
import sys
import os
import torch
from pathlib import Path

# ============================================================
# 0. 环境设置
# ============================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
# 兼容 Ablation 子目录运行
if os.path.basename(current_dir) == 'Ablation':
    project_root = os.path.dirname(current_dir)
    sys.path.insert(0, project_root)
else:
    sys.path.insert(0, current_dir)

from train import Trainer


def main():
    parser = argparse.ArgumentParser(description="Dh-SaMam Ablation: dt + HSV (Fixed Config)")

    # ============================================================
    # 1. 路径设置
    # ============================================================
    parser.add_argument('--content_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainA')
    parser.add_argument('--style_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainB')
    parser.add_argument('--output_dir', type=str, default='/root/autodl-tmp/DHmamba/Checkpoints/ablation_dt_hsv_v1')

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

    # 默认关闭 AMP (使用 FP32)
    parser.add_argument('--amp', action='store_true', help="Enable Mixed Precision Training")

    # 关闭老化增强 (保持消融实验条件一致)
    parser.add_argument('--use_aging', action='store_true', help="Enable aging augmentation")

    # 该参数会被覆盖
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
    # 3. [核心] 构造 dt + HSV 配置字典
    # ============================================================
    dt_hsv_config_dict = dict(
        # 基础架构
        dim=96,
        patch_size=4,
        enc_depths=[2, 2, 2],
        dec_depth=2,
        ssm_dim=16,
        representation_dim=64,
        use_hierarchical=True,
        use_multiscale_decoder=True,

        # === 核心消融设置 (双开) ===
        modulate_dt=True,  # <--- [ON] 开启 dt 调制
        use_hsv_modulator=True,  # <--- [ON] 开启 HSV 调制
        use_color_gate=True,  # <--- [ON] 开启颜色门控

        use_cross_mamba=False,  # [OFF] 关闭 CrossMamba (下一步才是 Full)
        use_color_skip=False,  # [OFF] 关闭 Skip
        # ==========================

        strict_numerical=False
    )

    # 覆盖配置
    args.model_config = dt_hsv_config_dict

    # ============================================================
    # 4. 启动训练与验证
    # ============================================================
    print("=" * 60)
    print("Dh-SaMam Ablation Training: dt + HSV")
    print("=" * 60)
    print(f"Output Dir: {args.output_dir}")
    print(f"Precision:  {'AMP (Mixed)' if args.amp else 'FP32 (Stable)'}")
    print(f"Config Override:")
    print(f"  [+] modulate_dt:       {dt_hsv_config_dict['modulate_dt']}")
    print(f"  [+] use_hsv_modulator: {dt_hsv_config_dict['use_hsv_modulator']}")
    print(f"  [-] use_cross_mamba:   {dt_hsv_config_dict['use_cross_mamba']}")
    print("=" * 60)

    try:
        trainer = Trainer(args)

        # 内部状态二次验证
        model = trainer.model
        print("\n[Final Validation]")

        # 验证双模块开启状态
        dt_status = "✅ ON" if model.modulate_dt else "❌ OFF"
        hsv_status = "✅ ON" if model.use_hsv_modulator else "❌ OFF"
        cross_status = "❌ OFF" if not model.use_cross_mamba else "❗ ON (Unexpected)"

        print(f"  dt Modulation: {dt_status}")
        print(f"  HSV Modulator: {hsv_status}")
        print(f"  CrossMamba:    {cross_status}")

        if not (model.modulate_dt and model.use_hsv_modulator):
            print("  ❌ 错误: 配置未完全生效！")
            sys.exit(1)

        print("-" * 30)
        trainer.train()

    except Exception as e:
        print(f"\n[Error] Training interrupted: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()