import argparse
import sys
import os
import torch
from pathlib import Path

# 1. 确保能导入项目根目录的 train.py 和 models
# 假设脚本在根目录下运行，或在子目录下通过 sys.path 修正
current_dir = os.path.dirname(os.path.abspath(__file__))
# 如果脚本放在 Ablation 文件夹，需要将上一级目录加入 path
if os.path.basename(current_dir) == 'Ablation':
    project_root = os.path.dirname(current_dir)
    sys.path.insert(0, project_root)
else:
    sys.path.insert(0, current_dir)

from train import Trainer


def main():
    parser = argparse.ArgumentParser(description="Dh-SaMam Baseline Training (Fixed Config)")

    # ============================================================
    # 1. 路径设置 (请根据实际情况修改)
    # ============================================================
    parser.add_argument('--content_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainA')
    parser.add_argument('--style_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainB')
    parser.add_argument('--output_dir', type=str, default='/root/autodl-tmp/DHmamba/Checkpoints/baseline_ablation')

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

    # Baseline 建议关闭老化增强和 AMP 以确保稳定
    parser.add_argument('--use_aging', action='store_true', help="Enable aging augmentation")
    parser.add_argument('--amp', action='store_true', help="Enable Mixed Precision Training")

    # 这些 Trainer 需要的参数，但在我们手动构造 config 时会被覆盖或忽略
    parser.add_argument('--model_config', type=str, default='base', help='Ignored, overwritten in code')

    # 补充参数
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--log_interval', type=int, default=10)
    parser.add_argument('--sample_interval', type=int, default=5)
    parser.add_argument('--save_interval', type=int, default=10)

    args = parser.parse_args()

    # ============================================================
    # 3. [关键修复] 手动构造配置字典并覆盖
    # ============================================================
    # 直接传递字典给 args.model_config，create_model_from_config 会识别并使用它
    # 从而绕过 dh_samam.py 中 'ablation_baseline' 字符串定义的缺陷

    baseline_config_dict = dict(
        # 基础架构参数
        dim=96,
        patch_size=4,
        enc_depths=[2, 2, 2],
        dec_depth=2,
        ssm_dim=16,
        representation_dim=64,
        use_hierarchical=True,
        use_multiscale_decoder=True,

        # === 核心消融设置 (强制关闭所有创新点) ===
        use_hsv_modulator=False,  # 1. 关闭 HSV
        use_color_gate=False,  # 2. [关键修复] 显式关闭 Gate，防止 HSV 被自动激活
        use_color_skip=False,  # 3. [可选] 关闭颜色跳跃连接，保证 Baseline 纯净
        modulate_dt=False,  # 4. 关闭 dt 调制
        use_cross_mamba=False,  # 5. 关闭 CrossMamba
        # =========================================

        strict_numerical=False
    )

    # 覆盖 args 中的配置
    args.model_config = baseline_config_dict

    # ============================================================
    # 4. 启动训练
    # ============================================================
    print("=" * 60)
    print("Dh-SaMam Baseline Training (Injecting Fixed Dict Config)")
    print("=" * 60)
    print(f"Output Dir:     {args.output_dir}")
    print(f"Manual Config Override:")
    print(f"  - use_hsv_modulator: {baseline_config_dict['use_hsv_modulator']}")
    print(f"  - use_color_gate:    {baseline_config_dict['use_color_gate']} (FIXED)")
    print(f"  - use_cross_mamba:   {baseline_config_dict['use_cross_mamba']}")
    print("=" * 60)

    try:
        trainer = Trainer(args)

        # 再次验证模型内部状态
        print("\n[Final Validation]")
        print(f"  Model use_hsv_modulator: {trainer.model.use_hsv_modulator}")
        if trainer.model.use_hsv_modulator:
            print("  ❌ 错误: HSV 仍然开启！请检查参数传递。")
            sys.exit(1)
        else:
            print("  ✅ 成功: HSV 已关闭。")

        trainer.train()

    except Exception as e:
        print(f"\n[Error] Training interrupted: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()