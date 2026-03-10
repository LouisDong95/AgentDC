import torch
from collections import OrderedDict


def fix_model_state_dict(checkpoint_path, save_path):
    # 1. 加载原始 checkpoint
    print(f"正在加载原始模型: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 2. 处理主模型 model 的 state_dict
    if 'model' in checkpoint:
        old_state_dict = checkpoint['model']
        new_state_dict = OrderedDict()

        for k, v in old_state_dict.items():
            # 如果键名以 'module.' 开头，则截取掉
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v

        # 替换回 checkpoint 字典
        checkpoint['model'] = new_state_dict
        print("成功移除 'model' 中的 'module.' 前缀1")
    else:
        old_state_dict = checkpoint
        new_state_dict = OrderedDict()

        for k, v in old_state_dict.items():
            # 如果键名以 'module.' 开头，则截取掉
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v

        # 替换回 checkpoint 字典
        checkpoint['model'] = new_state_dict
        print("成功移除 'model' 中的 'module.' 前缀2")


    # 3. 处理 cali_mlp (如果它当时也被 DataParallel 包裹过)
    if 'cali_mlp' in checkpoint:
        old_mlp_dict = checkpoint['cali_mlp']
        new_mlp_dict = OrderedDict()
        for k, v in old_mlp_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_mlp_dict[name] = v
        checkpoint['cali_mlp'] = new_mlp_dict
        print("成功处理 'cali_mlp'")

    # 4. 保存修复后的模型
    torch.save(checkpoint, save_path)
    print(f"修复完成！新模型已保存至: {save_path}")


# --- 使用示例 ---
old_path = "/mnt/sdb/dsh/RelatedWorks/AgentDC/SPICE/results/cifar10/spice_self/self_model_cifar10.pth.tar"  # 你的旧模型路径
new_path = old_path  # 修复后的路径

fix_model_state_dict(old_path, new_path)