import torch
import torch.nn as nn
from thop import profile, clever_format

from model.net1 import MiM


def measure_model_metrics(net, input_img, device='cuda', warm_up=10, test_rounds=100):
    """
    测量模型的 FLOPs、Params 和 FPS
    """
    net.eval()
    net = net.to(device)
    input_img = input_img.to(device)

    # 强制 CUDA 上下文（关键！）
    with torch.cuda.device(device):
        # ========== 1. 预热阶段 ==========
        print(f"[Warm-up] Running {warm_up} warm-up iterations...")
        with torch.no_grad():
            for _ in range(warm_up):
                _ = net(input_img, False)
        torch.cuda.synchronize()

        # ========== 2. 测量 FLOPs 和 Params ==========
        print("[Profile] Calculating FLOPs and Params...")
        with torch.no_grad():
            flops, params = profile(net, inputs=(input_img, False), verbose=True)

        flops_formatted, params_formatted = clever_format([flops, params], "%.3f")
        print(f"\n[Result] FLOPs: {flops_formatted}, Params: {params_formatted}")
        print(f"[Detail] FLOPs: {flops / 1e9:.3f}G, Params: {params / 1e6:.3f}M")

        # ========== 3. 测量 FPS ==========
        print(f"\n[Speed Test] Running {test_rounds} iterations for FPS...")

        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize()
        starter.record()

        with torch.no_grad():
            for _ in range(test_rounds):
                _ = net(input_img, False)

        ender.record()
        torch.cuda.synchronize()

        # 计算时间
        elapsed_time_ms = starter.elapsed_time(ender)  # 总时间(ms)
        avg_time_per_batch = elapsed_time_ms / test_rounds
        avg_time_per_image = avg_time_per_batch / input_img.size(0)

        # 计算 FPS (每秒处理的图像数)
        fps = 1000.0 / avg_time_per_image

        print(f"\n[Performance]")
        print(f"  Total time: {elapsed_time_ms:.2f} ms ({test_rounds} rounds)")
        print(f"  Avg time per image: {avg_time_per_image:.3f} ms")
        print(f"  FPS: {fps:.2f}")

        return flops, params, fps


# ========== 主程序 ==========
device = 'cuda'
input_img = torch.rand(1, 3, 256, 256)
net = MiM([2] * 3, [8, 16, 32, 64, 128], 3)

flops, params, fps = measure_model_metrics(net, input_img, device=device)

# 打印汇总
print(f"\n{'=' * 50}")
print(f"FLOPs: {flops / 1e9:.3f}G")
print(f"Params: {params / 1e6:.3f}M")
print(f"FPS: {fps:.2f}")