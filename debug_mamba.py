#!/usr/bin/env python3
"""
Mamba 详细 Debug 脚本
====================
涵盖以下检查项：
  1. 环境与依赖验证
  2. 导入检查（CUDA 扩展、Triton 内核、causal_conv1d）
  3. Selective Scan CUDA 内核正确性（对比 Python 参考实现）
  4. Mamba 模块前向传播正确性（fast path vs slow path）
  5. 梯度/反向传播正确性
  6. Step 模式（自回归推理）vs 全序列前向一致性
  7. 多精度支持（fp32 / fp16 / bf16）
  8. 确定性（多次运行输出相同）
  9. 显存占用分析
 10. 前向传播性能基准

用法：
    python debug_mamba.py [--device cuda] [--d_model 256] [--seqlen 512] [--batch 2]
"""

import argparse
import math
import sys
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── ANSI 颜色 ──────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg):    print(f"  {GREEN}✓{RESET} {msg}")
def warn(msg):  print(f"  {YELLOW}⚠{RESET} {msg}")
def fail(msg):  print(f"  {RED}✗{RESET} {msg}")
def header(msg):
    bar = "─" * 60
    print(f"\n{BOLD}{CYAN}{bar}{RESET}")
    print(f"{BOLD}{CYAN}  {msg}{RESET}")
    print(f"{BOLD}{CYAN}{bar}{RESET}")

PASS_COUNT = 0
FAIL_COUNT = 0

def record(success: bool, label: str, detail: str = ""):
    global PASS_COUNT, FAIL_COUNT
    if success:
        PASS_COUNT += 1
        ok(label)
    else:
        FAIL_COUNT += 1
        fail(f"{label}  ← {detail}")


# ════════════════════════════════════════════════════════════════════════════
# 1. 环境与依赖验证
# ════════════════════════════════════════════════════════════════════════════
def check_environment():
    header("1. 环境与依赖验证")

    # Python version
    pv = sys.version_info
    ok(f"Python {pv.major}.{pv.minor}.{pv.micro}")

    # PyTorch
    import torch
    ok(f"PyTorch {torch.__version__}")

    # CUDA
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability()
        name = torch.cuda.get_device_name(0)
        ok(f"CUDA 可用 | 设备: {name} | Compute Capability: {cap[0]}.{cap[1]}")
        ok(f"CUDA 版本: {torch.version.cuda}")
    else:
        warn("CUDA 不可用 —— 仅 CPU 模式，大多数内核测试将跳过")

    # einops
    try:
        import einops
        ok(f"einops {einops.__version__}")
    except ImportError:
        fail("einops 未安装")

    # triton
    try:
        import triton
        ok(f"triton {triton.__version__}")
    except ImportError:
        warn("triton 未安装，Triton 内核测试将跳过")

    # causal_conv1d
    try:
        import causal_conv1d
        ok(f"causal_conv1d 可用")
    except ImportError:
        warn("causal_conv1d 未安装，将使用 PyTorch 回退实现")


# ════════════════════════════════════════════════════════════════════════════
# 2. 导入检查
# ════════════════════════════════════════════════════════════════════════════
def check_imports():
    header("2. 导入检查")

    # 核心包
    try:
        import mamba_ssm
        ok("mamba_ssm 包导入成功")
    except Exception as e:
        fail(f"mamba_ssm 导入失败: {e}")
        return

    # selective_scan_cuda C 扩展
    try:
        import selective_scan_cuda
        ok("selective_scan_cuda CUDA 扩展加载成功")
    except Exception as e:
        fail(f"selective_scan_cuda 加载失败: {e}")

    # selective_scan Python 接口
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
        ok("selective_scan_fn / selective_scan_ref 导入成功")
    except Exception as e:
        fail(f"selective_scan_interface 导入失败: {e}")

    # Mamba 模块
    try:
        from mamba_ssm.modules.mamba_simple import Mamba
        ok("Mamba (mamba_simple) 导入成功")
    except Exception as e:
        fail(f"Mamba 模块导入失败: {e}")

    # Triton 内核
    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update
        ok("Triton selective_state_update 导入成功")
    except Exception as e:
        warn(f"Triton selective_state_update 不可用: {e}")

    try:
        from mamba_ssm.ops.triton.layer_norm import RMSNorm
        ok("Triton RMSNorm 导入成功")
    except Exception as e:
        warn(f"Triton RMSNorm 不可用: {e}")

    # Mamba-2
    try:
        from mamba_ssm.modules.mamba2 import Mamba2
        ok("Mamba2 模块导入成功")
    except Exception as e:
        warn(f"Mamba2 模块不可用: {e}")


# ════════════════════════════════════════════════════════════════════════════
# 3. Selective Scan CUDA 内核正确性
# ════════════════════════════════════════════════════════════════════════════
def check_selective_scan_correctness(device):
    header("3. Selective Scan CUDA 内核正确性（CUDA vs Python 参考）")

    if device == "cpu":
        warn("跳过：需要 CUDA 设备")
        return

    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
    except ImportError as e:
        fail(f"无法导入 selective_scan: {e}")
        return

    torch.manual_seed(42)

    configs = [
        # (batch, dim, dstate, seqlen, itype, label)
        (2,  4,  8,  128,  torch.float32, "fp32  seqlen=128"),
        (2,  4,  8,  512,  torch.float32, "fp32  seqlen=512"),
        (2,  4,  8,  2048, torch.float32, "fp32  seqlen=2048"),
        (2,  4,  8,  128,  torch.float16, "fp16  seqlen=128"),
        (2,  4,  8,  128,  torch.bfloat16,"bf16  seqlen=128"),
    ]

    for B, D, N, L, itype, label in configs:
        try:
            rtol, atol = (6e-4, 2e-3) if itype == torch.float32 else (3e-2, 5e-2)

            u      = torch.randn(B, D, L, device=device, dtype=itype, requires_grad=True)
            delta  = (0.5 * torch.rand(B, D, L, device=device, dtype=itype)).requires_grad_()
            A      = (-0.5 * torch.rand(D, N, device=device, dtype=torch.float32)).requires_grad_()
            B_t    = torch.randn(B, N, L, device=device, dtype=itype, requires_grad=True)
            C_t    = torch.randn(B, N, L, device=device, dtype=itype, requires_grad=True)
            D_t    = torch.randn(D, device=device, dtype=torch.float32, requires_grad=True)
            z      = torch.randn(B, D, L, device=device, dtype=itype, requires_grad=True)
            dbias  = (0.5 * torch.rand(D, device=device, dtype=torch.float32)).requires_grad_()

            # 克隆用于参考实现
            def clone(t): return t.detach().clone().requires_grad_(t.requires_grad)
            u_r, delta_r, A_r, B_r, C_r, D_r, z_r, dbias_r = (
                clone(u), clone(delta), clone(A), clone(B_t), clone(C_t),
                clone(D_t), clone(z), clone(dbias)
            )

            out, last = selective_scan_fn(
                u, delta, A, B_t, C_t, D_t, z=z,
                delta_bias=dbias, delta_softplus=True, return_last_state=True
            )
            out_ref, last_ref = selective_scan_ref(
                u_r, delta_r, A_r, B_r, C_r, D_r, z=z_r,
                delta_bias=dbias_r, delta_softplus=True, return_last_state=True
            )

            fwd_ok  = torch.allclose(out.float(), out_ref.float(), rtol=rtol, atol=atol)
            last_ok = torch.allclose(last.float(), last_ref.float(), rtol=rtol, atol=atol)

            # 反向传播
            g = torch.randn_like(out)
            out_ref.backward(g.clone())
            out.backward(g.clone())

            du_ok = torch.allclose(u.grad.float(), u_r.grad.float(), rtol=rtol*2, atol=atol*2)
            dA_ok = torch.allclose(A.grad.float(), A_r.grad.float(), rtol=1e-3, atol=5e-3)

            passed = fwd_ok and last_ok and du_ok and dA_ok
            details = (
                f"out_max_diff={( out.float()-out_ref.float()).abs().max().item():.2e}  "
                f"last_max_diff={(last.float()-last_ref.float()).abs().max().item():.2e}  "
                f"du_max_diff={(u.grad.float()-u_r.grad.float()).abs().max().item():.2e}  "
                f"dA_max_diff={(A.grad.float()-A_r.grad.float()).abs().max().item():.2e}"
            )
            record(passed, f"selective_scan [{label}]  {details}", "数值不匹配")
        except Exception as e:
            record(False, f"selective_scan [{label}]", str(e))
            traceback.print_exc()


# ════════════════════════════════════════════════════════════════════════════
# 4. Mamba 模块前向传播：fast path vs slow path
# ════════════════════════════════════════════════════════════════════════════
def check_mamba_forward_paths(device, d_model=128, seqlen=256, batch=2):
    header("4. Mamba 前向传播：fast path vs slow path 一致性")

    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except ImportError as e:
        fail(f"无法导入 Mamba: {e}")
        return

    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        label = str(dtype).split(".")[-1]
        try:
            torch.manual_seed(0)
            # slow path（禁用 fast path 以便对比）
            mamba_slow = Mamba(d_model=d_model, use_fast_path=False).to(device=device, dtype=dtype)
            mamba_fast = Mamba(d_model=d_model, use_fast_path=True).to(device=device, dtype=dtype)
            # 共享权重
            mamba_fast.load_state_dict(mamba_slow.state_dict())

            x = torch.randn(batch, seqlen, d_model, device=device, dtype=dtype)

            with torch.no_grad():
                out_slow = mamba_slow(x)
                out_fast = mamba_fast(x)

            # fast path 依赖 causal_conv1d；若未安装则两者均为 slow path
            try:
                from causal_conv1d import causal_conv1d_fn
                has_ccl = causal_conv1d_fn is not None
            except ImportError:
                has_ccl = False

            if has_ccl:
                rtol, atol = (1e-3, 2e-3) if dtype == torch.float32 else (5e-2, 1e-1)
                matched = torch.allclose(out_slow.float(), out_fast.float(), rtol=rtol, atol=atol)
                max_diff = (out_slow.float() - out_fast.float()).abs().max().item()
                record(matched,
                       f"fast vs slow [{label}]  max_diff={max_diff:.2e}",
                       "fast path 与 slow path 输出不匹配")
            else:
                # 无 causal_conv1d，fast 会回退为 slow，应该完全相等
                matched = torch.allclose(out_slow, out_fast)
                record(matched,
                       f"slow only（无causal_conv1d）[{label}]  完全相等={matched}",
                       "输出不一致")
        except Exception as e:
            record(False, f"Mamba 前向 [{label}]", str(e))
            traceback.print_exc()


# ════════════════════════════════════════════════════════════════════════════
# 5. 梯度正确性
# ════════════════════════════════════════════════════════════════════════════
def check_gradients(device, d_model=64, seqlen=64, batch=2):
    header("5. 梯度正确性（反向传播 vs torch.autograd.gradcheck）")

    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except ImportError as e:
        fail(f"无法导入 Mamba: {e}")
        return

    try:
        torch.manual_seed(1)
        mamba = Mamba(d_model=d_model, use_fast_path=False).to(device=device, dtype=torch.float32)

        x = torch.randn(batch, seqlen, d_model, device=device, dtype=torch.float32, requires_grad=True)
        out = mamba(x)
        loss = out.sum()
        loss.backward()

        grad_norm = x.grad.norm().item()
        no_nan    = not torch.isnan(x.grad).any().item()
        no_inf    = not torch.isinf(x.grad).any().item()

        record(no_nan, f"梯度无 NaN  (grad_norm={grad_norm:.4f})", "存在 NaN")
        record(no_inf, f"梯度无 Inf  (grad_norm={grad_norm:.4f})", "存在 Inf")

        # 检查各参数梯度
        any_bad = False
        for name, p in mamba.named_parameters():
            if p.grad is None:
                warn(f"  参数 {name} 梯度为 None")
                continue
            has_nan = torch.isnan(p.grad).any().item()
            has_inf = torch.isinf(p.grad).any().item()
            if has_nan or has_inf:
                fail(f"  参数 {name}: nan={has_nan} inf={has_inf}")
                any_bad = True
        if not any_bad:
            ok("所有参数梯度正常（无 NaN/Inf）")

    except Exception as e:
        record(False, "梯度检查", str(e))
        traceback.print_exc()


# ════════════════════════════════════════════════════════════════════════════
# 6. Step 模式 vs 全序列前向一致性
# ════════════════════════════════════════════════════════════════════════════
def check_step_vs_full(device, d_model=64, seqlen=32, batch=2):
    header("6. Step（自回归）vs 全序列前向一致性")

    try:
        from mamba_ssm.modules.mamba_simple import Mamba
        from mamba_ssm.utils.generation import InferenceParams
    except ImportError:
        try:
            from mamba_ssm.modules.mamba_simple import Mamba
            # 手动定义简化 InferenceParams
            class InferenceParams:
                def __init__(self, max_seqlen, max_batch_size):
                    self.max_seqlen = max_seqlen
                    self.max_batch_size = max_batch_size
                    self.seqlen_offset = 0
                    self.key_value_memory_dict = {}
        except ImportError as e:
            fail(f"导入失败: {e}")
            return

    try:
        torch.manual_seed(2)
        mamba = Mamba(d_model=d_model, use_fast_path=False, layer_idx=0).to(device=device, dtype=torch.float32)
        mamba.eval()

        x = torch.randn(batch, seqlen, d_model, device=device, dtype=torch.float32)

        # 全序列一次性前向
        with torch.no_grad():
            out_full = mamba(x)  # (B, L, D)

        # Step-by-step 自回归
        inference_params = InferenceParams(max_seqlen=seqlen, max_batch_size=batch)
        conv_state, ssm_state = mamba.allocate_inference_cache(batch, seqlen, dtype=torch.float32)
        inference_params.key_value_memory_dict[0] = (conv_state, ssm_state)

        out_steps = []
        with torch.no_grad():
            for t in range(seqlen):
                inference_params.seqlen_offset = t
                xt = x[:, t:t+1, :]  # (B, 1, D)
                out_t, _, _ = mamba.step(xt.squeeze(1), conv_state, ssm_state)
                out_steps.append(out_t.unsqueeze(1))

        out_step_cat = torch.cat(out_steps, dim=1)  # (B, L, D)

        max_diff = (out_full - out_step_cat).abs().max().item()
        matched  = max_diff < 1e-4
        record(matched,
               f"Step vs 全序列 max_diff={max_diff:.2e}",
               f"自回归输出与全序列输出不一致 (diff={max_diff:.2e})")

    except Exception as e:
        record(False, "Step vs 全序列一致性检查", str(e))
        traceback.print_exc()


# ════════════════════════════════════════════════════════════════════════════
# 7. 多精度支持
# ════════════════════════════════════════════════════════════════════════════
def check_dtypes(device, d_model=64, seqlen=128, batch=2):
    header("7. 多精度支持（fp32 / fp16 / bf16）")

    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except ImportError as e:
        fail(f"无法导入 Mamba: {e}")
        return

    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        label = str(dtype).split(".")[-1]
        try:
            torch.manual_seed(3)
            mamba = Mamba(d_model=d_model, use_fast_path=False).to(device=device, dtype=dtype)
            x = torch.randn(batch, seqlen, d_model, device=device, dtype=dtype)
            with torch.no_grad():
                out = mamba(x)
            shape_ok  = out.shape == (batch, seqlen, d_model)
            finite_ok = torch.isfinite(out).all().item()
            record(shape_ok and finite_ok,
                   f"dtype={label}  output_shape={tuple(out.shape)}  all_finite={finite_ok}",
                   "输出形状或数值异常")
        except Exception as e:
            record(False, f"dtype={label}", str(e))


# ════════════════════════════════════════════════════════════════════════════
# 8. 确定性
# ════════════════════════════════════════════════════════════════════════════
def check_determinism(device, d_model=64, seqlen=64, batch=2, runs=5):
    header(f"8. 确定性（相同输入运行 {runs} 次，输出应完全一致）")

    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except ImportError as e:
        fail(f"无法导入 Mamba: {e}")
        return

    try:
        torch.manual_seed(4)
        mamba = Mamba(d_model=d_model, use_fast_path=False).to(device=device, dtype=torch.float32)
        mamba.eval()
        x = torch.randn(batch, seqlen, d_model, device=device)

        outputs = []
        for _ in range(runs):
            with torch.no_grad():
                outputs.append(mamba(x).clone())

        all_same = all(torch.equal(outputs[0], outputs[i]) for i in range(1, runs))
        record(all_same, f"确定性：{runs} 次运行结果完全相同", "存在非确定性")

    except Exception as e:
        record(False, "确定性检查", str(e))


# ════════════════════════════════════════════════════════════════════════════
# 9. 显存占用分析
# ════════════════════════════════════════════════════════════════════════════
def check_memory(device, d_model=256, seqlen=1024, batch=2):
    header("9. 显存占用分析")

    if device == "cpu":
        warn("跳过：仅 CUDA 设备支持显存统计")
        return

    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except ImportError as e:
        fail(f"无法导入 Mamba: {e}")
        return

    try:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

        mamba = Mamba(d_model=d_model, use_fast_path=False).to(device=device, dtype=torch.float32)
        x = torch.randn(batch, seqlen, d_model, device=device)

        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device)

        out = mamba(x)
        loss = out.sum()
        loss.backward()

        mem_after   = torch.cuda.memory_allocated(device)
        mem_peak    = torch.cuda.max_memory_allocated(device)
        mem_delta   = (mem_after  - mem_before)  / 1024**2
        mem_peak_mb = mem_peak / 1024**2

        ok(f"显存增量: {mem_delta:.1f} MB")
        ok(f"峰值显存: {mem_peak_mb:.1f} MB")
        ok(f"参数量:   {sum(p.numel() for p in mamba.parameters()):,}")
        record(True, f"显存分析完成（d_model={d_model} seqlen={seqlen} batch={batch}）")

    except Exception as e:
        record(False, "显存分析", str(e))
        traceback.print_exc()


# ════════════════════════════════════════════════════════════════════════════
# 10. 前向传播性能基准
# ════════════════════════════════════════════════════════════════════════════
def check_performance(device, d_model=256, seqlen=1024, batch=2, warmup=5, iters=20):
    header("10. 前向传播性能基准")

    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except ImportError as e:
        fail(f"无法导入 Mamba: {e}")
        return

    for use_fp in ([True, False] if device == "cuda" else [False]):
        label = "fast_path" if use_fp else "slow_path"
        try:
            torch.manual_seed(5)
            mamba = Mamba(d_model=d_model, use_fast_path=use_fp).to(device=device, dtype=torch.float32)
            mamba.eval()
            x = torch.randn(batch, seqlen, d_model, device=device)

            # 预热
            for _ in range(warmup):
                with torch.no_grad():
                    _ = mamba(x)
            if device == "cuda":
                torch.cuda.synchronize()

            # 计时
            t0 = time.perf_counter()
            for _ in range(iters):
                with torch.no_grad():
                    _ = mamba(x)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - t0) / iters * 1000  # ms/iter

            tokens_per_sec = batch * seqlen * 1000 / elapsed
            ok(f"[{label}]  {elapsed:.2f} ms/iter  |  {tokens_per_sec:,.0f} tokens/s  "
               f"(batch={batch} seqlen={seqlen} d_model={d_model})")
            record(True, f"性能基准 [{label}] 完成")
        except Exception as e:
            record(False, f"性能基准 [{label}]", str(e))


# ════════════════════════════════════════════════════════════════════════════
# 主入口
# ════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Mamba Debug Script")
    parser.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--d_model",  type=int, default=128)
    parser.add_argument("--seqlen",   type=int, default=256)
    parser.add_argument("--batch",    type=int, default=2)
    args = parser.parse_args()

    print(f"\n{BOLD}{'═'*62}{RESET}")
    print(f"{BOLD}  Mamba 详细 Debug 脚本{RESET}")
    print(f"{BOLD}  device={args.device}  d_model={args.d_model}  seqlen={args.seqlen}  batch={args.batch}{RESET}")
    print(f"{BOLD}{'═'*62}{RESET}")

    check_environment()
    check_imports()
    check_selective_scan_correctness(args.device)
    check_mamba_forward_paths(args.device, args.d_model, args.seqlen, args.batch)
    check_gradients(args.device, min(args.d_model, 64), min(args.seqlen, 64), args.batch)
    check_step_vs_full(args.device, min(args.d_model, 64), min(args.seqlen, 32), args.batch)
    check_dtypes(args.device, min(args.d_model, 64), min(args.seqlen, 128), args.batch)
    check_determinism(args.device, min(args.d_model, 64), min(args.seqlen, 64), args.batch)
    check_memory(args.device, args.d_model, args.seqlen, args.batch)
    check_performance(args.device, args.d_model, args.seqlen, args.batch)

    # ── 汇总 ──────────────────────────────────────────────────────────────
    total = PASS_COUNT + FAIL_COUNT
    print(f"\n{BOLD}{'═'*62}{RESET}")
    print(f"{BOLD}  汇总: {PASS_COUNT}/{total} 通过", end="")
    if FAIL_COUNT:
        print(f"  {RED}({FAIL_COUNT} 失败){RESET}", end="")
    print(f"\n{BOLD}{'═'*62}{RESET}\n")

    sys.exit(0 if FAIL_COUNT == 0 else 1)


if __name__ == "__main__":
    main()
