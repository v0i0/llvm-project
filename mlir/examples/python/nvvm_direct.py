#!/usr/bin/env python3
"""
MLIR Python example using NVVM intrinsics directly.

This example shows how to use NVVM operations directly in Python:
- nvvm.read.ptx.sreg.ntid.x (block dimension / number of threads)
- nvvm.read.ptx.sreg.tid.x (thread ID)
- nvvm.read.ptx.sreg.ctaid.x (block/CTA ID)
- nvvm.read.ptx.sreg.laneid (lane ID within warp)
- nvvm.barrier0 (block-level barrier)
- nvvm.shfl.sync (warp shuffle)

Usage:
    export SUPPORT_LIB=/path/to/build/lib/libmlir_cuda_runtime.so
    python nvvm_direct.py
"""

import numpy as np
import ctypes
from mlir import ir
from mlir import runtime as rt
from mlir.dialects import arith, func, gpu, memref, llvm, nvvm
from mlir.extras import types as T
from mlir import passmanager
from mlir import execution_engine


def build_nvvm_kernel_module():
    """
    Build a GPU module with a kernel that directly uses NVVM intrinsics.

    The kernel demonstrates:
    1. Reading PTX special registers (ntid.x, tid.x, ctaid.x, laneid)
    2. Using nvvm.barrier0 for synchronization
    3. Computing values using these intrinsics
    """
    module = ir.Module.create()
    module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

    i32 = ir.IntegerType.get_signless(32)
    f32 = T.f32()
    index = T.index()

    N = 128
    BLOCK_SIZE = 32  # One warp
    NUM_BLOCKS = N // BLOCK_SIZE

    memref_f32 = ir.MemRefType.get([N], f32)
    unranked_memref = ir.UnrankedMemRefType.get(f32, None)

    # For the kernel, we'll use a memref with GPU address space
    # Address space 1 = global memory in NVVM
    memref_f32_global = ir.MemRefType.get([N], f32)

    with ir.InsertionPoint(module.body):
        # === GPU Module with kernel using NVVM ops directly ===
        gpu_module = gpu.GPUModuleOp("nvvm_kernels")
        gpu_block = gpu_module.bodyRegion.blocks.append()

        with ir.InsertionPoint(gpu_block):
            # Kernel that uses NVVM intrinsics directly
            kernel_type = ir.FunctionType.get([memref_f32_global], [])
            kernel = gpu.GPUFuncOp(
                kernel_type,
                sym_name="nvvm_demo",
                kernel=True,
            )
            kernel_entry = kernel.add_entry_block()

            with ir.InsertionPoint(kernel_entry):
                output = kernel_entry.arguments[0]

                # === Direct NVVM intrinsic calls ===

                # nvvm.read.ptx.sreg.ntid.x - get block dimension (number of threads in block)
                ntid_x = nvvm.read_ptx_sreg_ntid_x(i32)

                # nvvm.read.ptx.sreg.tid.x - get thread ID within block
                tid_x = nvvm.read_ptx_sreg_tid_x(i32)

                # nvvm.read.ptx.sreg.ctaid.x - get block/CTA ID
                ctaid_x = nvvm.read_ptx_sreg_ctaid_x(i32)

                # nvvm.read.ptx.sreg.laneid - get lane ID within warp (0-31)
                lane_id = nvvm.read_ptx_sreg_laneid(i32)

                # Compute global thread ID: ctaid.x * ntid.x + tid.x
                block_offset = arith.muli(ctaid_x, ntid_x)
                global_id = arith.addi(block_offset, tid_x)

                # nvvm.barrier0 - synchronize all threads in block
                nvvm.barrier0()

                # Compute something interesting:
                # result = global_id * 10 + lane_id
                # This shows both the global position and the warp lane
                c10 = arith.constant(i32, 10)
                scaled = arith.muli(global_id, c10)
                result = arith.addi(scaled, lane_id)

                # Convert to float and store
                result_f32 = arith.sitofp(f32, result)

                # Convert global_id to index for memref access
                global_id_idx = arith.index_cast(index, global_id)
                memref.StoreOp(result_f32, output, [global_id_idx])

                gpu.return_([])

        # === Host function ===
        host_type = ir.FunctionType.get([memref_f32], [])
        host_func = func.FuncOp("main", host_type)
        host_func.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        host_entry = host_func.add_entry_block()

        with ir.InsertionPoint(host_entry):
            output = host_entry.arguments[0]

            c1 = arith.constant(index, 1)
            c_num_blocks = arith.constant(index, NUM_BLOCKS)
            c_block_size = arith.constant(index, BLOCK_SIZE)

            # Register for GPU access
            output_unranked = memref.CastOp(unranked_memref, output).result
            gpu.host_register(output_unranked)

            # Launch kernel
            gpu.launch_func(
                kernel=["nvvm_kernels", "nvvm_demo"],
                grid_size=[c_num_blocks, c1, c1],
                block_size=[c_block_size, c1, c1],
                kernel_operands=[output],
            )

            gpu.host_unregister(output_unranked)
            func.ReturnOp([])

    return module, N, BLOCK_SIZE


def build_shfl_example():
    """
    Build a module demonstrating nvvm.shfl.sync (warp shuffle).

    Warp shuffle allows threads within a warp to exchange values
    without going through shared memory.
    """
    module = ir.Module.create()
    module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

    i32 = ir.IntegerType.get_signless(32)
    f32 = T.f32()
    index = T.index()

    N = 32  # One warp
    memref_f32 = ir.MemRefType.get([N], f32)
    unranked_memref = ir.UnrankedMemRefType.get(f32, None)

    with ir.InsertionPoint(module.body):
        gpu_module = gpu.GPUModuleOp("shfl_kernels")
        gpu_block = gpu_module.bodyRegion.blocks.append()

        with ir.InsertionPoint(gpu_block):
            kernel_type = ir.FunctionType.get([memref_f32], [])
            kernel = gpu.GPUFuncOp(
                kernel_type,
                sym_name="shfl_demo",
                kernel=True,
            )
            kernel_entry = kernel.add_entry_block()

            with ir.InsertionPoint(kernel_entry):
                output = kernel_entry.arguments[0]

                # Get thread ID
                tid = nvvm.read_ptx_sreg_tid_x(i32)

                # Full warp mask (all 32 threads participate)
                full_mask = arith.constant(i32, 0xFFFFFFFF)

                # Width for shuffle (32 = full warp)
                width = arith.constant(i32, 32)

                # Shuffle down by 1: each thread gets value from thread+1
                # Thread 0 gets value from thread 1, thread 1 from thread 2, etc.
                c1 = arith.constant(i32, 1)

                # shfl.sync with "down" mode
                # Each thread passes its tid, gets back tid from thread+1
                shuffled = nvvm.shfl_sync(
                    i32,              # result type
                    full_mask,        # thread mask
                    tid,              # value to shuffle
                    c1,               # offset (shuffle down by 1)
                    width,            # mask_and_clamp (width)
                    nvvm.ShflKind.down,  # shuffle kind
                )

                # Result: thread i gets value (i+1) mod 32
                # So output[i] = i+1 for i<31, output[31] = 31
                result_f32 = arith.sitofp(f32, shuffled)

                tid_idx = arith.index_cast(index, tid)
                memref.StoreOp(result_f32, output, [tid_idx])

                gpu.return_([])

        # Host function
        host_type = ir.FunctionType.get([memref_f32], [])
        host_func = func.FuncOp("main_shfl", host_type)
        host_func.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        host_entry = host_func.add_entry_block()

        with ir.InsertionPoint(host_entry):
            output = host_entry.arguments[0]
            c1 = arith.constant(index, 1)
            c32 = arith.constant(index, 32)

            output_unranked = memref.CastOp(unranked_memref, output).result
            gpu.host_register(output_unranked)

            gpu.launch_func(
                kernel=["shfl_kernels", "shfl_demo"],
                grid_size=[c1, c1, c1],
                block_size=[c32, c1, c1],
                kernel_operands=[output],
            )

            gpu.host_unregister(output_unranked)
            func.ReturnOp([])

    return module


def run_nvvm_demo():
    """Run the NVVM intrinsics demo."""
    import os

    support_lib = os.environ.get("SUPPORT_LIB")
    if not support_lib:
        print("ERROR: Set SUPPORT_LIB environment variable")
        return

    shared_libs = [support_lib]
    runner_utils = os.environ.get("RUNNER_UTILS")
    if runner_utils and os.path.exists(runner_utils):
        shared_libs.append(runner_utils)

    with ir.Context(), ir.Location.unknown():
        module, N, BLOCK_SIZE = build_nvvm_kernel_module()

        print("=== Generated MLIR with direct NVVM ops ===")
        print(module)
        print()

        # Lower and run
        pipeline = "builtin.module(gpu-lower-to-nvvm-pipeline{cubin-chip=sm_80})"
        pm = passmanager.PassManager.parse(pipeline)
        pm.run(module.operation)

        engine = execution_engine.ExecutionEngine(
            module, opt_level=2, shared_libs=shared_libs
        )
        engine.initialize()

        output = np.zeros(N, dtype=np.float32)
        ptr = ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(output)))

        engine.invoke("main", ptr)

        print(f"=== Results ===")
        print(f"Output (first 32): {output[:32]}")
        print()

        # Verify: result[i] = i * 10 + (i % 32)
        # Because lane_id = tid % 32, and we have BLOCK_SIZE=32
        expected = np.array([i * 10 + (i % 32) for i in range(N)], dtype=np.float32)
        print(f"Expected (first 32): {expected[:32]}")

        np.testing.assert_allclose(output, expected, rtol=1e-5)
        print("\nSUCCESS: NVVM intrinsics work correctly!")
        print()
        print("Demonstrated NVVM ops:")
        print("  - nvvm.read.ptx.sreg.ntid.x (block dimension)")
        print("  - nvvm.read.ptx.sreg.tid.x (thread ID)")
        print("  - nvvm.read.ptx.sreg.ctaid.x (block ID)")
        print("  - nvvm.read.ptx.sreg.laneid (warp lane ID)")
        print("  - nvvm.barrier0 (block barrier)")


def run_shfl_demo():
    """Run the warp shuffle demo."""
    import os

    support_lib = os.environ.get("SUPPORT_LIB")
    if not support_lib:
        print("ERROR: Set SUPPORT_LIB environment variable")
        return

    shared_libs = [support_lib]

    with ir.Context(), ir.Location.unknown():
        module = build_shfl_example()

        print("=== Warp Shuffle Example ===")
        print(module)
        print()

        pipeline = "builtin.module(gpu-lower-to-nvvm-pipeline{cubin-chip=sm_80})"
        pm = passmanager.PassManager.parse(pipeline)
        pm.run(module.operation)

        engine = execution_engine.ExecutionEngine(
            module, opt_level=2, shared_libs=shared_libs
        )
        engine.initialize()

        output = np.zeros(32, dtype=np.float32)
        ptr = ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(output)))

        engine.invoke("main_shfl", ptr)

        print(f"Output: {output}")
        # shfl.down by 1: thread i gets value from thread i+1
        # thread 31 gets its own value (no wrap)
        expected = np.array([float(i + 1) if i < 31 else 31.0 for i in range(32)], dtype=np.float32)
        print(f"Expected: {expected}")

        np.testing.assert_allclose(output, expected, rtol=1e-5)
        print("\nSUCCESS: nvvm.shfl.sync works!")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--shfl":
        run_shfl_demo()
    else:
        run_nvvm_demo()
