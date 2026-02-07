#!/usr/bin/env python3
"""
MLIR Python example demonstrating NVVM features.

This example shows how GPU dialect operations lower to NVVM intrinsics:
- gpu.block_dim -> nvvm.read.ptx.sreg.ntid.x (block size)
- gpu.block_id -> nvvm.read.ptx.sreg.ctaid.x (block index)
- gpu.thread_id -> nvvm.read.ptx.sreg.tid.x (thread index)

We compute global_id = block_id * block_dim + thread_id manually
to demonstrate these operations.

Usage:
    export SUPPORT_LIB=/path/to/build/lib/libmlir_cuda_runtime.so
    export RUNNER_UTILS=/path/to/build/lib/libmlir_runner_utils.so
    python nvvm_features.py
"""

import numpy as np
import ctypes
from mlir import ir
from mlir import runtime as rt
from mlir.dialects import arith, func, gpu, memref, index as index_dialect
from mlir.extras import types as T
from mlir import passmanager
from mlir import execution_engine


def build_module():
    """
    Build a module that demonstrates NVVM features.

    The kernel computes: output[i] = block_id * block_dim + thread_id
    This is equivalent to global_id, but computed manually to show the ops.
    """
    module = ir.Module.create()
    module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

    f32 = T.f32()
    index = T.index()
    N = 256  # Total elements
    BLOCK_SIZE = 64  # Threads per block
    NUM_BLOCKS = N // BLOCK_SIZE

    memref_type = ir.MemRefType.get([N], f32)
    unranked_memref = ir.UnrankedMemRefType.get(f32, None)

    with ir.InsertionPoint(module.body):
        # Main function
        func_type = ir.FunctionType.get([memref_type], [])
        main_func = func.FuncOp("main", func_type)
        main_func.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        entry = main_func.add_entry_block()

        with ir.InsertionPoint(entry):
            output = entry.arguments[0]

            # Constants for grid/block dimensions
            c1 = arith.constant(index, 1)
            c_num_blocks = arith.constant(index, NUM_BLOCKS)
            c_block_size = arith.constant(index, BLOCK_SIZE)

            # Register memory for GPU access
            output_unranked = memref.CastOp(unranked_memref, output).result
            gpu.host_register(output_unranked)

            # Define kernel body that uses block_dim (which lowers to ntid.x)
            def kernel_body(
                block_x, block_y, block_z,      # block indices (ctaid)
                thread_x, thread_y, thread_z,   # thread indices (tid)
                grid_x, grid_y, grid_z,         # grid dimensions (nctaid)
                block_dim_x, block_dim_y, block_dim_z,  # block dimensions (ntid)
            ):
                # Method 1: Use the block_dim passed as argument (from launch op)
                # This comes from the launch parameters

                # Method 2: Query block_dim dynamically using gpu.block_dim
                # This will lower to nvvm.read.ptx.sreg.ntid.x
                dynamic_block_dim = gpu.block_dim(gpu.Dimension.x)

                # Compute global thread ID manually:
                # global_id = block_id * block_dim + thread_id
                #
                # In NVVM terms:
                #   block_id -> ctaid.x
                #   block_dim -> ntid.x
                #   thread_id -> tid.x

                # block_x is ctaid.x, dynamic_block_dim is ntid.x, thread_x is tid.x
                block_offset = arith.muli(block_x, dynamic_block_dim)
                global_id = arith.addi(block_offset, thread_x)

                # Convert to f32 and store
                # First cast index to i32, then to f32
                global_id_i32 = arith.index_cast(T.i32(), global_id)
                global_id_f32 = arith.sitofp(f32, global_id_i32)

                # Store the global_id as float
                memref.StoreOp(global_id_f32, output, [global_id])

            # Launch kernel: NUM_BLOCKS blocks of BLOCK_SIZE threads
            gpu.launch(
                (c_num_blocks, c1, c1),  # grid size
                (c_block_size, c1, c1),  # block size
            )(kernel_body)

            gpu.host_unregister(output_unranked)
            func.ReturnOp([])

    return module, N


def run_example():
    import os

    support_lib = os.environ.get("SUPPORT_LIB")
    runner_utils = os.environ.get("RUNNER_UTILS")

    if not support_lib:
        print("ERROR: SUPPORT_LIB environment variable not set")
        return

    shared_libs = [support_lib]
    if runner_utils and os.path.exists(runner_utils):
        shared_libs.append(runner_utils)

    with ir.Context(), ir.Location.unknown():
        module, N = build_module()

        print("=== Generated MLIR (GPU dialect) ===")
        print(module)
        print()

        # Lower to NVVM
        print("=== Lowering to NVVM... ===")
        pipeline = "builtin.module(gpu-lower-to-nvvm-pipeline{cubin-chip=sm_80})"
        pm = passmanager.PassManager.parse(pipeline)
        pm.run(module.operation)

        print("=== Lowered MLIR (shows NVVM ops in gpu.binary) ===")
        # The kernel is now compiled to binary, but we can see the host code
        print(module)
        print()

        # Create execution engine
        print("=== Running... ===")
        engine = execution_engine.ExecutionEngine(
            module, opt_level=2, shared_libs=shared_libs
        )
        engine.initialize()

        # Prepare output array
        output = np.zeros(N, dtype=np.float32)
        ptr_output = ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(output)))

        # Run
        engine.invoke("main", ptr_output)

        # Verify: output[i] should equal i (the global thread ID)
        expected = np.arange(N, dtype=np.float32)

        print(f"Output (first 16): {output[:16]}")
        print(f"Expected (first 16): {expected[:16]}")

        np.testing.assert_allclose(output, expected, rtol=1e-5)
        print("SUCCESS: global_id computed correctly using block_dim (ntid.x)!")


def show_nvvm_lowering():
    """
    Show what GPU ops lower to in NVVM without running.
    This demonstrates the mapping from GPU dialect to NVVM intrinsics.
    """
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

        with ir.InsertionPoint(module.body):
            # Create a GPU module with a simple kernel
            gpu_module = gpu.GPUModuleOp("kernels")
            gpu_block = gpu_module.bodyRegion.blocks.append()

            with ir.InsertionPoint(gpu_block):
                # Simple kernel that reads various PTX registers
                kernel_type = ir.FunctionType.get(
                    [ir.MemRefType.get([256], T.i32())], []
                )
                kernel = gpu.GPUFuncOp(
                    kernel_type,
                    sym_name="demo_kernel",
                    kernel=True,
                )
                kernel_entry = kernel.add_entry_block()

                with ir.InsertionPoint(kernel_entry):
                    out = kernel_entry.arguments[0]

                    # These GPU ops will lower to NVVM intrinsics:
                    tid_x = gpu.thread_id(gpu.Dimension.x)    # -> nvvm.read.ptx.sreg.tid.x
                    bid_x = gpu.block_id(gpu.Dimension.x)     # -> nvvm.read.ptx.sreg.ctaid.x
                    bdim_x = gpu.block_dim(gpu.Dimension.x)   # -> nvvm.read.ptx.sreg.ntid.x
                    gdim_x = gpu.grid_dim(gpu.Dimension.x)    # -> nvvm.read.ptx.sreg.nctaid.x

                    # Compute something with them
                    idx = arith.muli(bid_x, bdim_x)
                    idx = arith.addi(idx, tid_x)

                    # Cast to i32 and store
                    idx_i32 = arith.index_cast(T.i32(), idx)
                    memref.StoreOp(idx_i32, out, [idx])

                    gpu.return_([])

        print("=== Before lowering (GPU dialect) ===")
        print(module)
        print()

        # Lower just the GPU module to NVVM (not full pipeline)
        pm = passmanager.PassManager.parse(
            "builtin.module(gpu.module(convert-gpu-to-nvvm,canonicalize))"
        )
        pm.run(module.operation)

        print("=== After lowering to NVVM ===")
        print(module)
        print()
        print("Notice how GPU ops became NVVM intrinsics:")
        print("  gpu.thread_id x  -> nvvm.read.ptx.sreg.tid.x")
        print("  gpu.block_id x   -> nvvm.read.ptx.sreg.ctaid.x")
        print("  gpu.block_dim x  -> nvvm.read.ptx.sreg.ntid.x")
        print("  gpu.grid_dim x   -> nvvm.read.ptx.sreg.nctaid.x")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--show-lowering":
        show_nvvm_lowering()
    else:
        run_example()
