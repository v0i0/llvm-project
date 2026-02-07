#!/usr/bin/env python3
"""
Minimal MLIR Python example: GPU kernel via NVVM bindings.

Requirements:
- NVIDIA GPU with CUDA drivers
- MLIR built with -DMLIR_ENABLE_CUDA_RUNNER=ON
- libmlir_cuda_runtime.so and libmlir_runner_utils.so

Usage:
    export PYTHONPATH=/path/to/build/tools/mlir/python_packages/mlir_core
    export SUPPORT_LIB=/path/to/build/lib/libmlir_cuda_runtime.so
    export RUNNER_UTILS=/path/to/build/lib/libmlir_runner_utils.so
    python gpu_vector_add.py
"""

import numpy as np
import ctypes
from mlir import ir
from mlir import runtime as rt
from mlir.dialects import arith, func, gpu, memref
from mlir.extras import types as T
from mlir import passmanager
from mlir import execution_engine


def build_vector_add_module():
    """Build MLIR module with an inline GPU kernel that adds two vectors."""
    module = ir.Module.create()

    # Mark as GPU container module
    module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

    # Types
    f32 = T.f32()
    index = T.index()
    N = 64
    memref_1d = ir.MemRefType.get([N], f32)
    unranked_memref = ir.UnrankedMemRefType.get(f32, None)

    with ir.InsertionPoint(module.body):
        # === Main function with inline GPU launch ===
        host_type = ir.FunctionType.get([memref_1d, memref_1d, memref_1d], [])
        host_func = func.FuncOp("main", host_type)
        # Required for ExecutionEngine to find the function
        host_func.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        host_block = host_func.add_entry_block()

        with ir.InsertionPoint(host_block):
            a, b, c = host_block.arguments

            # Constants
            c1 = arith.constant(index, 1)
            c64 = arith.constant(index, N)

            # Cast to unranked memref for host_register
            a_unranked = memref.CastOp(unranked_memref, a).result
            b_unranked = memref.CastOp(unranked_memref, b).result
            c_unranked = memref.CastOp(unranked_memref, c).result

            # Register host memory for GPU access
            gpu.host_register(a_unranked)
            gpu.host_register(b_unranked)
            gpu.host_register(c_unranked)

            # Inline GPU launch: 1 block of 64 threads
            # gpu.launch takes (grid_size, block_size) tuples and a body builder
            def kernel_body(
                bx, by, bz,  # block indices
                tx, ty, tz,  # thread indices
                grid_x, grid_y, grid_z,  # grid sizes
                block_x, block_y, block_z,  # block sizes
            ):
                # tx is thread_id_x
                a_val = memref.LoadOp(a, [tx]).result
                b_val = memref.LoadOp(b, [tx]).result
                sum_val = arith.addf(a_val, b_val)
                memref.StoreOp(sum_val, c, [tx])

            gpu.launch((c1, c1, c1), (c64, c1, c1))(kernel_body)

            # Unregister (optional but good practice)
            gpu.host_unregister(a_unranked)
            gpu.host_unregister(b_unranked)
            gpu.host_unregister(c_unranked)

            func.ReturnOp([])

    return module


def compile_and_run(module, shared_libs):
    """Lower to NVVM, JIT compile, and execute."""

    print("=== Lowering to NVVM... ===")
    # Lower GPU dialect -> NVVM -> LLVM
    # Adjust sm_XX for your GPU (sm_70=Volta, sm_80=Ampere, sm_90=Hopper)
    pipeline = "builtin.module(gpu-lower-to-nvvm-pipeline{cubin-chip=sm_80})"
    pm = passmanager.PassManager.parse(pipeline)
    pm.run(module.operation)

    print("=== Lowered MLIR ===")
    print(module)

    # Check if module is valid
    if not module.operation.verify():
        print("ERROR: Module verification failed!")
        return

    print("=== Creating ExecutionEngine... ===")
    print(f"  shared_libs: {shared_libs}")
    # Create JIT execution engine
    engine = execution_engine.ExecutionEngine(
        module, opt_level=2, shared_libs=shared_libs
    )
    # Initialize the execution engine (required for GPU)
    engine.initialize()

    # Prepare input data
    a = np.arange(64, dtype=np.float32)
    b = np.arange(64, dtype=np.float32) * 2
    c = np.zeros(64, dtype=np.float32)

    # Convert to memref descriptors
    ptr_a = ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(a)))
    ptr_b = ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(b)))
    ptr_c = ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(c)))

    print("=== Invoking kernel... ===")
    # Invoke the host function
    engine.invoke("main", ptr_a, ptr_b, ptr_c)

    # Verify results
    expected = a + b
    np.testing.assert_allclose(c, expected, rtol=1e-5)
    print(f"Input a:  {a[:8]}...")
    print(f"Input b:  {b[:8]}...")
    print(f"Output c: {c[:8]}...")
    print("SUCCESS: GPU vector addition works!")


if __name__ == "__main__":
    import os

    # Path to runtime libraries
    support_lib = os.environ.get("SUPPORT_LIB")
    runner_utils = os.environ.get("RUNNER_UTILS")

    if not support_lib:
        print("ERROR: SUPPORT_LIB environment variable not set")
        print("  export SUPPORT_LIB=/path/to/build/lib/libmlir_cuda_runtime.so")
        exit(1)

    print(f"Using SUPPORT_LIB: {support_lib}")
    print(f"Using RUNNER_UTILS: {runner_utils}")

    with ir.Context(), ir.Location.unknown():
        # Build the module
        module = build_vector_add_module()
        print("=== Generated MLIR ===")
        print(module)
        print()

        # Build shared libs list (runner_utils is optional for this example)
        shared_libs = [support_lib]
        if runner_utils and os.path.exists(runner_utils):
            shared_libs.append(runner_utils)

        # Compile and run
        compile_and_run(module, shared_libs)
