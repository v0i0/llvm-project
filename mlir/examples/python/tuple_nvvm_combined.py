#!/usr/bin/env python3
"""
Combined example: Tuple dialect + NVVM intrinsics.

This demonstrates using the tuple dialect to organize values from NVVM
intrinsics before storing them to memory.

Usage:
    cd build
    export PYTHONPATH=$PWD/tools/mlir/python_packages/mlir_core
    export SUPPORT_LIB=$PWD/lib/libmlir_cuda_runtime.so
    python ../mlir/examples/python/tuple_nvvm_combined.py
"""

import numpy as np
import ctypes
import os

from mlir import ir
from mlir import runtime as rt
from mlir.dialects import arith, func, gpu, memref, nvvm
from mlir.dialects import tuple as tuple_dialect
from mlir.extras import types as T
from mlir import passmanager
from mlir import execution_engine


def build_module():
    """
    Build a module where NVVM intrinsic results are packed into tuples,
    then unpacked for storage.

    The kernel:
    1. Reads thread info via NVVM intrinsics
    2. Packs them into a tuple: tuple<tid, lane_id, block_dim>
    3. Unpacks and stores to output arrays
    """
    module = ir.Module.create()
    module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

    i32 = ir.IntegerType.get_signless(32)
    index = T.index()

    N = 64
    BLOCK_SIZE = 32

    memref_i32 = ir.MemRefType.get([N], i32)
    unranked_i32 = ir.UnrankedMemRefType.get(i32, None)

    with ir.InsertionPoint(module.body):
        # === GPU Kernel ===
        gpu_module = gpu.GPUModuleOp("kernels")
        gpu_block = gpu_module.bodyRegion.blocks.append()

        with ir.InsertionPoint(gpu_block):
            kernel_type = ir.FunctionType.get(
                [memref_i32, memref_i32, memref_i32], []
            )
            kernel = gpu.GPUFuncOp(
                kernel_type,
                sym_name="tuple_kernel",
                kernel=True,
            )
            entry = kernel.add_entry_block()

            with ir.InsertionPoint(entry):
                out_tid, out_lane, out_bdim = entry.arguments

                # === Get thread info via NVVM intrinsics ===
                tid = nvvm.read_ptx_sreg_tid_x(i32)
                ctaid = nvvm.read_ptx_sreg_ctaid_x(i32)
                ntid = nvvm.read_ptx_sreg_ntid_x(i32)
                laneid = nvvm.read_ptx_sreg_laneid(i32)

                # Compute global index
                global_idx = arith.addi(arith.muli(ctaid, ntid), tid)
                idx = arith.index_cast(index, global_idx)

                # === Pack into tuple ===
                # tuple.pack tid, laneid, ntid : (i32, i32, i32) -> tuple<i32, i32, i32>
                tuple_type = ir.TupleType.get_tuple([i32, i32, i32])
                packed = tuple_dialect.PackOp(tuple_type, [tid, laneid, ntid])

                # === Unpack from tuple ===
                # %t0, %t1, %t2 = tuple.unpack %packed : tuple<i32, i32, i32> -> (i32, i32, i32)
                unpacked = tuple_dialect.UnpackOp([i32, i32, i32], packed.result)

                # Store unpacked values
                memref.StoreOp(unpacked.results[0], out_tid, [idx])
                memref.StoreOp(unpacked.results[1], out_lane, [idx])
                memref.StoreOp(unpacked.results[2], out_bdim, [idx])

                nvvm.barrier0()
                gpu.return_([])

        # === Host function ===
        host_type = ir.FunctionType.get([memref_i32, memref_i32, memref_i32], [])
        host_func = func.FuncOp("main", host_type)
        host_func.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        host_entry = host_func.add_entry_block()

        with ir.InsertionPoint(host_entry):
            out_tid, out_lane, out_bdim = host_entry.arguments

            c1 = arith.constant(index, 1)
            c2 = arith.constant(index, N // BLOCK_SIZE)
            c_bs = arith.constant(index, BLOCK_SIZE)

            # Register arrays
            for arr in [out_tid, out_lane, out_bdim]:
                unranked = memref.CastOp(unranked_i32, arr).result
                gpu.host_register(unranked)

            # Launch kernel
            gpu.launch_func(
                kernel=["kernels", "tuple_kernel"],
                grid_size=[c2, c1, c1],
                block_size=[c_bs, c1, c1],
                kernel_operands=[out_tid, out_lane, out_bdim],
            )

            # Unregister
            for arr in [out_tid, out_lane, out_bdim]:
                unranked = memref.CastOp(unranked_i32, arr).result
                gpu.host_unregister(unranked)

            func.ReturnOp([])

    return module, N, BLOCK_SIZE


def main():
    support_lib = os.environ.get("SUPPORT_LIB")
    if not support_lib:
        print("SUPPORT_LIB not set - running in parse-only mode")
        print()

    with ir.Context() as ctx, ir.Location.unknown():
        module, N, BLOCK_SIZE = build_module()

        print("=== Generated MLIR with tuple operations ===")
        print(module)
        print()

        if not support_lib:
            print("Set SUPPORT_LIB to run on GPU")
            return

        # Lower to NVVM
        pipeline = "builtin.module(gpu-lower-to-nvvm-pipeline{cubin-chip=sm_80})"
        pm = passmanager.PassManager.parse(pipeline)
        pm.run(module.operation)

        print("=== After lowering (tuple ops eliminated) ===")
        # The tuple.pack/unpack should be folded away
        print(module)
        print()

        # Run
        engine = execution_engine.ExecutionEngine(
            module, opt_level=2, shared_libs=[support_lib]
        )
        engine.initialize()

        # Prepare output arrays
        out_tid = np.zeros(N, dtype=np.int32)
        out_lane = np.zeros(N, dtype=np.int32)
        out_bdim = np.zeros(N, dtype=np.int32)

        ptrs = [
            ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(arr)))
            for arr in [out_tid, out_lane, out_bdim]
        ]

        engine.invoke("main", *ptrs)

        print("=== Results ===")
        print("Thread | (tid_in_block, lane_id, block_dim)")
        print("-" * 45)
        for i in range(min(8, N)):
            print(f"  {i:4d} | ({out_tid[i]:2d}, {out_lane[i]:2d}, {out_bdim[i]:2d})")
        print(f"  ... ({N - 8} more)")
        print()

        # Verify
        expected_tid = np.array([i % BLOCK_SIZE for i in range(N)], dtype=np.int32)
        expected_lane = np.array([i % 32 for i in range(N)], dtype=np.int32)
        expected_bdim = np.full(N, BLOCK_SIZE, dtype=np.int32)

        np.testing.assert_array_equal(out_tid, expected_tid)
        np.testing.assert_array_equal(out_lane, expected_lane)
        np.testing.assert_array_equal(out_bdim, expected_bdim)

        print("SUCCESS! Tuple operations worked correctly with NVVM.")


if __name__ == "__main__":
    main()
