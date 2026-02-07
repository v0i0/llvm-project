#!/usr/bin/env python3
"""
Nested tuples with NVVM intrinsics.

Demonstrates organizing GPU thread info into nested tuple structure:
  tuple<tuple<tid, lane>, tuple<ctaid, ntid>>
       ^-- thread info    ^-- block info

Usage:
    cd build
    export PYTHONPATH=$PWD/tools/mlir/python_packages/mlir_core
    export SUPPORT_LIB=$PWD/lib/libmlir_cuda_runtime.so
    python ../mlir/examples/python/tuple_nested_nvvm.py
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
    Build a module using nested tuples to organize thread info:

    thread_info = tuple<tid, lane_id>
    block_info = tuple<block_id, block_dim>
    all_info = tuple<thread_info, block_info>
    """
    module = ir.Module.create()
    module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

    i32 = ir.IntegerType.get_signless(32)
    index = T.index()

    N = 64
    BLOCK_SIZE = 32

    memref_i32 = ir.MemRefType.get([N], i32)
    unranked_i32 = ir.UnrankedMemRefType.get(i32, None)

    # Nested tuple types
    thread_info_type = ir.TupleType.get_tuple([i32, i32])  # (tid, lane)
    block_info_type = ir.TupleType.get_tuple([i32, i32])   # (ctaid, ntid)
    all_info_type = ir.TupleType.get_tuple([thread_info_type, block_info_type])

    with ir.InsertionPoint(module.body):
        # === GPU Kernel ===
        gpu_module = gpu.GPUModuleOp("kernels")
        gpu_block = gpu_module.bodyRegion.blocks.append()

        with ir.InsertionPoint(gpu_block):
            # 4 outputs: tid, lane, ctaid, ntid
            kernel_type = ir.FunctionType.get(
                [memref_i32, memref_i32, memref_i32, memref_i32], []
            )
            kernel = gpu.GPUFuncOp(
                kernel_type,
                sym_name="nested_tuple_kernel",
                kernel=True,
            )
            entry = kernel.add_entry_block()

            with ir.InsertionPoint(entry):
                out_tid, out_lane, out_ctaid, out_ntid = entry.arguments

                # === Get thread info via NVVM intrinsics ===
                tid = nvvm.read_ptx_sreg_tid_x(i32)
                lane = nvvm.read_ptx_sreg_laneid(i32)
                ctaid = nvvm.read_ptx_sreg_ctaid_x(i32)
                ntid = nvvm.read_ptx_sreg_ntid_x(i32)

                # Compute global index
                global_idx = arith.addi(arith.muli(ctaid, ntid), tid)
                idx = arith.index_cast(index, global_idx)

                # === Pack into nested tuples ===
                # thread_info = (tid, lane)
                thread_info = tuple_dialect.PackOp(thread_info_type, [tid, lane])

                # block_info = (ctaid, ntid)
                block_info = tuple_dialect.PackOp(block_info_type, [ctaid, ntid])

                # all_info = (thread_info, block_info)
                all_info = tuple_dialect.PackOp(
                    all_info_type,
                    [thread_info.result, block_info.result]
                )

                # === Unpack nested structure ===
                # First level: get thread_info and block_info tuples
                unpacked_outer = tuple_dialect.UnpackOp(
                    [thread_info_type, block_info_type],
                    all_info.result
                )

                # Second level: unpack thread_info
                unpacked_thread = tuple_dialect.UnpackOp(
                    [i32, i32],
                    unpacked_outer.results[0]
                )

                # Second level: unpack block_info
                unpacked_block = tuple_dialect.UnpackOp(
                    [i32, i32],
                    unpacked_outer.results[1]
                )

                # Store all values
                memref.StoreOp(unpacked_thread.results[0], out_tid, [idx])   # tid
                memref.StoreOp(unpacked_thread.results[1], out_lane, [idx])  # lane
                memref.StoreOp(unpacked_block.results[0], out_ctaid, [idx])  # ctaid
                memref.StoreOp(unpacked_block.results[1], out_ntid, [idx])   # ntid

                nvvm.barrier0()
                gpu.return_([])

        # === Host function ===
        host_type = ir.FunctionType.get(
            [memref_i32, memref_i32, memref_i32, memref_i32], []
        )
        host_func = func.FuncOp("main", host_type)
        host_func.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        host_entry = host_func.add_entry_block()

        with ir.InsertionPoint(host_entry):
            out_tid, out_lane, out_ctaid, out_ntid = host_entry.arguments

            c1 = arith.constant(index, 1)
            c2 = arith.constant(index, N // BLOCK_SIZE)
            c_bs = arith.constant(index, BLOCK_SIZE)

            # Register arrays
            for arr in [out_tid, out_lane, out_ctaid, out_ntid]:
                unranked = memref.CastOp(unranked_i32, arr).result
                gpu.host_register(unranked)

            # Launch kernel
            gpu.launch_func(
                kernel=["kernels", "nested_tuple_kernel"],
                grid_size=[c2, c1, c1],
                block_size=[c_bs, c1, c1],
                kernel_operands=[out_tid, out_lane, out_ctaid, out_ntid],
            )

            # Unregister
            for arr in [out_tid, out_lane, out_ctaid, out_ntid]:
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

        print("=== Generated MLIR with nested tuple operations ===")
        print(module)
        print()

        if not support_lib:
            print("Set SUPPORT_LIB to run on GPU")
            return

        # Lower to NVVM
        pipeline = "builtin.module(gpu-lower-to-nvvm-pipeline{cubin-chip=sm_80})"
        pm = passmanager.PassManager.parse(pipeline)
        pm.run(module.operation)

        # Run
        engine = execution_engine.ExecutionEngine(
            module, opt_level=2, shared_libs=[support_lib]
        )
        engine.initialize()

        # Prepare output arrays
        out_tid = np.zeros(N, dtype=np.int32)
        out_lane = np.zeros(N, dtype=np.int32)
        out_ctaid = np.zeros(N, dtype=np.int32)
        out_ntid = np.zeros(N, dtype=np.int32)

        ptrs = [
            ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(arr)))
            for arr in [out_tid, out_lane, out_ctaid, out_ntid]
        ]

        engine.invoke("main", *ptrs)

        print("=== Results (nested tuple structure) ===")
        print()
        print("all_info = tuple<thread_info, block_info>")
        print("  thread_info = tuple<tid, lane_id>")
        print("  block_info = tuple<block_id, block_dim>")
        print()
        print("Idx  | thread_info    | block_info")
        print("     | (tid, lane)    | (ctaid, ntid)")
        print("-" * 45)
        for i in range(min(8, N)):
            print(f" {i:3d} | ({out_tid[i]:2d}, {out_lane[i]:2d})        | ({out_ctaid[i]}, {out_ntid[i]})")
        print(f" ... ({N - 8} more)")
        print()

        # Verify
        expected_tid = np.array([i % BLOCK_SIZE for i in range(N)], dtype=np.int32)
        expected_lane = np.array([i % 32 for i in range(N)], dtype=np.int32)
        expected_ctaid = np.array([i // BLOCK_SIZE for i in range(N)], dtype=np.int32)
        expected_ntid = np.full(N, BLOCK_SIZE, dtype=np.int32)

        np.testing.assert_array_equal(out_tid, expected_tid)
        np.testing.assert_array_equal(out_lane, expected_lane)
        np.testing.assert_array_equal(out_ctaid, expected_ctaid)
        np.testing.assert_array_equal(out_ntid, expected_ntid)

        print("SUCCESS! Nested tuples work correctly with NVVM.")


if __name__ == "__main__":
    main()
