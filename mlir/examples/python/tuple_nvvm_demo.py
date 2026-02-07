#!/usr/bin/env python3
"""
Demo combining tuple-like patterns with NVVM.

Since we don't have a real tuple dialect built, this demonstrates
the *pattern* of how tuples would work - using Python to track
grouped values that get lowered to individual SSA values.

The kernel returns multiple values (simulating a tuple) which are
then used on the host side.

Usage:
    export SUPPORT_LIB=/path/to/build/lib/libmlir_cuda_runtime.so
    python tuple_nvvm_demo.py
"""

import numpy as np
import ctypes
from dataclasses import dataclass
from typing import List

from mlir import ir
from mlir import runtime as rt
from mlir.dialects import arith, func, gpu, memref, nvvm, llvm
from mlir.extras import types as T
from mlir import passmanager
from mlir import execution_engine


# =============================================================================
# Python-side tuple abstraction
# =============================================================================

@dataclass
class TupleValue:
    """
    Represents a tuple as a group of SSA values.

    In a real tuple dialect, this would be a single !tuple.tuple<...> typed value.
    Here we simulate it by tracking multiple values together.
    """
    values: List[ir.Value]

    def __getitem__(self, idx: int) -> ir.Value:
        return self.values[idx]

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    @property
    def types(self) -> List[ir.Type]:
        return [v.type for v in self.values]


def tuple_pack(*values: ir.Value) -> TupleValue:
    """Pack values into a tuple."""
    return TupleValue(values=list(values))


def tuple_get(t: TupleValue, idx: int) -> ir.Value:
    """Get element at index."""
    return t.values[idx]


def tuple_unpack(t: TupleValue) -> List[ir.Value]:
    """Unpack all elements."""
    return list(t.values)


# =============================================================================
# NVVM kernel that "returns" a tuple (multiple values via output arrays)
# =============================================================================

def build_module():
    """
    Build a module where the kernel computes multiple values per thread,
    conceptually returning a "tuple" of (thread_id, lane_id, block_dim).

    These are stored in separate output arrays, simulating what a tuple
    dialect would enable more elegantly.
    """
    module = ir.Module.create()
    module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

    i32 = ir.IntegerType.get_signless(32)
    f32 = T.f32()
    index = T.index()

    N = 64  # Total threads
    BLOCK_SIZE = 32

    memref_i32 = ir.MemRefType.get([N], i32)
    memref_f32 = ir.MemRefType.get([N], f32)
    unranked_i32 = ir.UnrankedMemRefType.get(i32, None)
    unranked_f32 = ir.UnrankedMemRefType.get(f32, None)

    with ir.InsertionPoint(module.body):
        # === GPU Kernel ===
        gpu_module = gpu.GPUModuleOp("kernels")
        gpu_block = gpu_module.bodyRegion.blocks.append()

        with ir.InsertionPoint(gpu_block):
            # Kernel takes 3 output arrays - simulating tuple<i32, i32, i32> return
            kernel_type = ir.FunctionType.get(
                [memref_i32, memref_i32, memref_i32], []
            )
            kernel = gpu.GPUFuncOp(
                kernel_type,
                sym_name="compute_tuple",
                kernel=True,
            )
            entry = kernel.add_entry_block()

            with ir.InsertionPoint(entry):
                out_tid, out_lane, out_bdim = entry.arguments

                # === Use NVVM intrinsics directly ===
                tid = nvvm.read_ptx_sreg_tid_x(i32)
                ctaid = nvvm.read_ptx_sreg_ctaid_x(i32)
                ntid = nvvm.read_ptx_sreg_ntid_x(i32)  # Block dimension
                laneid = nvvm.read_ptx_sreg_laneid(i32)

                # Compute global index
                global_idx = arith.addi(
                    arith.muli(ctaid, ntid),
                    tid
                )
                global_idx_idx = arith.index_cast(index, global_idx)

                # === Conceptually: return tuple(tid, laneid, ntid) ===
                # In practice: store to separate output arrays

                # This is what tuple.pack would capture:
                result_tuple = tuple_pack(tid, laneid, ntid)

                # Store each element (simulates returning a tuple)
                memref.StoreOp(tuple_get(result_tuple, 0), out_tid, [global_idx_idx])
                memref.StoreOp(tuple_get(result_tuple, 1), out_lane, [global_idx_idx])
                memref.StoreOp(tuple_get(result_tuple, 2), out_bdim, [global_idx_idx])

                nvvm.barrier0()
                gpu.return_([])

        # === Host function ===
        host_type = ir.FunctionType.get(
            [memref_i32, memref_i32, memref_i32], []
        )
        host_func = func.FuncOp("main", host_type)
        host_func.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        host_entry = host_func.add_entry_block()

        with ir.InsertionPoint(host_entry):
            out_tid, out_lane, out_bdim = host_entry.arguments

            c1 = arith.constant(index, 1)
            c2 = arith.constant(index, N // BLOCK_SIZE)
            c_bs = arith.constant(index, BLOCK_SIZE)

            # Register arrays
            for arr, unranked_type in [
                (out_tid, unranked_i32),
                (out_lane, unranked_i32),
                (out_bdim, unranked_i32),
            ]:
                unranked = memref.CastOp(unranked_type, arr).result
                gpu.host_register(unranked)

            # Launch kernel
            gpu.launch_func(
                kernel=["kernels", "compute_tuple"],
                grid_size=[c2, c1, c1],
                block_size=[c_bs, c1, c1],
                kernel_operands=[out_tid, out_lane, out_bdim],
            )

            # Unregister
            for arr, unranked_type in [
                (out_tid, unranked_i32),
                (out_lane, unranked_i32),
                (out_bdim, unranked_i32),
            ]:
                unranked = memref.CastOp(unranked_type, arr).result
                gpu.host_unregister(unranked)

            func.ReturnOp([])

    return module, N, BLOCK_SIZE


def run_demo():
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
        module, N, BLOCK_SIZE = build_module()

        print("=== Generated MLIR ===")
        print(module)
        print()

        # Lower to NVVM
        pipeline = "builtin.module(gpu-lower-to-nvvm-pipeline{cubin-chip=sm_80})"
        pm = passmanager.PassManager.parse(pipeline)
        pm.run(module.operation)

        # Run
        engine = execution_engine.ExecutionEngine(
            module, opt_level=2, shared_libs=shared_libs
        )
        engine.initialize()

        # Prepare output arrays (conceptually: 3-tuple per thread)
        out_tid = np.zeros(N, dtype=np.int32)
        out_lane = np.zeros(N, dtype=np.int32)
        out_bdim = np.zeros(N, dtype=np.int32)

        ptrs = [
            ctypes.pointer(ctypes.pointer(rt.get_ranked_memref_descriptor(arr)))
            for arr in [out_tid, out_lane, out_bdim]
        ]

        engine.invoke("main", *ptrs)

        print("=== Results (conceptually: array of tuples) ===")
        print()

        # Display as if they were tuples
        print("Thread | (tid_in_block, lane_id, block_dim)")
        print("-" * 45)
        for i in range(min(16, N)):
            # Conceptually: result[i] = tuple(tid, lane, bdim)
            t = tuple_pack(
                out_tid[i],   # Would be tuple_get(result[i], 0)
                out_lane[i],  # Would be tuple_get(result[i], 1)
                out_bdim[i],  # Would be tuple_get(result[i], 2)
            )
            print(f"  {i:4d} | ({out_tid[i]:2d}, {out_lane[i]:2d}, {out_bdim[i]:2d})")

        if N > 16:
            print(f"  ... ({N - 16} more)")

        print()

        # Verify
        expected_tid = np.array([i % BLOCK_SIZE for i in range(N)], dtype=np.int32)
        expected_lane = np.array([i % 32 for i in range(N)], dtype=np.int32)  # Lane within warp
        expected_bdim = np.full(N, BLOCK_SIZE, dtype=np.int32)

        np.testing.assert_array_equal(out_tid, expected_tid)
        np.testing.assert_array_equal(out_lane, expected_lane)
        np.testing.assert_array_equal(out_bdim, expected_bdim)

        print("SUCCESS!")
        print()
        print("This demo shows the *pattern* of tuple returns:")
        print("  - Kernel conceptually returns tuple<tid, lane_id, block_dim>")
        print("  - Currently: stored in 3 separate arrays")
        print("  - With tuple dialect: could be !tuple.tuple<i32, i32, i32>")
        print()
        print("NVVM intrinsics used:")
        print("  - nvvm.read.ptx.sreg.tid.x")
        print("  - nvvm.read.ptx.sreg.laneid")
        print("  - nvvm.read.ptx.sreg.ntid.x")
        print("  - nvvm.barrier0")


if __name__ == "__main__":
    run_demo()
