#!/usr/bin/env python3
"""
Combined Example: IConst + NVVM + Nested Tuples

This example demonstrates combining:
1. IConst dialect - type-level integer constants
2. NVVM dialect - GPU intrinsics
3. Nested tuples - mixed constant and runtime values

Key patterns shown:
- Tuples mixing iconst (compile-time) and runtime values
- GPU thread/block configuration with type-level constants
- Matrix tile computations with compile-time dimensions
- Nested structures for GPU kernel parameters

Usage:
    cd build
    export PYTHONPATH=$PWD/tools/mlir/python_packages/mlir_core
    python ../mlir/examples/python/iconst_nvvm_tuple_combined.py
"""

from mlir import ir
from mlir.dialects import func, arith, scf, memref


def main():
    with ir.Context() as ctx, ir.Location.unknown():
        # Load all required dialects
        from mlir.dialects import iconst, nvvm
        from mlir.dialects import tuple as tuple_dialect

        print("=" * 70)
        print("Combined Example: IConst + NVVM + Nested Tuples")
        print("=" * 70)
        print()

        # =====================================================================
        # 1. GPU Thread Configuration with Mixed Constant/Runtime Values
        # =====================================================================
        print("1. GPU THREAD CONFIGURATION")
        print("-" * 50)
        print("""
Pattern: Tuple containing both compile-time constants (iconst)
and runtime values (from NVVM intrinsics)

tuple<
    !iconst.val<256 : index>,  // compile-time: block size
    index,                      // runtime: thread ID
    index                       // runtime: block ID
>
""")

        gpu_config_ir = """
        module {
            // GPU kernel configuration mixing compile-time and runtime values
            func.func @gpu_thread_info() ->
                tuple<!iconst.val<256 : index>, index, index> {

                // Compile-time constant: block size (known at compile time)
                %block_size = iconst.constant : !iconst.val<256 : index>

                // Runtime values: thread and block IDs (known only at runtime)
                %tid = nvvm.read.ptx.sreg.tid.x : i32
                %bid = nvvm.read.ptx.sreg.ctaid.x : i32

                // Convert to index
                %tid_idx = arith.index_cast %tid : i32 to index
                %bid_idx = arith.index_cast %bid : i32 to index

                // Pack into tuple: (compile-time block size, runtime tid, runtime bid)
                %config = tuple.pack %block_size, %tid_idx, %bid_idx
                    : (!iconst.val<256 : index>, index, index)
                    -> tuple<!iconst.val<256 : index>, index, index>

                return %config : tuple<!iconst.val<256 : index>, index, index>
            }

            // Compute global thread ID using mixed tuple
            func.func @compute_global_id() -> index {
                // Get the config tuple
                %block_size_const = iconst.constant : !iconst.val<256 : index>
                %tid = nvvm.read.ptx.sreg.tid.x : i32
                %bid = nvvm.read.ptx.sreg.ctaid.x : i32
                %tid_idx = arith.index_cast %tid : i32 to index
                %bid_idx = arith.index_cast %bid : i32 to index

                %config = tuple.pack %block_size_const, %tid_idx, %bid_idx
                    : (!iconst.val<256 : index>, index, index)
                    -> tuple<!iconst.val<256 : index>, index, index>

                // Extract values
                %bs_iconst = tuple.get %config[0]
                    : tuple<!iconst.val<256 : index>, index, index>
                    -> !iconst.val<256 : index>
                %thread_id = tuple.get %config[1]
                    : tuple<!iconst.val<256 : index>, index, index>
                    -> index
                %block_id = tuple.get %config[2]
                    : tuple<!iconst.val<256 : index>, index, index>
                    -> index

                // Convert iconst to runtime value
                %block_size = iconst.value %bs_iconst
                    : !iconst.val<256 : index> -> index

                // global_id = block_id * block_size + thread_id
                %offset = arith.muli %block_id, %block_size : index
                %global_id = arith.addi %offset, %thread_id : index

                return %global_id : index
            }
        }
        """
        m1 = ir.Module.parse(gpu_config_ir)
        print(m1)
        print()

        # =====================================================================
        # 2. Nested Tuples: Tile Configuration with Compile-Time Dimensions
        # =====================================================================
        print("2. NESTED TUPLES: TILE CONFIGURATION")
        print("-" * 50)
        print("""
Pattern: Nested tuple with compile-time tile dimensions and runtime data

outer_tuple<
    tile_dims: tuple<!iconst.val<32:index>, !iconst.val<32:index>>,
    tile_data: tuple<index, index, f32>  // runtime: row, col, value
>
""")

        tile_config_ir = """
        module {
            // Tile configuration with compile-time dimensions
            func.func @create_tile_config(%row: index, %col: index, %val: f32) ->
                tuple<
                    tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>,
                    tuple<index, index, f32>
                > {

                // Compile-time tile dimensions (32x32)
                %tile_rows = iconst.constant : !iconst.val<32 : index>
                %tile_cols = iconst.constant : !iconst.val<32 : index>
                %tile_dims = tuple.pack %tile_rows, %tile_cols
                    : (!iconst.val<32 : index>, !iconst.val<32 : index>)
                    -> tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>

                // Runtime tile position and value
                %tile_data = tuple.pack %row, %col, %val
                    : (index, index, f32) -> tuple<index, index, f32>

                // Nested tuple combining compile-time and runtime
                %config = tuple.pack %tile_dims, %tile_data
                    : (tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>,
                       tuple<index, index, f32>)
                    -> tuple<
                        tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>,
                        tuple<index, index, f32>
                    >

                return %config : tuple<
                    tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>,
                    tuple<index, index, f32>
                >
            }

            // Extract and use tile configuration
            func.func @use_tile_config(
                %config: tuple<
                    tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>,
                    tuple<index, index, f32>
                >
            ) -> index {
                // Extract nested tuples
                %dims = tuple.get %config[0]
                    : tuple<
                        tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>,
                        tuple<index, index, f32>
                    > -> tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>

                %data = tuple.get %config[1]
                    : tuple<
                        tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>,
                        tuple<index, index, f32>
                    > -> tuple<index, index, f32>

                // Extract compile-time dimensions
                %rows_iconst = tuple.get %dims[0]
                    : tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>
                    -> !iconst.val<32 : index>
                %cols_iconst = tuple.get %dims[1]
                    : tuple<!iconst.val<32 : index>, !iconst.val<32 : index>>
                    -> !iconst.val<32 : index>

                // Extract runtime position
                %row = tuple.get %data[0] : tuple<index, index, f32> -> index
                %col = tuple.get %data[1] : tuple<index, index, f32> -> index

                // Convert iconst to value for computation
                %tile_cols = iconst.value %cols_iconst
                    : !iconst.val<32 : index> -> index

                // Compute linear index: row * cols + col
                %offset = arith.muli %row, %tile_cols : index
                %linear_idx = arith.addi %offset, %col : index

                return %linear_idx : index
            }
        }
        """
        m2 = ir.Module.parse(tile_config_ir)
        print(m2)
        print()

        # =====================================================================
        # 3. NVVM Matrix Operations with Type-Level Dimensions
        # =====================================================================
        print("3. MATRIX OPERATIONS WITH ICONST DIMENSIONS")
        print("-" * 50)
        print("""
Pattern: Matrix multiply configuration with compile-time dimensions
and runtime tensor core operations

matrix_config<
    dims: tuple<!iconst.val<16:index>, !iconst.val<16:index>, !iconst.val<16:index>>,
    warp_info: tuple<i32, i32>  // runtime: lane_id, warp_id
>
""")

        matrix_ir = """
        module {
            // Matrix configuration for tensor core operations
            // Using 16x16x16 tile size (common for WMMA)
            func.func @matrix_tile_config() ->
                tuple<
                    tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>,
                    tuple<i32, i32>
                > {

                // Compile-time matrix dimensions (M=16, N=16, K=16)
                %m = iconst.constant : !iconst.val<16 : index>
                %n = iconst.constant : !iconst.val<16 : index>
                %k = iconst.constant : !iconst.val<16 : index>
                %dims = tuple.pack %m, %n, %k
                    : (!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>)
                    -> tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>

                // Runtime warp information
                %lane_id = nvvm.read.ptx.sreg.laneid : i32
                %tid = nvvm.read.ptx.sreg.tid.x : i32
                %c32 = arith.constant 32 : i32
                %warp_id = arith.divsi %tid, %c32 : i32

                %warp_info = tuple.pack %lane_id, %warp_id
                    : (i32, i32) -> tuple<i32, i32>

                // Combined configuration
                %config = tuple.pack %dims, %warp_info
                    : (tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>,
                       tuple<i32, i32>)
                    -> tuple<
                        tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>,
                        tuple<i32, i32>
                    >

                return %config : tuple<
                    tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>,
                    tuple<i32, i32>
                >
            }

            // Compute element responsibility for a warp lane
            func.func @compute_lane_elements(
                %config: tuple<
                    tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>,
                    tuple<i32, i32>
                >
            ) -> tuple<index, index> {
                // Extract dimensions
                %dims = tuple.get %config[0]
                    : tuple<
                        tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>,
                        tuple<i32, i32>
                    > -> tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>

                %warp_info = tuple.get %config[1]
                    : tuple<
                        tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>,
                        tuple<i32, i32>
                    > -> tuple<i32, i32>

                // Get compile-time N dimension
                %n_iconst = tuple.get %dims[1]
                    : tuple<!iconst.val<16 : index>, !iconst.val<16 : index>, !iconst.val<16 : index>>
                    -> !iconst.val<16 : index>
                %n = iconst.value %n_iconst : !iconst.val<16 : index> -> index

                // Get runtime lane_id
                %lane_id = tuple.get %warp_info[0] : tuple<i32, i32> -> i32
                %lane_idx = arith.index_cast %lane_id : i32 to index

                // Compute row and column for this lane (simplified mapping)
                // row = lane_id / N, col = lane_id % N
                %row = arith.divui %lane_idx, %n : index
                %col = arith.remui %lane_idx, %n : index

                %result = tuple.pack %row, %col
                    : (index, index) -> tuple<index, index>

                return %result : tuple<index, index>
            }
        }
        """
        m3 = ir.Module.parse(matrix_ir)
        print(m3)
        print()

        # =====================================================================
        # 4. Complete GPU Kernel Parameter Structure
        # =====================================================================
        print("4. COMPLETE GPU KERNEL PARAMETER STRUCTURE")
        print("-" * 50)
        print("""
Pattern: Deeply nested structure for GPU kernel configuration

kernel_params<
    grid_config: tuple<
        block_dims: tuple<!iconst.val<256:index>>,  // compile-time
        grid_dims: tuple<index, index>               // runtime
    >,
    data_config: tuple<
        buffer_size: !iconst.val<1024:index>,       // compile-time
        ptr: memref<1024xf32>,                       // runtime
        scale: f32                                   // runtime
    >
>
""")

        kernel_params_ir = """
        module {
            // Complete kernel parameter structure
            func.func @create_kernel_params(
                %grid_x: index,
                %grid_y: index,
                %buffer: memref<1024xf32>,
                %scale: f32
            ) -> tuple<
                    tuple<
                        tuple<!iconst.val<256 : index>>,
                        tuple<index, index>
                    >,
                    tuple<
                        !iconst.val<1024 : index>,
                        memref<1024xf32>,
                        f32
                    >
                > {

                // === Grid Configuration ===
                // Compile-time block size
                %block_size = iconst.constant : !iconst.val<256 : index>
                %block_dims = tuple.pack %block_size
                    : (!iconst.val<256 : index>)
                    -> tuple<!iconst.val<256 : index>>

                // Runtime grid dimensions
                %grid_dims = tuple.pack %grid_x, %grid_y
                    : (index, index) -> tuple<index, index>

                // Combined grid config
                %grid_config = tuple.pack %block_dims, %grid_dims
                    : (tuple<!iconst.val<256 : index>>, tuple<index, index>)
                    -> tuple<tuple<!iconst.val<256 : index>>, tuple<index, index>>

                // === Data Configuration ===
                // Compile-time buffer size
                %buf_size = iconst.constant : !iconst.val<1024 : index>

                // Combined data config (compile-time size, runtime ptr and scale)
                %data_config = tuple.pack %buf_size, %buffer, %scale
                    : (!iconst.val<1024 : index>, memref<1024xf32>, f32)
                    -> tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>

                // === Complete Parameters ===
                %params = tuple.pack %grid_config, %data_config
                    : (tuple<tuple<!iconst.val<256 : index>>, tuple<index, index>>,
                       tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>)
                    -> tuple<
                        tuple<tuple<!iconst.val<256 : index>>, tuple<index, index>>,
                        tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>
                    >

                return %params : tuple<
                    tuple<tuple<!iconst.val<256 : index>>, tuple<index, index>>,
                    tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>
                >
            }

            // Process a single element using kernel params
            func.func @process_element(
                %params: tuple<
                    tuple<tuple<!iconst.val<256 : index>>, tuple<index, index>>,
                    tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>
                >
            ) -> f32 {
                // Extract data config
                %data_config = tuple.get %params[1]
                    : tuple<
                        tuple<tuple<!iconst.val<256 : index>>, tuple<index, index>>,
                        tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>
                    > -> tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>

                // Extract buffer and scale
                %buffer = tuple.get %data_config[1]
                    : tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>
                    -> memref<1024xf32>
                %scale = tuple.get %data_config[2]
                    : tuple<!iconst.val<1024 : index>, memref<1024xf32>, f32>
                    -> f32

                // Get thread ID for indexing
                %tid = nvvm.read.ptx.sreg.tid.x : i32
                %idx = arith.index_cast %tid : i32 to index

                // Load and scale
                %val = memref.load %buffer[%idx] : memref<1024xf32>
                %result = arith.mulf %val, %scale : f32

                return %result : f32
            }
        }
        """
        m4 = ir.Module.parse(kernel_params_ir)
        print(m4)
        print()

        # =====================================================================
        # 5. Type-Level Arithmetic with Runtime Verification
        # =====================================================================
        print("5. TYPE-LEVEL ARITHMETIC WITH RUNTIME VALUES")
        print("-" * 50)
        print("""
Pattern: Compute with iconst values and verify with runtime

Uses compile-time computation for tile arithmetic,
combined with runtime thread indexing.
""")

        arithmetic_ir = """
        module {
            // Tiling computation: combine iconst arithmetic with NVVM
            func.func @tiled_index_computation() -> tuple<index, index, index> {
                // Compile-time tile dimensions
                %tile_m = iconst.constant : !iconst.val<32 : index>
                %tile_n = iconst.constant : !iconst.val<32 : index>

                // Compile-time computation: tile area = 32 * 32 = 1024
                %tile_area = iconst.mul %tile_m, %tile_n
                    : !iconst.val<32 : index>, !iconst.val<32 : index>
                    -> !iconst.val<1024 : index>

                // Compile-time computation: elements per thread = 1024 / 256 = 4
                %threads_per_block = iconst.constant : !iconst.val<256 : index>
                %elements_per_thread = iconst.div %tile_area, %threads_per_block
                    : !iconst.val<1024 : index>, !iconst.val<256 : index>
                    -> !iconst.val<4 : index>

                // Extract compile-time values
                %tile_size = iconst.value %tile_area : !iconst.val<1024 : index> -> index
                %elems = iconst.value %elements_per_thread : !iconst.val<4 : index> -> index

                // Runtime: get thread ID
                %tid = nvvm.read.ptx.sreg.tid.x : i32
                %tid_idx = arith.index_cast %tid : i32 to index

                // Compute this thread's starting element
                %start_elem = arith.muli %tid_idx, %elems : index

                // Return: (tile_size, elements_per_thread, start_element)
                %result = tuple.pack %tile_size, %elems, %start_elem
                    : (index, index, index) -> tuple<index, index, index>

                return %result : tuple<index, index, index>
            }

            // Verify dimensions match at runtime (debug helper)
            func.func @verify_tile_dims(
                %expected_m: !iconst.val<32 : index>,
                %expected_n: !iconst.val<32 : index>,
                %runtime_m: index,
                %runtime_n: index
            ) -> i1 {
                // Extract compile-time values
                %m = iconst.value %expected_m : !iconst.val<32 : index> -> index
                %n = iconst.value %expected_n : !iconst.val<32 : index> -> index

                // Compare with runtime values
                %m_match = arith.cmpi eq, %m, %runtime_m : index
                %n_match = arith.cmpi eq, %n, %runtime_n : index
                %both_match = arith.andi %m_match, %n_match : i1

                return %both_match : i1
            }
        }
        """
        m5 = ir.Module.parse(arithmetic_ir)
        print(m5)
        print()

        # =====================================================================
        # Summary
        # =====================================================================
        print("=" * 70)
        print("SUMMARY: IConst + NVVM + Nested Tuples")
        print("=" * 70)
        print("""
KEY PATTERNS DEMONSTRATED:

1. MIXED TUPLE TYPES
   tuple<!iconst.val<256:index>, index, index>
   - Combine compile-time constants with runtime values
   - Type system tracks which values are known at compile time

2. NESTED STRUCTURES
   tuple<
       tuple<!iconst.val<M>, !iconst.val<N>>,   // compile-time dims
       tuple<index, index, f32>                  // runtime data
   >
   - Organize related compile-time and runtime data
   - Clear separation of concerns

3. ICONST + NVVM INTEGRATION
   %block_size = iconst.constant : !iconst.val<256 : index>
   %tid = nvvm.read.ptx.sreg.tid.x : i32
   - Compile-time block size for optimization
   - Runtime thread IDs for actual computation

4. TYPE-LEVEL ARITHMETIC
   %area = iconst.mul %m, %n : !iconst.val<32>, !iconst.val<32>
                             -> !iconst.val<1024>
   - Compiler knows the result at compile time
   - Enables static verification and optimization

USE CASES:
   - GPU kernel configuration with known block sizes
   - Matrix operations with compile-time tile dimensions
   - Type-safe buffer sizes with runtime data pointers
   - Tiling computations with static verification
        """)


if __name__ == "__main__":
    main()
