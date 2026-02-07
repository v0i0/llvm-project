#!/usr/bin/env python3
"""
IConst Dialect Demo - Type-Level Integer Constants.

The iconst dialect provides types that encode compile-time integer constants,
similar to std::integral_constant<T, V> in C++.

This example shows:
1. Basic iconst type creation and usage
2. Type-level arithmetic operations
3. Integration with nested tuples
4. Extracting SSA values from type-level constants

Usage:
    cd build
    export PYTHONPATH=$PWD/tools/mlir/python_packages/mlir_core
    python ../mlir/examples/python/iconst_dialect_demo.py
"""

from mlir import ir
from mlir.dialects import func, arith


def main():
    with ir.Context() as ctx, ir.Location.unknown():
        # Load the iconst dialect
        from mlir.dialects import iconst

        print("=" * 60)
        print("IConst Dialect Demo: Type-Level Integer Constants")
        print("=" * 60)
        print()

        # =====================================================================
        # 1. Creating IConst Types
        # =====================================================================
        print("1. ICONST TYPES")
        print("-" * 40)

        # Get basic types
        i32 = ir.IntegerType.get_signless(32)
        i64 = ir.IntegerType.get_signless(64)
        idx = ir.IndexType.get()

        # Create iconst.val types using the Python binding
        val_16_i32 = iconst.ValType.get(16, i32)
        val_42_idx = iconst.ValType.get(42, idx)
        val_neg1_i64 = iconst.ValType.get(-1, i64)

        print(f"!iconst.val<16 : i32>   = {val_16_i32}")
        print(f"!iconst.val<42 : index> = {val_42_idx}")
        print(f"!iconst.val<-1 : i64>   = {val_neg1_i64}")
        print()

        # Access type properties
        print("Type properties:")
        print(f"  val_16_i32.value = {val_16_i32.value}")
        print(f"  val_16_i32.integer_type = {val_16_i32.integer_type}")
        print()

        # =====================================================================
        # 2. IConst Operations in MLIR IR
        # =====================================================================
        print("2. ICONST OPERATIONS")
        print("-" * 40)

        iconst_ir = """
        module {
            // Create a type-level constant
            func.func @basic_constant() -> i32 {
                // Create a value of iconst type
                %c16 = iconst.constant : !iconst.val<16 : i32>

                // Extract the integer value from the type
                %x = iconst.value %c16 : !iconst.val<16 : i32> -> i32

                // After canonicalization, this folds to: arith.constant 16 : i32
                return %x : i32
            }

            // Type-level arithmetic
            func.func @type_level_arithmetic() -> i32 {
                %a = iconst.constant : !iconst.val<10 : i32>
                %b = iconst.constant : !iconst.val<6 : i32>

                // Type-level addition: 10 + 6 = 16
                // Note: the result type must be correct!
                %sum = iconst.add %a, %b : !iconst.val<10 : i32>, !iconst.val<6 : i32>
                                         -> !iconst.val<16 : i32>

                // Extract the value
                %result = iconst.value %sum : !iconst.val<16 : i32> -> i32
                return %result : i32
            }

            // Type-level multiplication
            func.func @multiply_example() -> i32 {
                %a = iconst.constant : !iconst.val<4 : i32>
                %b = iconst.constant : !iconst.val<4 : i32>

                // 4 * 4 = 16
                %prod = iconst.mul %a, %b : !iconst.val<4 : i32>, !iconst.val<4 : i32>
                                          -> !iconst.val<16 : i32>

                %result = iconst.value %prod : !iconst.val<16 : i32> -> i32
                return %result : i32
            }

            // Using index type
            func.func @index_example() -> index {
                %a = iconst.constant : !iconst.val<1024 : index>
                %b = iconst.constant : !iconst.val<256 : index>

                // 1024 - 256 = 768
                %diff = iconst.sub %a, %b : !iconst.val<1024 : index>, !iconst.val<256 : index>
                                          -> !iconst.val<768 : index>

                %result = iconst.value %diff : !iconst.val<768 : index> -> index
                return %result : index
            }

            // Division example
            func.func @division_example() -> i32 {
                %a = iconst.constant : !iconst.val<100 : i32>
                %b = iconst.constant : !iconst.val<10 : i32>

                // 100 / 10 = 10
                %quot = iconst.div %a, %b : !iconst.val<100 : i32>, !iconst.val<10 : i32>
                                          -> !iconst.val<10 : i32>

                %result = iconst.value %quot : !iconst.val<10 : i32> -> i32
                return %result : i32
            }

            // Comparison example
            func.func @comparison_example() -> i1 {
                %a = iconst.constant : !iconst.val<16 : i32>
                %b = iconst.constant : !iconst.val<16 : i32>

                // 16 == 16 -> true (1)
                %eq = iconst.cmp_eq %a, %b : !iconst.val<16 : i32>, !iconst.val<16 : i32>
                                           -> !iconst.val<1 : i1>

                %result = iconst.value %eq : !iconst.val<1 : i1> -> i1
                return %result : i1
            }
        }
        """
        m = ir.Module.parse(iconst_ir)
        print(m)
        print()

        # =====================================================================
        # 3. IConst with Nested Tuples
        # =====================================================================
        print("3. ICONST WITH NESTED TUPLES")
        print("-" * 40)

        # First check if tuple dialect is available
        try:
            from mlir.dialects import tuple as tuple_dialect

            iconst_tuple_ir = """
            module {
                // Pack type-level constants into tuples
                func.func @tuple_of_iconsts() -> tuple<!iconst.val<1 : i32>,
                                                       !iconst.val<2 : i32>,
                                                       !iconst.val<3 : i32>> {
                    %c1 = iconst.constant : !iconst.val<1 : i32>
                    %c2 = iconst.constant : !iconst.val<2 : i32>
                    %c3 = iconst.constant : !iconst.val<3 : i32>

                    // Pack into a tuple
                    %t = tuple.pack %c1, %c2, %c3
                        : (!iconst.val<1 : i32>, !iconst.val<2 : i32>, !iconst.val<3 : i32>)
                        -> tuple<!iconst.val<1 : i32>, !iconst.val<2 : i32>, !iconst.val<3 : i32>>

                    return %t : tuple<!iconst.val<1 : i32>, !iconst.val<2 : i32>, !iconst.val<3 : i32>>
                }

                // Nested tuples with iconst values
                func.func @nested_iconst_tuple() ->
                    tuple<
                        tuple<!iconst.val<10 : i32>, !iconst.val<20 : i32>>,
                        tuple<!iconst.val<30 : i32>, !iconst.val<40 : i32>>
                    > {
                    // Inner tuple 1: (10, 20)
                    %a = iconst.constant : !iconst.val<10 : i32>
                    %b = iconst.constant : !iconst.val<20 : i32>
                    %inner1 = tuple.pack %a, %b
                        : (!iconst.val<10 : i32>, !iconst.val<20 : i32>)
                        -> tuple<!iconst.val<10 : i32>, !iconst.val<20 : i32>>

                    // Inner tuple 2: (30, 40)
                    %c = iconst.constant : !iconst.val<30 : i32>
                    %d = iconst.constant : !iconst.val<40 : i32>
                    %inner2 = tuple.pack %c, %d
                        : (!iconst.val<30 : i32>, !iconst.val<40 : i32>)
                        -> tuple<!iconst.val<30 : i32>, !iconst.val<40 : i32>>

                    // Outer tuple: ((10, 20), (30, 40))
                    %outer = tuple.pack %inner1, %inner2
                        : (tuple<!iconst.val<10 : i32>, !iconst.val<20 : i32>>,
                           tuple<!iconst.val<30 : i32>, !iconst.val<40 : i32>>)
                        -> tuple<
                            tuple<!iconst.val<10 : i32>, !iconst.val<20 : i32>>,
                            tuple<!iconst.val<30 : i32>, !iconst.val<40 : i32>>
                           >

                    return %outer : tuple<
                        tuple<!iconst.val<10 : i32>, !iconst.val<20 : i32>>,
                        tuple<!iconst.val<30 : i32>, !iconst.val<40 : i32>>
                    >
                }

                // Extract and compute with iconst values from tuple
                func.func @extract_and_compute() -> i32 {
                    // Create tuple of iconst values
                    %a = iconst.constant : !iconst.val<7 : i32>
                    %b = iconst.constant : !iconst.val<9 : i32>
                    %t = tuple.pack %a, %b
                        : (!iconst.val<7 : i32>, !iconst.val<9 : i32>)
                        -> tuple<!iconst.val<7 : i32>, !iconst.val<9 : i32>>

                    // Extract elements
                    %x = tuple.get %t[0] : tuple<!iconst.val<7 : i32>, !iconst.val<9 : i32>>
                                         -> !iconst.val<7 : i32>
                    %y = tuple.get %t[1] : tuple<!iconst.val<7 : i32>, !iconst.val<9 : i32>>
                                         -> !iconst.val<9 : i32>

                    // Type-level add: 7 + 9 = 16
                    %sum = iconst.add %x, %y : !iconst.val<7 : i32>, !iconst.val<9 : i32>
                                             -> !iconst.val<16 : i32>

                    // Extract the final value
                    %result = iconst.value %sum : !iconst.val<16 : i32> -> i32
                    return %result : i32
                }

                // Matrix dimensions encoded as type-level constants in tuple
                // Simulates: Matrix<4, 8> × Matrix<8, 16> = Matrix<4, 16>
                func.func @matrix_dims_example() ->
                    tuple<!iconst.val<4 : index>, !iconst.val<16 : index>> {

                    // Matrix A dimensions: 4×8
                    %m = iconst.constant : !iconst.val<4 : index>
                    %k1 = iconst.constant : !iconst.val<8 : index>
                    %dims_a = tuple.pack %m, %k1
                        : (!iconst.val<4 : index>, !iconst.val<8 : index>)
                        -> tuple<!iconst.val<4 : index>, !iconst.val<8 : index>>

                    // Matrix B dimensions: 8×16
                    %k2 = iconst.constant : !iconst.val<8 : index>
                    %n = iconst.constant : !iconst.val<16 : index>
                    %dims_b = tuple.pack %k2, %n
                        : (!iconst.val<8 : index>, !iconst.val<16 : index>)
                        -> tuple<!iconst.val<8 : index>, !iconst.val<16 : index>>

                    // Result dimensions: 4×16 (M from A, N from B)
                    %result_m = tuple.get %dims_a[0]
                        : tuple<!iconst.val<4 : index>, !iconst.val<8 : index>>
                        -> !iconst.val<4 : index>
                    %result_n = tuple.get %dims_b[1]
                        : tuple<!iconst.val<8 : index>, !iconst.val<16 : index>>
                        -> !iconst.val<16 : index>

                    %result_dims = tuple.pack %result_m, %result_n
                        : (!iconst.val<4 : index>, !iconst.val<16 : index>)
                        -> tuple<!iconst.val<4 : index>, !iconst.val<16 : index>>

                    return %result_dims
                        : tuple<!iconst.val<4 : index>, !iconst.val<16 : index>>
                }
            }
            """
            m_tuple = ir.Module.parse(iconst_tuple_ir)
            print(m_tuple)
            print()

        except ImportError:
            print("(tuple dialect not available, skipping tuple examples)")
            print()

        # =====================================================================
        # 4. Use Case: Compile-Time Buffer Size
        # =====================================================================
        print("4. USE CASE: COMPILE-TIME BUFFER SIZE")
        print("-" * 40)

        buffer_ir = """
        module {
            // Function that processes a buffer with compile-time known size
            func.func @process_sized_buffer(
                %buf: memref<1024xf32>,
                %size_type: !iconst.val<1024 : index>
            ) {
                // The size is encoded in the type - type system ensures match!
                %size = iconst.value %size_type : !iconst.val<1024 : index> -> index
                %c0 = arith.constant 0 : index
                %c1 = arith.constant 1 : index

                scf.for %i = %c0 to %size step %c1 {
                    %val = memref.load %buf[%i] : memref<1024xf32>
                    // ... process val ...
                }
                return
            }

            // Tile computation with type-level tile sizes
            func.func @tiled_computation(
                %buf: memref<?xf32>,
                %tile_size_type: !iconst.val<64 : index>
            ) -> index {
                // Tile size is compile-time known
                %tile_size = iconst.value %tile_size_type
                    : !iconst.val<64 : index> -> index

                // Could be used for loop tiling, vectorization hints, etc.
                return %tile_size : index
            }
        }
        """
        m_buffer = ir.Module.parse(buffer_ir)
        print(m_buffer)
        print()

        # =====================================================================
        # Summary
        # =====================================================================
        print("=" * 60)
        print("SUMMARY: IConst Dialect")
        print("=" * 60)
        print("""
The iconst dialect provides type-level integer constants:

TYPES:
  !iconst.val<VALUE : TYPE>
    - VALUE: the compile-time constant (int64_t)
    - TYPE: the underlying integer type (i32, i64, index, etc.)

OPERATIONS:
  iconst.constant : !iconst.val<N : T>
    - Create a value of an iconst type

  iconst.value %v : !iconst.val<N : T> -> T
    - Extract the integer value as an SSA value
    - Folds to arith.constant during canonicalization

  iconst.add %a, %b : !iconst.val<A : T>, !iconst.val<B : T>
                    -> !iconst.val<(A+B) : T>
    - Type-level addition (compile-time computed)

  iconst.sub, iconst.mul, iconst.div
    - Type-level subtraction, multiplication, division

  iconst.cmp_eq, iconst.cmp_lt
    - Type-level comparisons (result is !iconst.val<0/1 : i1>)

KEY INSIGHT:
  - Values are encoded in TYPES, not in SSA values
  - Two iconst types are equal IFF both value AND type match
  - Enables type-level computation and compile-time checking
  - Similar to std::integral_constant<T, V> in C++

INTEGRATION WITH TUPLES:
  - iconst values can be packed into tuples
  - Enables type-safe dimension encoding for matrices, tensors
  - Nested tuples can encode complex compile-time structures
        """)


if __name__ == "__main__":
    main()
