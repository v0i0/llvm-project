#!/usr/bin/env python3
"""
MLIR Index Dialect Demo.

The index dialect provides operations for the `index` type, which is:
- Target-independent (32-bit or 64-bit depending on target)
- Used for loop bounds, array subscripts, tensor dimensions
- Similar to intptr_t in C

Usage:
    cd build
    export PYTHONPATH=$PWD/tools/mlir/python_packages/mlir_core
    python ../mlir/examples/python/index_dialect_demo.py
"""

from mlir import ir
from mlir.dialects import index as index_dialect, arith, func, scf


def main():
    with ir.Context() as ctx, ir.Location.unknown():

        print("=" * 60)
        print("MLIR Index Dialect Demo")
        print("=" * 60)
        print()

        # =====================================================================
        # 1. Basic Arithmetic
        # =====================================================================
        print("1. ARITHMETIC OPERATIONS")
        arith_ir = """
        module {
            func.func @arithmetic(%a: index, %b: index) -> index {
                // Basic arithmetic
                %add = index.add %a, %b
                %sub = index.sub %a, %b
                %mul = index.mul %a, %b

                // Signed division (rounds towards zero)
                %divs = index.divs %a, %b

                // Unsigned division
                %divu = index.divu %a, %b

                // Ceiling division (rounds up) - useful for tiling!
                %ceildiv = index.ceildivu %a, %b

                // Floor division (rounds down)
                %floordiv = index.floordivs %a, %b

                // Remainder
                %rems = index.rems %a, %b
                %remu = index.remu %a, %b

                return %add : index
            }
        }
        """
        m = ir.Module.parse(arith_ir)
        print(m)
        print()

        # =====================================================================
        # 2. Min/Max Operations
        # =====================================================================
        print("2. MIN/MAX OPERATIONS")
        minmax_ir = """
        module {
            func.func @minmax(%a: index, %b: index) -> (index, index, index, index) {
                // Signed min/max
                %mins = index.mins %a, %b
                %maxs = index.maxs %a, %b

                // Unsigned min/max
                %minu = index.minu %a, %b
                %maxu = index.maxu %a, %b

                return %mins, %maxs, %minu, %maxu : index, index, index, index
            }

            // Useful pattern: clamp value to range
            func.func @clamp(%val: index, %lo: index, %hi: index) -> index {
                %t = index.maxs %val, %lo   // max(val, lo)
                %r = index.mins %t, %hi     // min(max(val, lo), hi)
                return %r : index
            }
        }
        """
        m = ir.Module.parse(minmax_ir)
        print(m)
        print()

        # =====================================================================
        # 3. Bitwise Operations
        # =====================================================================
        print("3. BITWISE OPERATIONS")
        bitwise_ir = """
        module {
            func.func @bitwise(%a: index, %b: index) -> index {
                // Shift operations
                %shl = index.shl %a, %b      // a << b
                %shrs = index.shrs %a, %b    // a >> b (arithmetic, signed)
                %shru = index.shru %a, %b    // a >> b (logical, unsigned)

                // Bitwise logic
                %and = index.and %a, %b
                %or = index.or %a, %b
                %xor = index.xor %a, %b

                return %and : index
            }

            // Useful: align up to power of 2
            func.func @align_up(%val: index, %align: index) -> index {
                // align_up(val, align) = (val + align - 1) & ~(align - 1)
                %c1 = index.constant 1
                %mask = index.sub %align, %c1           // align - 1
                %val_plus = index.add %val, %mask       // val + align - 1

                // Compute ~mask by XOR with all-ones
                // Actually, simpler: use ceiling division
                %aligned = index.ceildivu %val, %align
                %result = index.mul %aligned, %align
                return %result : index
            }
        }
        """
        m = ir.Module.parse(bitwise_ir)
        print(m)
        print()

        # =====================================================================
        # 4. Comparison Operations
        # =====================================================================
        print("4. COMPARISON OPERATIONS")
        cmp_ir = """
        module {
            func.func @comparisons(%a: index, %b: index) -> (i1, i1, i1, i1) {
                // Signed comparisons
                %eq = index.cmp eq(%a, %b)      // a == b
                %ne = index.cmp ne(%a, %b)      // a != b
                %slt = index.cmp slt(%a, %b)    // a < b (signed)
                %sle = index.cmp sle(%a, %b)    // a <= b (signed)
                %sgt = index.cmp sgt(%a, %b)    // a > b (signed)
                %sge = index.cmp sge(%a, %b)    // a >= b (signed)

                // Unsigned comparisons
                %ult = index.cmp ult(%a, %b)    // a < b (unsigned)
                %ule = index.cmp ule(%a, %b)    // a <= b (unsigned)
                %ugt = index.cmp ugt(%a, %b)    // a > b (unsigned)
                %uge = index.cmp uge(%a, %b)    // a >= b (unsigned)

                return %eq, %slt, %ult, %ne : i1, i1, i1, i1
            }
        }
        """
        m = ir.Module.parse(cmp_ir)
        print(m)
        print()

        # =====================================================================
        # 5. Type Casting
        # =====================================================================
        print("5. TYPE CASTING")
        cast_ir = """
        module {
            func.func @casts(%idx: index, %i32: i32, %i64: i64) -> (i32, i64, index, index) {
                // index -> fixed width (sign-extends or truncates)
                %to_i32 = index.casts %idx : index to i32
                %to_i64 = index.casts %idx : index to i64

                // fixed width -> index (unsigned version zero-extends)
                %from_i32 = index.castu %i32 : i32 to index
                %from_i64 = index.casts %i64 : i64 to index

                return %to_i32, %to_i64, %from_i32, %from_i64 : i32, i64, index, index
            }
        }
        """
        m = ir.Module.parse(cast_ir)
        print(m)
        print()

        # =====================================================================
        # 6. Constants and sizeof
        # =====================================================================
        print("6. CONSTANTS AND SIZEOF")
        const_ir = """
        module {
            func.func @constants() -> (index, index, index) {
                // index.constant - compile-time index value
                %c0 = index.constant 0
                %c16 = index.constant 16
                %c1024 = index.constant 1024

                // index.sizeof - returns the bit width of index type
                // This is target-dependent! (32 or 64)
                %bits = index.sizeof

                return %c16, %c1024, %bits : index, index, index
            }

            // Boolean constant (for folding comparisons)
            func.func @bool_const() -> (i1, i1) {
                %true = index.bool.constant true
                %false = index.bool.constant false
                return %true, %false : i1, i1
            }
        }
        """
        m = ir.Module.parse(const_ir)
        print(m)
        print()

        # =====================================================================
        # 7. Practical Example: Tiling Computation
        # =====================================================================
        print("7. PRACTICAL: TILING COMPUTATION")
        tiling_ir = """
        module {
            // Compute number of tiles needed to cover a dimension
            func.func @num_tiles(%size: index, %tile_size: index) -> index {
                // ceiling division: (size + tile_size - 1) / tile_size
                %num = index.ceildivu %size, %tile_size
                return %num : index
            }

            // Compute tile bounds for tile index i
            func.func @tile_bounds(%tile_idx: index, %size: index, %tile_size: index)
                    -> (index, index) {
                // start = tile_idx * tile_size
                %start = index.mul %tile_idx, %tile_size

                // end = min(start + tile_size, size)
                %end_unclamped = index.add %start, %tile_size
                %end = index.minu %end_unclamped, %size

                return %start, %end : index, index
            }
        }
        """
        m = ir.Module.parse(tiling_ir)
        print(m)
        print()

        # =====================================================================
        # 8. Constant Folding
        # =====================================================================
        print("8. CONSTANT FOLDING")
        print("""
The index dialect supports aggressive constant folding:

  %a = index.constant 10
  %b = index.constant 3
  %c = index.add %a, %b      // Folds to: index.constant 13
  %d = index.ceildivu %a, %b // Folds to: index.constant 4

Key insight: Operations fold using 64-bit arithmetic, but results
are valid for both 32-bit and 64-bit targets when possible.
        """)

        # =====================================================================
        # Summary
        # =====================================================================
        print("=" * 60)
        print("SUMMARY: Index Dialect Operations")
        print("=" * 60)
        print("""
ARITHMETIC:
  index.add, index.sub, index.mul
  index.divs/divu, index.rems/remu
  index.ceildivs/ceildivu, index.floordivs

MIN/MAX:
  index.mins/maxs (signed)
  index.minu/maxu (unsigned)

BITWISE:
  index.and, index.or, index.xor
  index.shl, index.shrs, index.shru

COMPARISON:
  index.cmp eq|ne|slt|sle|sgt|sge|ult|ule|ugt|uge

CASTING:
  index.casts (signed), index.castu (unsigned)

CONSTANTS:
  index.constant <value>
  index.sizeof (target-dependent bit width)
  index.bool.constant true|false

USE CASES:
  - Loop bounds and induction variables
  - Array/tensor dimension computations
  - Tiling and blocking calculations
  - Address arithmetic
        """)


if __name__ == "__main__":
    main()
