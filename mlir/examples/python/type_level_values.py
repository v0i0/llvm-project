#!/usr/bin/env python3
"""
Exploring type-level values in MLIR.

MLIR doesn't have std::integral_constant<int, N> directly, but has:
1. Shaped types with static dimensions (vector<16xf32>)
2. Attributes for compile-time constants
3. Index dialect for dimension computations

Usage:
    cd build
    export PYTHONPATH=$PWD/tools/mlir/python_packages/mlir_core
    python ../mlir/examples/python/type_level_values.py
"""

from mlir import ir
from mlir.dialects import arith, func, tensor, index as index_dialect


def main():
    with ir.Context() as ctx, ir.Location.unknown():

        print("=== Type-Level Values in MLIR ===\n")

        # 1. Shaped types - dimensions are type-level
        print("1. SHAPED TYPES (dimensions in type)")
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()

        vec16 = ir.VectorType.get([16], f32)
        print(f"   vector<16xf32>: {vec16}")

        tensor_static = ir.RankedTensorType.get([4, 8, 16], f32)
        print(f"   tensor<4x8x16xf32>: {tensor_static}")

        # Dynamic dimension represented as -1 in the API
        tensor_dynamic = ir.RankedTensorType.get([-1, 16], f32)
        print(f"   tensor<?x16xf32>: {tensor_dynamic}")

        memref_static = ir.MemRefType.get([32, 64], i32)
        print(f"   memref<32x64xi32>: {memref_static}")
        print()

        # 2. Integer type widths
        print("2. INTEGER WIDTHS (in type)")
        for width in [1, 8, 16, 32, 64, 128]:
            t = ir.IntegerType.get_signless(width)
            print(f"   i{width}: {t} (width={t.width})")
        print()

        # 3. Attributes as compile-time constants
        print("3. ATTRIBUTES (compile-time constants)")
        int_attr = ir.IntegerAttr.get(i32, 42)
        print(f"   IntegerAttr: {int_attr} (value={int_attr.value})")

        idx_type = ir.IndexType.get()
        idx_attr = ir.IntegerAttr.get(idx_type, 16)
        print(f"   Index attr: {idx_attr}")

        # Dense elements - compile-time tensor
        dense = ir.DenseElementsAttr.get(
            [1, 2, 3, 4],
            type=ir.RankedTensorType.get([4], i32)
        )
        print(f"   DenseElementsAttr: {dense}")
        print()

        # 4. Type aliases / Named types
        print("4. TYPE ALIASES")
        # MLIR allows type aliases in modules
        alias_ir = """
        module {
            // Type aliases provide named type-level constants
            !vec16 = vector<16xf32>
            !mat4x4 = tensor<4x4xf32>

            func.func @use_aliases(%v: !vec16, %m: !mat4x4) -> !vec16 {
                return %v : !vec16
            }
        }
        """
        m = ir.Module.parse(alias_ir)
        print(m)
        print()

        # 5. Index dialect - computations on type-level dimensions
        print("5. INDEX DIALECT (dimension computations)")
        index_ir = """
        module {
            func.func @index_ops() -> index {
                // Type-level constant via index.constant
                %c16 = index.constant 16

                // Compile-time dimension arithmetic
                %c32 = index.constant 32
                %sum = index.add %c16, %c32

                // These fold at compile time
                %prod = index.mul %c16, %c32  // = 512

                return %prod : index
            }
        }
        """
        m2 = ir.Module.parse(index_ir)
        print(m2)
        print()

        # 6. What you CAN'T do (no dependent types)
        print("6. LIMITATIONS (no full dependent types)")
        print("""
   MLIR does NOT support:
   - Types parameterized by runtime values
   - Full dependent types like tensor<N x f32> where N is a variable
   - std::integral_constant<int, N> as a first-class type

   Instead use:
   - Static dimensions for compile-time known sizes
   - Dynamic dimensions (?) + runtime dim queries
   - Attributes for compile-time constants
   - The shape dialect for dimension manipulation
        """)

        # 7. Shape dialect for dimension handling
        print("7. SHAPE DIALECT (dimension values)")
        shape_ir = """
        module {
            func.func @shape_example(%t: tensor<?x?xf32>) -> !shape.shape {
                // Get shape as a value
                %shape = shape.shape_of %t : tensor<?x?xf32> -> !shape.shape

                // Create constant shape (type-level dimensions as runtime values)
                %const_shape = shape.const_shape [4, 8, 16] : !shape.shape

                // Get specific dimension
                %c0 = arith.constant 0 : index
                %dim0 = shape.get_extent %shape, %c0 : !shape.shape, index -> !shape.size

                return %const_shape : !shape.shape
            }
        }
        """
        try:
            m3 = ir.Module.parse(shape_ir)
            print(m3)
        except Exception as e:
            print(f"   (shape dialect example - may need shape dialect loaded)")
        print()

        print("=== Summary ===")
        print("""
For std::integral_constant<int, 16> equivalent:
  - Use static dimensions: vector<16xf32>, tensor<16xf32>
  - Use index.constant 16 for index computations
  - Use IntegerAttr for compile-time integer constants
  - Use type aliases: !size16 = vector<16xf32>

MLIR's approach separates:
  - Types (describe structure)
  - Attributes (compile-time constants)
  - Values (runtime data)
        """)


if __name__ == "__main__":
    main()
