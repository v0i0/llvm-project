#!/usr/bin/env python3
"""
Test nested tuples.

Usage:
    cd build
    export PYTHONPATH=$PWD/tools/mlir/python_packages/mlir_core
    python ../mlir/examples/python/tuple_nested_test.py
"""

from mlir import ir
from mlir.dialects import tuple as tuple_dialect


def main():
    with ir.Context() as ctx, ir.Location.unknown():
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()

        # Create nested tuple types
        inner_tuple = ir.TupleType.get_tuple([i32, i32])
        outer_tuple = ir.TupleType.get_tuple([inner_tuple, f32])

        print("=== Nested Tuple Types ===")
        print(f"Inner: {inner_tuple}")
        print(f"Outer: {outer_tuple}")
        print()

        # Test parsing nested tuple operations
        nested_ir = """
        module {
            // Pack inner tuple, then pack into outer tuple
            func.func @nested_pack(%a: i32, %b: i32, %c: f32) -> tuple<tuple<i32, i32>, f32> {
                %inner = tuple.pack %a, %b : (i32, i32) -> tuple<i32, i32>
                %outer = tuple.pack %inner, %c : (tuple<i32, i32>, f32) -> tuple<tuple<i32, i32>, f32>
                return %outer : tuple<tuple<i32, i32>, f32>
            }

            // Unpack outer, then unpack inner
            func.func @nested_unpack(%t: tuple<tuple<i32, i32>, f32>) -> (i32, i32, f32) {
                %inner, %c = tuple.unpack %t : tuple<tuple<i32, i32>, f32> -> (tuple<i32, i32>, f32)
                %a, %b = tuple.unpack %inner : tuple<i32, i32> -> (i32, i32)
                return %a, %b, %c : i32, i32, f32
            }

            // Get nested element
            func.func @get_nested(%t: tuple<tuple<i32, i32>, f32>) -> tuple<i32, i32> {
                %inner = tuple.get %t[0] : tuple<tuple<i32, i32>, f32> -> tuple<i32, i32>
                return %inner : tuple<i32, i32>
            }

            // Deeply nested
            func.func @deep_nesting(%x: i32) -> tuple<tuple<tuple<i32>>> {
                %t1 = tuple.pack %x : (i32) -> tuple<i32>
                %t2 = tuple.pack %t1 : (tuple<i32>) -> tuple<tuple<i32>>
                %t3 = tuple.pack %t2 : (tuple<tuple<i32>>) -> tuple<tuple<tuple<i32>>>
                return %t3 : tuple<tuple<tuple<i32>>>
            }
        }
        """

        print("=== Parsing nested tuple IR ===")
        parsed_module = ir.Module.parse(nested_ir)
        print(parsed_module)
        print()

        if parsed_module.operation.verify():
            print("SUCCESS! Nested tuples work correctly.")
        else:
            print("Module verification failed!")


if __name__ == "__main__":
    main()
