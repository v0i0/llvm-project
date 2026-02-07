#!/usr/bin/env python3
"""
Test the tuple dialect operations.

Usage:
    cd build
    export PYTHONPATH=$PWD/tools/mlir/python_packages/mlir_core
    python ../mlir/examples/python/tuple_dialect_test.py
"""

from mlir import ir
from mlir.dialects import arith, func
# Import tuple dialect to register it
from mlir.dialects import tuple as tuple_dialect


def main():
    with ir.Context() as ctx, ir.Location.unknown():
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()
        i64 = ir.IntegerType.get_signless(64)

        # Create a tuple type using the builtin tuple
        tuple_type = ir.TupleType.get_tuple([i32, f32, i64])
        print(f"Tuple type: {tuple_type}")
        print(f"  Num types: {tuple_type.num_types}")
        print(f"  Types: {[tuple_type.get_type(i) for i in range(tuple_type.num_types)]}")
        print()

        # Test parsing tuple dialect operations
        tuple_ir = """
        module {
            func.func @pack_unpack(%a: i32, %b: f32) -> (i32, f32) {
                %t = tuple.pack %a, %b : (i32, f32) -> tuple<i32, f32>
                %x, %y = tuple.unpack %t : tuple<i32, f32> -> (i32, f32)
                return %x, %y : i32, f32
            }

            func.func @get_element(%a: i32, %b: f32, %c: i64) -> i32 {
                %t = tuple.pack %a, %b, %c : (i32, f32, i64) -> tuple<i32, f32, i64>
                %x = tuple.get %t[0] : tuple<i32, f32, i64> -> i32
                return %x : i32
            }
        }
        """

        print("=== Parsing tuple dialect IR ===")
        parsed_module = ir.Module.parse(tuple_ir)
        print(parsed_module)
        print()

        # Verify the module
        if parsed_module.operation.verify():
            print("Module verified successfully!")
        else:
            print("Module verification failed!")

        print()
        print("Tuple dialect operations available:")
        print("  - tuple.pack: Pack values into a tuple")
        print("  - tuple.get: Extract element at index")
        print("  - tuple.unpack: Unpack all elements")


if __name__ == "__main__":
    main()
