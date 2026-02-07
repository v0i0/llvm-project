# Tuple Dialect Design

This directory contains a complete design for an MLIR tuple dialect with
variadic element types.

## Files

- `TupleDialect.td` - TableGen definitions for types and operations
- `TupleOps.cpp` - C++ implementation (verifiers, folders, canonicalizers)
- `LowerTupleToValues.cpp` - Pass to eliminate tuples

## The Key Insight

The magic for variadic type parameters is in TableGen:

```tablegen
def Tuple_TupleType : TypeDef<Tuple_Dialect, "Tuple", "tuple"> {
  // ArrayRefParameter allows any number of type parameters!
  let parameters = (ins ArrayRefParameter<"Type">:$elementTypes);
  let assemblyFormat = "`<` $elementTypes `>`";
}
```

This generates a C++ type that stores `ArrayRef<Type>` internally.

## Type Syntax

```mlir
!tuple.tuple<>                     // empty tuple (unit)
!tuple.tuple<i32>                  // single element
!tuple.tuple<i32, f32>             // two elements
!tuple.tuple<i32, f32, i64>        // three elements
!tuple.tuple<!tuple.tuple<i32>>    // nested
```

## Operations

### tuple.pack
```mlir
%t = tuple.pack %a, %b, %c : (i32, f32, i64) -> !tuple.tuple<i32, f32, i64>
```

### tuple.get
```mlir
%x = tuple.get %t[0] : !tuple.tuple<i32, f32, i64> -> i32
%y = tuple.get %t[1] : !tuple.tuple<i32, f32, i64> -> f32
```

### tuple.unpack
```mlir
%a, %b, %c = tuple.unpack %t : !tuple.tuple<i32, f32, i64> -> (i32, f32, i64)
```

## Lowering Example

Before lowering:
```mlir
func.func @example(%a: i32, %b: f32) -> i32 {
  %t = tuple.pack %a, %b : (i32, f32) -> !tuple.tuple<i32, f32>
  %x = tuple.get %t[0] : !tuple.tuple<i32, f32> -> i32
  %y = tuple.get %t[1] : !tuple.tuple<i32, f32> -> f32
  return %x : i32
}
```

After `--lower-tuple-to-values`:
```mlir
func.func @example(%a: i32, %b: f32) -> i32 {
  // tuple.pack eliminated - values forwarded directly
  // tuple.get %t[0] -> %a
  // tuple.get %t[1] -> %b
  return %a : i32
}
```

## Function Signature Expansion

Functions with tuple arguments/returns are expanded:

Before:
```mlir
func.func @takes_tuple(%t: !tuple.tuple<i32, f32>) -> !tuple.tuple<f32, i32> {
  %a = tuple.get %t[0] : !tuple.tuple<i32, f32> -> i32
  %b = tuple.get %t[1] : !tuple.tuple<i32, f32> -> f32
  %result = tuple.pack %b, %a : (f32, i32) -> !tuple.tuple<f32, i32>
  return %result : !tuple.tuple<f32, i32>
}
```

After:
```mlir
func.func @takes_tuple(%arg0: i32, %arg1: f32) -> (f32, i32) {
  // %a = %arg0
  // %b = %arg1
  return %arg1, %arg0 : f32, i32
}
```

## Canonicalization

The dialect includes these simplifications:

1. **Fold get(pack(...), i) -> inputs[i]**
   ```mlir
   %t = tuple.pack %a, %b
   %x = tuple.get %t[0]   // Folds to %a
   ```

2. **Canonicalize unpack(pack(...)) -> forward values**
   ```mlir
   %t = tuple.pack %a, %b
   %x, %y = tuple.unpack %t   // Becomes %x = %a, %y = %b
   ```

## Why Not IRDL?

IRDL cannot express variadic type parameters:

```mlir
// IRDL only supports fixed parameters:
irdl.type @pair {
  %a = irdl.any
  %b = irdl.any
  irdl.parameters(%a, %b)  // Always exactly 2
}

// No way to say "any number of type parameters"
// There's no: irdl.parameters(variadic %any)
```

For true variadic type parameters, you need C++/TableGen's
`ArrayRefParameter<"Type">`.

## Building (if integrated into MLIR)

Add to `mlir/include/mlir/Dialect/CMakeLists.txt`:
```cmake
add_subdirectory(Tuple)
```

Create `mlir/include/mlir/Dialect/Tuple/CMakeLists.txt`:
```cmake
add_mlir_dialect(TupleOps tuple)
add_mlir_doc(TupleDialect TupleDialect Dialects/ -gen-dialect-doc)
```
