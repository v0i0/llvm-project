# Design: Type-Level Integer Constants Dialect (`iconst`)

## Goal

Provide MLIR equivalent of `std::integral_constant<T, V>` - types that encode
compile-time integer values.

```cpp
// C++ equivalent
using sixteen = std::integral_constant<int, 16>;
static_assert(sixteen::value == 16);
```

```mlir
// MLIR equivalent
!iconst.val<i32, 16>   // A type representing "compile-time i32 with value 16"
!iconst.val<index, 42> // A type representing "compile-time index with value 42"
```

## Type Definition

### `!iconst.val<T, V>`

A type parameterized by:
- `T` - the underlying integer type (i32, i64, index, etc.)
- `V` - the compile-time constant value

```tablegen
def IConst_ValType : IConst_Type<"Val", "val"> {
  let summary = "Type-level integer constant";
  let description = [{
    Represents a compile-time integer constant as a type.
    Similar to std::integral_constant<T, V>.

    Example:
      !iconst.val<i32, 16>   // 16 as i32
      !iconst.val<index, 0>  // 0 as index
  }];

  let parameters = (ins
    "Type":$integerType,      // The underlying integer type
    "int64_t":$value          // The compile-time value
  );

  let assemblyFormat = "`<` $integerType `,` $value `>`";

  let extraClassDeclaration = [{
    // Get the value as an APInt
    llvm::APInt getAPIntValue() const;

    // Check if value fits in the integer type
    bool isValidValue() const;
  }];
}
```

## Operations

### 1. `iconst.materialize` - Extract value as SSA value

```mlir
// Convert type-level constant to runtime value
%x = iconst.materialize : !iconst.val<i32, 16> -> i32
// Result: %x is an i32 with value 16

// For index type
%idx = iconst.materialize : !iconst.val<index, 42> -> index
```

```tablegen
def IConst_MaterializeOp : IConst_Op<"materialize", [Pure]> {
  let summary = "Convert type-level constant to SSA value";

  let results = (outs AnyInteger:$result);

  let assemblyFormat = "attr-dict `:` type($result)";

  // The input type is implicit - derived from result type
  // Actually needs custom parsing to get the iconst type

  let hasFolder = 1;  // Always folds to arith.constant
}
```

### 2. `iconst.type_of` - Get type-level constant from value (compile-time only)

```mlir
// This is more of a type-level operation
// Given a known constant, produce the iconst type
%c = arith.constant 16 : i32
// type_of(%c) = !iconst.val<i32, 16>  (only works for constants)
```

### 3. Type-Level Arithmetic (Advanced)

```mlir
// Type aliases for type-level computation
!a = !iconst.val<i32, 10>
!b = !iconst.val<i32, 6>
!sum = !iconst.add<!a, !b>  // = !iconst.val<i32, 16>
```

This would require custom type computation, possibly via:
- TableGen type constraints
- Custom C++ in type builder
- Or a separate "type computation" mechanism

## Use Cases

### 1. Compile-Time Dimension Checking

```mlir
func.func @matrix_mul(
    %a: tensor<?x?xf32, !iconst.val<index, 4>, !iconst.val<index, 8>>,
    %b: tensor<?x?xf32, !iconst.val<index, 8>, !iconst.val<index, 16>>
) -> tensor<?x?xf32, !iconst.val<index, 4>, !iconst.val<index, 16>> {
  // Type system ensures dimensions match!
  // Inner dimensions must both be !iconst.val<index, 8>
}
```

### 2. Type-Safe Buffer Sizes

```mlir
func.func @process_buffer(
    %buf: memref<?xf32, !iconst.val<index, 1024>>
) {
  // Type encodes that buffer is exactly 1024 elements
}
```

### 3. Unrolling Hints

```mlir
// Type-level unroll factor
func.func @vectorized_add(
    %a: memref<?xf32>,
    %unroll: !iconst.val<index, 8>  // "unroll by 8"
) {
  %factor = iconst.materialize : !iconst.val<index, 8> -> index
  // Use factor for loop unrolling
}
```

## Implementation Steps

### Step 1: Basic Type and Materialize Op

1. Create `mlir/include/mlir/Dialect/IConst/IConstDialect.td`
2. Define `IConst_ValType` with int type + value parameters
3. Define `IConst_MaterializeOp` that folds to `arith.constant`
4. Implement C++ for type storage and parsing

### Step 2: Type Constraints

```tablegen
// Constraint: two iconst types must have same value
def SameIConstValue : TypeConstraint<
  CPred<"getIConstValue($_self.0) == getIConstValue($_self.1)">,
  "matching iconst values"
>;
```

### Step 3: Type-Level Operations (Optional)

- `!iconst.add<A, B>` - type-level addition
- `!iconst.mul<A, B>` - type-level multiplication
- These would be "type functions" computed at compile time

## Challenges

### 1. Type vs Attribute

MLIR typically uses **attributes** for compile-time constants:
```mlir
%x = arith.constant 16 : i32  // 16 is an IntegerAttr
```

A type-level constant dialect would overlap with this. The distinction:
- **Attribute**: compile-time value attached to an operation
- **Type-level constant**: the TYPE itself is the value

### 2. Dependent Types

Full dependent types (types depending on runtime values) are not supported:
```mlir
// NOT possible in MLIR:
func.func @f(%n: index) -> tensor<%n x f32>  // n is runtime!
```

`iconst` only handles compile-time known constants.

### 3. Type Unification

Type checking with `iconst` types requires:
- `!iconst.val<i32, 16>` and `!iconst.val<i32, 16>` are the same type
- `!iconst.val<i32, 16>` and `!iconst.val<i32, 17>` are DIFFERENT types
- This is already how MLIR type identity works

### 4. Integration with Existing Types

How does `!iconst.val<index, 16>` relate to `index`?
- They're different types
- Need explicit `iconst.materialize` to convert
- Or: use iconst as type parameter in other types

## Alternative: Attribute-Based Approach

Instead of a new type, use attributes more extensively:

```mlir
// Attribute encoding compile-time size
func.func @f(%buf: memref<?xf32> {iconst.size = 1024 : index})

// Or parametric attribute on type
func.func @f(%buf: memref<?xf32, #iconst.size<1024>>)
```

This is less "type-level" but integrates better with existing MLIR.

## Comparison

| Approach | Pros | Cons |
|----------|------|------|
| **iconst type** | True type-level values, type system enforces constraints | New type, conversion overhead |
| **Attributes** | Fits existing MLIR patterns | Not in type, less type-safe |
| **Shaped types** | Already exists for dimensions | Only for dimensions, not general |

## Minimal Implementation

For a minimal proof-of-concept:

1. **Type**: `!iconst.val<T, V>`
2. **Op**: `iconst.materialize` → folds to `arith.constant`
3. **Use case**: Type parameters in other dialects

This gives you `std::integral_constant` semantics without full dependent types.
