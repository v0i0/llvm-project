//===- IConstDialect.td - Integer Constant Type Dialect ----*- tablegen -*-===//
//
// Prototype: Type-level integer constants (like std::integral_constant)
//
//===----------------------------------------------------------------------===//

#ifndef ICONST_DIALECT_TD
#define ICONST_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

def IConst_Dialect : Dialect {
  let name = "iconst";
  let summary = "Type-level integer constants";
  let description = [{
    The IConst dialect provides types that encode compile-time integer
    constants, similar to std::integral_constant<T, V> in C++.

    Example:
    ```mlir
    !iconst.val<i32, 16>   // The type "16 as i32"
    !iconst.val<index, 42> // The type "42 as index"
    ```

    The value is part of the TYPE, not an SSA value. This enables:
    - Type-level computations
    - Compile-time dimension checking
    - Zero-overhead abstractions
  }];

  let cppNamespace = "::mlir::iconst";
  let useDefaultTypePrinterParser = 1;
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

class IConst_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<IConst_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def IConst_ValType : IConst_Type<"Val", "val"> {
  let summary = "A type encoding a compile-time integer constant";
  let description = [{
    Represents an integer constant as a type, similar to
    std::integral_constant<T, V>.

    The type has two parameters:
    - The underlying integer type (i32, i64, index, etc.)
    - The compile-time constant value

    Examples:
    ```mlir
    !iconst.val<i32, 0>      // zero as i32
    !iconst.val<i32, 16>     // sixteen as i32
    !iconst.val<index, 1024> // 1024 as index
    !iconst.val<i64, -1>     // -1 as i64
    ```

    Two iconst types are the same type IFF both the underlying type
    AND the value are identical:
    - !iconst.val<i32, 16> == !iconst.val<i32, 16>  ✓
    - !iconst.val<i32, 16> != !iconst.val<i32, 17>  (different value)
    - !iconst.val<i32, 16> != !iconst.val<i64, 16>  (different int type)
  }];

  let parameters = (ins
    "Type":$integerType,
    "int64_t":$value
  );

  let assemblyFormat = "`<` $integerType `,` $value `>`";

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Get the value as an APInt with the appropriate bit width
    llvm::APInt getAPIntValue() const;

    /// Get the bit width of the underlying integer type
    unsigned getBitWidth() const;

    /// Check if this is an index type constant
    bool isIndex() const;
  }];

  let builders = [
    TypeBuilder<(ins "Type":$intType, "int64_t":$val), [{
      return $_get($_ctxt, intType, val);
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

class IConst_Op<string mnemonic, list<Trait> traits = []>
    : Op<IConst_Dialect, mnemonic, traits>;

def IConst_MaterializeOp : IConst_Op<"materialize", [Pure]> {
  let summary = "Convert type-level constant to SSA value";
  let description = [{
    Extracts the compile-time constant value from an iconst type
    and produces it as an SSA value.

    This operation always folds to an `arith.constant` during canonicalization.

    Example:
    ```mlir
    %x = iconst.materialize : !iconst.val<i32, 16> -> i32
    // After folding: %x = arith.constant 16 : i32

    %idx = iconst.materialize : !iconst.val<index, 42> -> index
    // After folding: %idx = arith.constant 42 : index
    ```
  }];

  let arguments = (ins);
  let results = (outs AnyTypeOf<[AnyInteger, Index]>:$result);

  // Custom assembly format to include the iconst type
  let hasCustomAssemblyFormat = 1;

  let hasFolder = 1;

  let extraClassDeclaration = [{
    /// Get the iconst.val type (stored as an attribute)
    ValType getIConstType();
  }];
}

def IConst_UnitOp : IConst_Op<"unit", [Pure]> {
  let summary = "Create a unit value of an iconst type";
  let description = [{
    Creates a "unit" value whose only purpose is to carry the iconst type.
    The value itself has no runtime representation.

    This is useful for passing type-level constants as "values" to functions
    or operations that need them for type checking.

    Example:
    ```mlir
    %size = iconst.unit : !iconst.val<index, 1024>
    call @process_with_size(%buffer, %size) : (memref<?xf32>, !iconst.val<index, 1024>) -> ()
    ```
  }];

  let arguments = (ins);
  let results = (outs IConst_ValType:$result);

  let assemblyFormat = "attr-dict `:` type($result)";
}

//===----------------------------------------------------------------------===//
// Type Constraints
//===----------------------------------------------------------------------===//

// Constraint: type must be an iconst.val type
def IsIConstVal : TypeConstraint<
  CPred<"::llvm::isa<::mlir::iconst::ValType>($_self)">,
  "iconst.val type"
>;

// Constraint: two iconst types have the same value
// (Used for verifying matching dimensions, etc.)
class IConstValuesMatch<string lhs, string rhs> : TypesMatchWith<
  "iconst values must match",
  lhs, rhs,
  "::mlir::iconst::ValType::get($_ctxt, "
  "::llvm::cast<::mlir::iconst::ValType>($_self).getIntegerType(), "
  "::llvm::cast<::mlir::iconst::ValType>($_self).getValue())"
>;

#endif // ICONST_DIALECT_TD
