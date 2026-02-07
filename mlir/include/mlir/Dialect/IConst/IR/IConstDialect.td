//===- IConstDialect.td - Integer Constant Types Dialect ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This dialect provides type-level integer constants, similar to
// std::integral_constant<T, V> in C++.
//
//===----------------------------------------------------------------------===//

#ifndef ICONST_DIALECT_TD
#define ICONST_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

//===----------------------------------------------------------------------===//
// Dialect Definition
//===----------------------------------------------------------------------===//

def IConst_Dialect : Dialect {
  let name = "iconst";
  let summary = "Type-level integer constants (like std::integral_constant)";
  let description = [{
    The IConst dialect provides types that encode compile-time integer
    constants as part of the type itself.

    ```mlir
    !iconst.val<16 : i32>   // The type representing "16 as i32"
    !iconst.val<42 : index> // The type representing "42 as index"
    ```

    Key operations:
    - `iconst.constant` - Create a value of an iconst type
    - `iconst.value` - Extract the SSA value from an iconst type

    Arithmetic operations work directly on iconst types, producing new
    iconst types with computed values (all at compile time).
  }];

  let cppNamespace = "::mlir::iconst";
  let useDefaultTypePrinterParser = 1;
}

//===----------------------------------------------------------------------===//
// Type Definitions
//===----------------------------------------------------------------------===//

class IConst_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<IConst_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def IConst_ValType : IConst_Type<"Val", "val"> {
  let summary = "A type encoding a compile-time integer constant";
  let description = [{
    Represents an integer constant as a type. The constant value and its
    underlying type are both encoded in the type.

    Syntax: `!iconst.val<VALUE : TYPE>`

    Examples:
    ```mlir
    !iconst.val<0 : i32>       // zero as i32
    !iconst.val<16 : i32>      // sixteen as i32
    !iconst.val<1024 : index>  // 1024 as index
    !iconst.val<-1 : i64>      // -1 as i64
    ```

    Two iconst.val types are equal IFF both the value AND underlying type match.
  }];

  let parameters = (ins
    "int64_t":$value,
    "Type":$integerType
  );

  let assemblyFormat = "`<` $value `:` $integerType `>`";

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Get the bit width of the underlying integer type
    unsigned getBitWidth() const;

    /// Check if this is an index type constant
    bool isIndex() const;

    /// Create with i32 type
    static ValType getI32(MLIRContext *ctx, int32_t value);

    /// Create with i64 type
    static ValType getI64(MLIRContext *ctx, int64_t value);

    /// Create with index type
    static ValType getIndex(MLIRContext *ctx, int64_t value);
  }];
}

//===----------------------------------------------------------------------===//
// Operation Definitions
//===----------------------------------------------------------------------===//

class IConst_Op<string mnemonic, list<Trait> traits = []>
    : Op<IConst_Dialect, mnemonic, traits>;

// Predicate for iconst.val type
def IsIConstValType : TypeConstraint<
  CPred<"::llvm::isa<::mlir::iconst::ValType>($_self)">,
  "iconst.val type"
>;

def IConst_ConstantOp : IConst_Op<"constant", [Pure]> {
  let summary = "Create a value of an iconst type";
  let description = [{
    Creates a value whose type encodes a compile-time constant.
    The value itself carries no runtime data - all information is in the type.

    Example:
    ```mlir
    %c16 = iconst.constant : !iconst.val<16 : i32>
    %c42 = iconst.constant : !iconst.val<42 : index>
    ```
  }];

  let results = (outs IConst_ValType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def IConst_ValueOp : IConst_Op<"value", [Pure]> {
  let summary = "Extract the integer value from an iconst type";
  let description = [{
    Converts a type-level constant to a regular SSA value.
    This operation folds to `arith.constant` during canonicalization.

    Example:
    ```mlir
    %c = iconst.constant : !iconst.val<16 : i32>
    %x = iconst.value %c : !iconst.val<16 : i32> -> i32
    // Folds to: %x = arith.constant 16 : i32
    ```
  }];

  let arguments = (ins IConst_ValType:$input);
  let results = (outs AnyTypeOf<[AnyInteger, Index]>:$result);

  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";

  let hasFolder = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Arithmetic Operations (produce new iconst types)
//===----------------------------------------------------------------------===//

def IConst_AddOp : IConst_Op<"add", [Pure]> {
  let summary = "Type-level addition";
  let description = [{
    Adds two iconst values, producing a new iconst type with the sum.
    The computation happens at compile time.

    Example:
    ```mlir
    %a = iconst.constant : !iconst.val<10 : i32>
    %b = iconst.constant : !iconst.val<6 : i32>
    %c = iconst.add %a, %b : !iconst.val<10 : i32>, !iconst.val<6 : i32>
                           -> !iconst.val<16 : i32>
    ```
  }];

  let arguments = (ins IConst_ValType:$lhs, IConst_ValType:$rhs);
  let results = (outs IConst_ValType:$result);

  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";

  let hasFolder = 1;
  let hasVerifier = 1;
}

def IConst_SubOp : IConst_Op<"sub", [Pure]> {
  let summary = "Type-level subtraction";

  let arguments = (ins IConst_ValType:$lhs, IConst_ValType:$rhs);
  let results = (outs IConst_ValType:$result);

  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";

  let hasFolder = 1;
  let hasVerifier = 1;
}

def IConst_MulOp : IConst_Op<"mul", [Pure]> {
  let summary = "Type-level multiplication";

  let arguments = (ins IConst_ValType:$lhs, IConst_ValType:$rhs);
  let results = (outs IConst_ValType:$result);

  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";

  let hasFolder = 1;
  let hasVerifier = 1;
}

def IConst_DivOp : IConst_Op<"div", [Pure]> {
  let summary = "Type-level division (signed)";

  let arguments = (ins IConst_ValType:$lhs, IConst_ValType:$rhs);
  let results = (outs IConst_ValType:$result);

  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";

  let hasFolder = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Comparison Operations
//===----------------------------------------------------------------------===//

def IConst_CmpEqOp : IConst_Op<"cmp_eq", [Pure]> {
  let summary = "Type-level equality comparison";
  let description = [{
    Compares two iconst values for equality, producing an i1 iconst.

    Example:
    ```mlir
    %a = iconst.constant : !iconst.val<16 : i32>
    %b = iconst.constant : !iconst.val<16 : i32>
    %eq = iconst.cmp_eq %a, %b : ... -> !iconst.val<1 : i1>  // true
    ```
  }];

  let arguments = (ins IConst_ValType:$lhs, IConst_ValType:$rhs);
  let results = (outs IConst_ValType:$result);

  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";

  let hasFolder = 1;
}

def IConst_CmpLtOp : IConst_Op<"cmp_lt", [Pure]> {
  let summary = "Type-level less-than comparison (signed)";

  let arguments = (ins IConst_ValType:$lhs, IConst_ValType:$rhs);
  let results = (outs IConst_ValType:$result);

  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";

  let hasFolder = 1;
}

#endif // ICONST_DIALECT_TD
