//===- TupleDialect.td - Tuple dialect definitions ---------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines operations for working with the builtin tuple type.
//
//===----------------------------------------------------------------------===//

#ifndef TUPLE_DIALECT_TD
#define TUPLE_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Dialect definition
//===----------------------------------------------------------------------===//

def Tuple_Dialect : Dialect {
  let name = "tuple";
  let summary = "Operations for working with tuple types";
  let cppNamespace = "::mlir::tuple";

  let useDefaultTypePrinterParser = 0;
}

//===----------------------------------------------------------------------===//
// Operation definitions
//===----------------------------------------------------------------------===//

class Tuple_Op<string mnemonic, list<Trait> traits = []>
    : Op<Tuple_Dialect, mnemonic, traits>;

def Tuple_PackOp : Tuple_Op<"pack", [Pure]> {
  let summary = "Pack values into a tuple";
  let description = [{
    Creates a tuple from individual values.

    Example:
    ```mlir
    %t = tuple.pack %a, %b, %c : (i32, f32, i64) -> tuple<i32, f32, i64>
    ```
  }];

  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs AnyTuple:$result);

  let assemblyFormat = [{
    $inputs attr-dict `:` functional-type($inputs, $result)
  }];

  let hasVerifier = 1;
}

def Tuple_GetOp : Tuple_Op<"get", [Pure]> {
  let summary = "Extract a single element from a tuple";
  let description = [{
    Extracts the element at the given index from a tuple.

    Example:
    ```mlir
    %x = tuple.get %t[0] : tuple<i32, f32, i64> -> i32
    %y = tuple.get %t[1] : tuple<i32, f32, i64> -> f32
    ```
  }];

  let arguments = (ins
    AnyTuple:$tuple,
    I64Attr:$index
  );
  let results = (outs AnyType:$result);

  let assemblyFormat = [{
    $tuple `[` $index `]` attr-dict `:` type($tuple) `->` type($result)
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

def Tuple_UnpackOp : Tuple_Op<"unpack", [Pure]> {
  let summary = "Unpack all elements from a tuple";
  let description = [{
    Extracts all elements from a tuple as separate values.

    Example:
    ```mlir
    %a, %b, %c = tuple.unpack %t : tuple<i32, f32, i64> -> (i32, f32, i64)
    ```
  }];

  let arguments = (ins AnyTuple:$tuple);
  let results = (outs Variadic<AnyType>:$results);

  let assemblyFormat = [{
    $tuple attr-dict `:` type($tuple) `->` `(` type($results) `)`
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

#endif // TUPLE_DIALECT_TD
