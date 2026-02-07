//===- Tuple.h - C interface for the Tuple dialect ----------------*- C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_C_DIALECT_TUPLE_H
#define MLIR_C_DIALECT_TUPLE_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Tuple, tuple);

// Note: TupleType C API functions are provided by the core MLIR C API
// in mlir-c/BuiltinTypes.h (mlirTupleTypeGet, mlirTupleTypeGetNumTypes, etc.)

#ifdef __cplusplus
}
#endif

#endif // MLIR_C_DIALECT_TUPLE_H
