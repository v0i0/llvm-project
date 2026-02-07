//===- IConst.h - C interface for the IConst dialect --------------*- C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_C_DIALECT_ICONST_H
#define MLIR_C_DIALECT_ICONST_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(IConst, iconst);

//===----------------------------------------------------------------------===//
// ValType
//===----------------------------------------------------------------------===//

/// Checks whether the given type is an iconst.val type.
MLIR_CAPI_EXPORTED bool mlirTypeIsIConstValType(MlirType type);

/// Creates an iconst.val type with the given value and integer type.
MLIR_CAPI_EXPORTED MlirType mlirIConstValTypeGet(MlirContext ctx, int64_t value,
                                                  MlirType integerType);

/// Returns the value encoded in the iconst.val type.
MLIR_CAPI_EXPORTED int64_t mlirIConstValTypeGetValue(MlirType type);

/// Returns the underlying integer type of the iconst.val type.
MLIR_CAPI_EXPORTED MlirType mlirIConstValTypeGetIntegerType(MlirType type);

#ifdef __cplusplus
}
#endif

#endif // MLIR_C_DIALECT_ICONST_H
