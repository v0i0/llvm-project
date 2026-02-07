//===- Tuple.cpp - C interface for the Tuple dialect ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir-c/Dialect/Tuple.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/Dialect/Tuple/TupleDialect.h"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Dialect API
//===----------------------------------------------------------------------===//

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Tuple, tuple, mlir::tuple::TupleDialect)

// Note: TupleType C API functions are provided by the core MLIR C API
// in BuiltinTypes.cpp (mlirTupleTypeGet, mlirTupleTypeGetNumTypes, etc.)
