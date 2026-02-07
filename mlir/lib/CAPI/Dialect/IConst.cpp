//===- IConst.cpp - C interface for the IConst dialect --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir-c/Dialect/IConst.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/Dialect/IConst/IR/IConstDialect.h"

using namespace mlir;
using namespace mlir::iconst;

//===----------------------------------------------------------------------===//
// Dialect API
//===----------------------------------------------------------------------===//

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(IConst, iconst, mlir::iconst::IConstDialect)

//===----------------------------------------------------------------------===//
// ValType
//===----------------------------------------------------------------------===//

bool mlirTypeIsIConstValType(MlirType type) {
  return llvm::isa<ValType>(unwrap(type));
}

MlirType mlirIConstValTypeGet(MlirContext ctx, int64_t value,
                               MlirType integerType) {
  return wrap(ValType::get(unwrap(ctx), value, unwrap(integerType)));
}

int64_t mlirIConstValTypeGetValue(MlirType type) {
  return llvm::cast<ValType>(unwrap(type)).getValue();
}

MlirType mlirIConstValTypeGetIntegerType(MlirType type) {
  return wrap(llvm::cast<ValType>(unwrap(type)).getIntegerType());
}
