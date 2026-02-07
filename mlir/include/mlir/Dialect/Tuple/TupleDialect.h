//===- TupleDialect.h - Tuple dialect ---------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_TUPLE_TUPLEDIALECT_H
#define MLIR_DIALECT_TUPLE_TUPLEDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// Include generated dialect declaration
#include "mlir/Dialect/Tuple/TupleDialect.h.inc"

// Include generated op declarations
#define GET_OP_CLASSES
#include "mlir/Dialect/Tuple/TupleOps.h.inc"

#endif // MLIR_DIALECT_TUPLE_TUPLEDIALECT_H
