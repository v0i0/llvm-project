//===- IConstDialect.h - Integer Constant Types Dialect ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the IConst dialect, which provides type-level integer
// constants similar to std::integral_constant<T, V> in C++.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_ICONST_IR_ICONSTDIALECT_H
#define MLIR_DIALECT_ICONST_IR_ICONSTDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

//===----------------------------------------------------------------------===//
// IConst Dialect
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/IConst/IR/IConstDialect.h.inc"

//===----------------------------------------------------------------------===//
// IConst Types
//===----------------------------------------------------------------------===//

#define GET_TYPEDEF_CLASSES
#include "mlir/Dialect/IConst/IR/IConstTypes.h.inc"

//===----------------------------------------------------------------------===//
// IConst Operations
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "mlir/Dialect/IConst/IR/IConstOps.h.inc"

#endif // MLIR_DIALECT_ICONST_IR_ICONSTDIALECT_H
