//===- IConstOps.cpp - IConst dialect operations --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/IConst/IR/IConstDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::iconst;

//===----------------------------------------------------------------------===//
// IConst Dialect
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/IConst/IR/IConstDialect.cpp.inc"

void IConstDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "mlir/Dialect/IConst/IR/IConstTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "mlir/Dialect/IConst/IR/IConstOps.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// ValType
//===----------------------------------------------------------------------===//

#define GET_TYPEDEF_CLASSES
#include "mlir/Dialect/IConst/IR/IConstTypes.cpp.inc"

unsigned ValType::getBitWidth() const {
  Type intType = getIntegerType();
  if (intType.isIndex())
    return 64; // Assume 64-bit for index
  return intType.getIntOrFloatBitWidth();
}

bool ValType::isIndex() const { return getIntegerType().isIndex(); }

ValType ValType::getI32(MLIRContext *ctx, int32_t value) {
  return ValType::get(ctx, static_cast<int64_t>(value),
                      IntegerType::get(ctx, 32));
}

ValType ValType::getI64(MLIRContext *ctx, int64_t value) {
  return ValType::get(ctx, value, IntegerType::get(ctx, 64));
}

ValType ValType::getIndex(MLIRContext *ctx, int64_t value) {
  return ValType::get(ctx, value, IndexType::get(ctx));
}

LogicalResult ValType::verify(function_ref<InFlightDiagnostic()> emitError,
                              int64_t value, Type integerType) {
  if (!integerType.isIntOrIndex())
    return emitError() << "underlying type must be integer or index, got "
                       << integerType;
  return success();
}

//===----------------------------------------------------------------------===//
// IConst Operations
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "mlir/Dialect/IConst/IR/IConstOps.cpp.inc"

//===----------------------------------------------------------------------===//
// ValueOp
//===----------------------------------------------------------------------===//

LogicalResult ValueOp::verify() {
  ValType inputType = llvm::cast<ValType>(getInput().getType());
  Type resultType = getResult().getType();

  if (inputType.getIntegerType() != resultType)
    return emitOpError("result type ")
           << resultType << " must match iconst underlying type "
           << inputType.getIntegerType();

  return success();
}

OpFoldResult ValueOp::fold(FoldAdaptor adaptor) {
  // Fold to an IntegerAttr with the constant value
  ValType inputType = llvm::cast<ValType>(getInput().getType());
  int64_t value = inputType.getValue();
  Type resultType = getResult().getType();

  if (resultType.isIndex())
    return IntegerAttr::get(resultType, value);

  return IntegerAttr::get(resultType, value);
}

//===----------------------------------------------------------------------===//
// AddOp
//===----------------------------------------------------------------------===//

LogicalResult AddOp::verify() {
  ValType lhsType = llvm::cast<ValType>(getLhs().getType());
  ValType rhsType = llvm::cast<ValType>(getRhs().getType());
  ValType resultType = llvm::cast<ValType>(getResult().getType());

  // Check that underlying integer types match
  if (lhsType.getIntegerType() != rhsType.getIntegerType())
    return emitOpError("operand types must have matching underlying types, got ")
           << lhsType.getIntegerType() << " and " << rhsType.getIntegerType();

  if (lhsType.getIntegerType() != resultType.getIntegerType())
    return emitOpError("result type must have same underlying type as operands");

  // Verify the computed value is correct
  int64_t expectedValue = lhsType.getValue() + rhsType.getValue();
  if (resultType.getValue() != expectedValue)
    return emitOpError("result value ")
           << resultType.getValue() << " doesn't match expected sum "
           << expectedValue;

  return success();
}

OpFoldResult AddOp::fold(FoldAdaptor adaptor) {
  // This operation is already "folded" in the sense that the result type
  // contains the computed value. Return nullptr to keep the op.
  return nullptr;
}

//===----------------------------------------------------------------------===//
// SubOp
//===----------------------------------------------------------------------===//

LogicalResult SubOp::verify() {
  ValType lhsType = llvm::cast<ValType>(getLhs().getType());
  ValType rhsType = llvm::cast<ValType>(getRhs().getType());
  ValType resultType = llvm::cast<ValType>(getResult().getType());

  if (lhsType.getIntegerType() != rhsType.getIntegerType())
    return emitOpError("operand types must have matching underlying types");

  if (lhsType.getIntegerType() != resultType.getIntegerType())
    return emitOpError("result type must have same underlying type as operands");

  int64_t expectedValue = lhsType.getValue() - rhsType.getValue();
  if (resultType.getValue() != expectedValue)
    return emitOpError("result value doesn't match expected difference");

  return success();
}

OpFoldResult SubOp::fold(FoldAdaptor adaptor) { return nullptr; }

//===----------------------------------------------------------------------===//
// MulOp
//===----------------------------------------------------------------------===//

LogicalResult MulOp::verify() {
  ValType lhsType = llvm::cast<ValType>(getLhs().getType());
  ValType rhsType = llvm::cast<ValType>(getRhs().getType());
  ValType resultType = llvm::cast<ValType>(getResult().getType());

  if (lhsType.getIntegerType() != rhsType.getIntegerType())
    return emitOpError("operand types must have matching underlying types");

  if (lhsType.getIntegerType() != resultType.getIntegerType())
    return emitOpError("result type must have same underlying type as operands");

  int64_t expectedValue = lhsType.getValue() * rhsType.getValue();
  if (resultType.getValue() != expectedValue)
    return emitOpError("result value doesn't match expected product");

  return success();
}

OpFoldResult MulOp::fold(FoldAdaptor adaptor) { return nullptr; }

//===----------------------------------------------------------------------===//
// DivOp
//===----------------------------------------------------------------------===//

LogicalResult DivOp::verify() {
  ValType lhsType = llvm::cast<ValType>(getLhs().getType());
  ValType rhsType = llvm::cast<ValType>(getRhs().getType());
  ValType resultType = llvm::cast<ValType>(getResult().getType());

  if (lhsType.getIntegerType() != rhsType.getIntegerType())
    return emitOpError("operand types must have matching underlying types");

  if (lhsType.getIntegerType() != resultType.getIntegerType())
    return emitOpError("result type must have same underlying type as operands");

  if (rhsType.getValue() == 0)
    return emitOpError("division by zero");

  int64_t expectedValue = lhsType.getValue() / rhsType.getValue();
  if (resultType.getValue() != expectedValue)
    return emitOpError("result value doesn't match expected quotient");

  return success();
}

OpFoldResult DivOp::fold(FoldAdaptor adaptor) { return nullptr; }

//===----------------------------------------------------------------------===//
// CmpEqOp
//===----------------------------------------------------------------------===//

OpFoldResult CmpEqOp::fold(FoldAdaptor adaptor) { return nullptr; }

//===----------------------------------------------------------------------===//
// CmpLtOp
//===----------------------------------------------------------------------===//

OpFoldResult CmpLtOp::fold(FoldAdaptor adaptor) { return nullptr; }
