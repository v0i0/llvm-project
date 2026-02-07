//===- TupleOps.cpp - Tuple dialect operations ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tuple/TupleDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::tuple;

//===----------------------------------------------------------------------===//
// TupleDialect
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tuple/TupleDialect.cpp.inc"

void TupleDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "mlir/Dialect/Tuple/TupleOps.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// PackOp
//===----------------------------------------------------------------------===//

LogicalResult PackOp::verify() {
  auto tupleType = llvm::cast<TupleType>(getResult().getType());

  // Verify element count matches
  if (tupleType.size() != getInputs().size()) {
    return emitOpError("element count mismatch: tuple has ")
           << tupleType.size() << " elements but got " << getInputs().size()
           << " inputs";
  }

  // Verify each element type matches
  for (auto [idx, pair] :
       llvm::enumerate(llvm::zip(getInputs(), tupleType.getTypes()))) {
    auto [input, expectedType] = pair;
    if (input.getType() != expectedType) {
      return emitOpError("type mismatch at index ")
             << idx << ": expected " << expectedType << " but got "
             << input.getType();
    }
  }

  return success();
}

//===----------------------------------------------------------------------===//
// GetOp
//===----------------------------------------------------------------------===//

LogicalResult GetOp::verify() {
  auto tupleType = llvm::cast<TupleType>(getTuple().getType());
  int64_t index = getIndex();

  // Verify index is in bounds
  if (index < 0 || static_cast<size_t>(index) >= tupleType.size()) {
    return emitOpError("index ")
           << index << " is out of bounds for tuple with " << tupleType.size()
           << " elements";
  }

  // Verify result type matches element type
  Type expectedType = tupleType.getType(index);
  if (getResult().getType() != expectedType) {
    return emitOpError("result type ")
           << getResult().getType() << " does not match element type "
           << expectedType << " at index " << index;
  }

  return success();
}

/// Fold: tuple.get(tuple.pack(...), i) -> inputs[i]
OpFoldResult GetOp::fold(FoldAdaptor adaptor) {
  // Check if the tuple comes from a pack operation
  if (auto packOp = getTuple().getDefiningOp<PackOp>()) {
    int64_t index = getIndex();
    return packOp.getInputs()[index];
  }
  return {};
}

//===----------------------------------------------------------------------===//
// UnpackOp
//===----------------------------------------------------------------------===//

LogicalResult UnpackOp::verify() {
  auto tupleType = llvm::cast<TupleType>(getTuple().getType());

  // Verify result count matches
  if (tupleType.size() != getResults().size()) {
    return emitOpError("element count mismatch: tuple has ")
           << tupleType.size() << " elements but got " << getResults().size()
           << " results";
  }

  // Verify each result type matches
  for (auto [idx, pair] :
       llvm::enumerate(llvm::zip(getResults(), tupleType.getTypes()))) {
    auto [result, expectedType] = pair;
    if (result.getType() != expectedType) {
      return emitOpError("type mismatch at index ")
             << idx << ": expected " << expectedType << " but got "
             << result.getType();
    }
  }

  return success();
}

/// Canonicalization: tuple.unpack(tuple.pack(...)) -> forward inputs
namespace {
struct UnpackPackFold : public OpRewritePattern<UnpackOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(UnpackOp op,
                                PatternRewriter &rewriter) const override {
    // Check if the tuple comes from a pack operation
    auto packOp = op.getTuple().getDefiningOp<PackOp>();
    if (!packOp)
      return failure();

    // Replace unpack results with pack inputs directly
    rewriter.replaceOp(op, packOp.getInputs());
    return success();
  }
};
} // namespace

void UnpackOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                           MLIRContext *context) {
  patterns.add<UnpackPackFold>(context);
}

//===----------------------------------------------------------------------===//
// TableGen'd op method definitions
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "mlir/Dialect/Tuple/TupleOps.cpp.inc"
