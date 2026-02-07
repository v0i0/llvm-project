//===- TupleOps.cpp - Tuple dialect operations ---------------------------===//
//
// Implementation of tuple dialect operations.
//
//===----------------------------------------------------------------------===//

#include "TupleDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::tuple;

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
       llvm::enumerate(llvm::zip(getInputs(), tupleType.getElementTypes()))) {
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
  Type expectedType = tupleType.getElementType(index);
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
       llvm::enumerate(llvm::zip(getResults(), tupleType.getElementTypes()))) {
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

void UnpackOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                           MLIRContext *context) {
  patterns.add<UnpackPackFold>(context);
}

//===----------------------------------------------------------------------===//
// TableGen'd op method definitions
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "TupleOps.cpp.inc"

//===----------------------------------------------------------------------===//
// Dialect initialization
//===----------------------------------------------------------------------===//

void TupleDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "TupleTypes.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "TupleOps.cpp.inc"
      >();
}
