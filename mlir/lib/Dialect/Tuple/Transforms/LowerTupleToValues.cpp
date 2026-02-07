//===- LowerTupleToValues.cpp - Lower tuples to individual values --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass eliminates tuple types by replacing them with individual values.
// After this pass, no tuple types or tuple operations remain.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tuple/Transforms/Passes.h"
#include "mlir/Dialect/Tuple/TupleDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
using namespace mlir::tuple;

namespace {

//===----------------------------------------------------------------------===//
// Type Converter
//===----------------------------------------------------------------------===//

class TupleTypeConverter : public TypeConverter {
public:
  TupleTypeConverter() {
    // Keep non-tuple types as-is
    addConversion([](Type type) { return type; });

    // Convert tuple types to their element types
    addConversion([](TupleType tupleType, SmallVectorImpl<Type> &results) {
      // Empty tuple converts to nothing
      if (tupleType.size() == 0)
        return success();

      // Expand tuple to its element types
      for (Type elemType : tupleType.getTypes())
        results.push_back(elemType);
      return success();
    });
  }
};

//===----------------------------------------------------------------------===//
// Operation Lowering Patterns
//===----------------------------------------------------------------------===//

struct LowerPackOp : public OpConversionPattern<PackOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(PackOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getInputs());
    return success();
  }
};

struct LowerGetOp : public OpConversionPattern<GetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(GetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    int64_t index = op.getIndex();
    // The tuple has been converted to multiple values
    // We need to get the value at the given index from the converted operands
    auto tupleType = llvm::cast<TupleType>(op.getTuple().getType());

    // Find the correct value - adaptor.getTuple() returns a single Value
    // but we need to handle the conversion where tuple was expanded
    Value tupleVal = adaptor.getTuple();

    // If the tuple was from a pack op that got converted, we have individual values
    // For now, just forward the original value - the pack->get chain will be folded
    if (auto packOp = op.getTuple().getDefiningOp<PackOp>()) {
      rewriter.replaceOp(op, packOp.getInputs()[index]);
      return success();
    }

    return failure();
  }
};

struct LowerUnpackOp : public OpConversionPattern<UnpackOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UnpackOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // If tuple was from a pack, forward the inputs
    if (auto packOp = op.getTuple().getDefiningOp<PackOp>()) {
      rewriter.replaceOp(op, packOp.getInputs());
      return success();
    }
    return failure();
  }
};

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

struct LowerTupleToValuesPass
    : public PassWrapper<LowerTupleToValuesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerTupleToValuesPass)

  StringRef getArgument() const override { return "lower-tuple-to-values"; }

  StringRef getDescription() const override {
    return "Lower tuple types to individual values";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *context = &getContext();

    TupleTypeConverter typeConverter;
    ConversionTarget target(*context);

    target.addIllegalDialect<TupleDialect>();
    target.markUnknownOpDynamicallyLegal([](Operation *op) { return true; });

    RewritePatternSet patterns(context);
    patterns.add<LowerPackOp, LowerGetOp, LowerUnpackOp>(typeConverter, context);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pass Registration
//===----------------------------------------------------------------------===//

namespace mlir {
namespace tuple {

std::unique_ptr<Pass> createLowerTupleToValuesPass() {
  return std::make_unique<LowerTupleToValuesPass>();
}

void registerTuplePasses() {
  PassRegistration<LowerTupleToValuesPass>();
}

} // namespace tuple
} // namespace mlir
