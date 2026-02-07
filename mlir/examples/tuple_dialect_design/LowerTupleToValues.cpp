//===- LowerTupleToValues.cpp - Lower tuples to individual values --------===//
//
// This pass eliminates tuple types by replacing them with individual values.
// After this pass, no tuple types or tuple operations remain.
//
// The lowering is straightforward:
// - tuple.pack: eliminated, values forwarded directly
// - tuple.get: replaced with the corresponding input value
// - tuple.unpack: replaced with the input values
// - Function signatures: tuple args/returns expanded to multiple args/returns
//
//===----------------------------------------------------------------------===//

#include "TupleDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
using namespace mlir::tuple;

namespace {

//===----------------------------------------------------------------------===//
// Type Converter
//===----------------------------------------------------------------------===//

/// Type converter that expands tuple types into their element types.
class TupleTypeConverter : public TypeConverter {
public:
  TupleTypeConverter() {
    // Keep non-tuple types as-is
    addConversion([](Type type) { return type; });

    // Convert tuple types to their element types
    addConversion([](TupleType tupleType, SmallVectorImpl<Type> &results) {
      // Empty tuple converts to nothing
      if (tupleType.isEmpty())
        return success();

      // Expand tuple to its element types
      for (Type elemType : tupleType.getElementTypes())
        results.push_back(elemType);
      return success();
    });

    // Handle tuple -> multiple values materialization
    addArgumentMaterialization([](OpBuilder &builder, TupleType tupleType,
                                  ValueRange inputs,
                                  Location loc) -> std::optional<Value> {
      // If someone needs a tuple value from individual values, pack them
      if (inputs.size() != tupleType.size())
        return std::nullopt;
      return builder.create<PackOp>(loc, inputs).getResult();
    });

    addSourceMaterialization([](OpBuilder &builder, Type type, ValueRange inputs,
                                Location loc) -> std::optional<Value> {
      if (inputs.size() == 1)
        return inputs[0];
      return std::nullopt;
    });

    addTargetMaterialization([](OpBuilder &builder, Type type, ValueRange inputs,
                                Location loc) -> std::optional<Value> {
      if (inputs.size() == 1)
        return inputs[0];
      return std::nullopt;
    });
  }
};

//===----------------------------------------------------------------------===//
// Operation Lowering Patterns
//===----------------------------------------------------------------------===//

/// Lower tuple.pack by replacing uses with the input values.
/// The pack itself produces a tuple, but all uses should be through
/// get/unpack which we also lower.
struct LowerPackOp : public OpConversionPattern<PackOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(PackOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Replace the tuple result with the individual values
    // The type converter handles the 1-to-many replacement
    rewriter.replaceOp(op, adaptor.getInputs());
    return success();
  }
};

/// Lower tuple.get by forwarding the corresponding input value.
struct LowerGetOp : public OpConversionPattern<GetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(GetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The tuple has been converted to multiple values
    // Just pick the right one
    int64_t index = op.getIndex();

    // adaptor.getTuple() returns the converted values (multiple if tuple)
    // We need to get the value at the index
    Value result = adaptor.getTuple()[index];
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Lower tuple.unpack by forwarding all input values.
struct LowerUnpackOp : public OpConversionPattern<UnpackOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UnpackOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The tuple has been converted to multiple values - just forward them
    rewriter.replaceOp(op, adaptor.getTuple());
    return success();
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

    // Tuple ops are illegal after this pass
    target.addIllegalDialect<TupleDialect>();

    // All other ops are legal
    target.addLegalDialect<func::FuncDialect>();
    target.markUnknownOpDynamicallyLegal([](Operation *op) { return true; });

    // Function signatures need to be converted
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });

    target.addDynamicallyLegalOp<func::CallOp>([&](func::CallOp op) {
      return typeConverter.isLegal(op);
    });

    target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
      return typeConverter.isLegal(op);
    });

    // Add lowering patterns
    RewritePatternSet patterns(context);
    patterns.add<LowerPackOp, LowerGetOp, LowerUnpackOp>(typeConverter, context);

    // Add function signature conversion
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);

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

} // namespace tuple
} // namespace mlir
