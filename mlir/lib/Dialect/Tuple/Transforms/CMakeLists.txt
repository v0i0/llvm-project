add_mlir_dialect_library(MLIRTupleTransforms
  LowerTupleToValues.cpp

  LINK_LIBS PUBLIC
  MLIRTupleDialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  )
