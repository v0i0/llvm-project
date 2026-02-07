add_mlir_dialect_library(MLIRIConstDialect
  IConstOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/IConst/IR

  DEPENDS
  MLIRIConstOpsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRBytecodeOpInterface
  MLIRInferTypeOpInterface
  MLIRIR
  MLIRSideEffectInterfaces
)
