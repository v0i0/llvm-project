add_mlir_dialect_library(MLIRTupleDialect
  TupleOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Tuple

  DEPENDS
  MLIRTupleOpsIncGen

  LINK_LIBS PUBLIC
  MLIRBytecodeOpInterface
  MLIRIR
  MLIRSupport
  MLIRSideEffectInterfaces
)

add_subdirectory(Transforms)
