set(LLVM_TARGET_DEFINITIONS IConstDialect.td)

mlir_tablegen(IConstDialect.h.inc -gen-dialect-decls -dialect=iconst)
mlir_tablegen(IConstDialect.cpp.inc -gen-dialect-defs -dialect=iconst)
mlir_tablegen(IConstTypes.h.inc -gen-typedef-decls -typedefs-dialect=iconst)
mlir_tablegen(IConstTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=iconst)
mlir_tablegen(IConstOps.h.inc -gen-op-decls)
mlir_tablegen(IConstOps.cpp.inc -gen-op-defs)

add_public_tablegen_target(MLIRIConstOpsIncGen)

add_mlir_doc(IConstDialect IConstDialect Dialects/ -gen-dialect-doc -dialect=iconst)
