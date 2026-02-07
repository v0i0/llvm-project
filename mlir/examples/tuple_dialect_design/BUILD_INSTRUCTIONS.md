# Building the Tuple Dialect

To build the tuple dialect as a real MLIR dialect:

## 1. Create Directory Structure

```
mlir/
├── include/mlir/Dialect/Tuple/
│   ├── CMakeLists.txt
│   ├── TupleDialect.h
│   └── TupleDialect.td        # Copy from examples
├── lib/Dialect/Tuple/
│   ├── CMakeLists.txt
│   └── TupleOps.cpp           # Copy from examples
└── lib/Dialect/Tuple/Transforms/
    ├── CMakeLists.txt
    └── LowerTupleToValues.cpp # Copy from examples
```

## 2. Create CMakeLists.txt Files

### mlir/include/mlir/Dialect/Tuple/CMakeLists.txt
```cmake
add_mlir_dialect(TupleOps tuple)

set(LLVM_TARGET_DEFINITIONS TupleDialect.td)
mlir_tablegen(TupleDialect.h.inc -gen-dialect-decls)
mlir_tablegen(TupleDialect.cpp.inc -gen-dialect-defs)
mlir_tablegen(TupleOps.h.inc -gen-op-decls)
mlir_tablegen(TupleOps.cpp.inc -gen-op-defs)
mlir_tablegen(TupleTypes.h.inc -gen-typedef-decls)
mlir_tablegen(TupleTypes.cpp.inc -gen-typedef-defs)

add_public_tablegen_target(MLIRTupleOpsIncGen)
add_dependencies(mlir-headers MLIRTupleOpsIncGen)
```

### mlir/lib/Dialect/Tuple/CMakeLists.txt
```cmake
add_mlir_dialect_library(MLIRTupleDialect
  TupleOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Tuple

  DEPENDS
  MLIRTupleOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
)
```

### mlir/lib/Dialect/Tuple/Transforms/CMakeLists.txt
```cmake
add_mlir_dialect_library(MLIRTupleTransforms
  LowerTupleToValues.cpp

  DEPENDS
  MLIRTupleOpsIncGen

  LINK_LIBS PUBLIC
  MLIRTupleDialect
  MLIRFuncDialect
  MLIRTransforms
)
```

## 3. Create Header File

### mlir/include/mlir/Dialect/Tuple/TupleDialect.h
```cpp
#ifndef MLIR_DIALECT_TUPLE_TUPLEDIALECT_H
#define MLIR_DIALECT_TUPLE_TUPLEDIALECT_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// Include generated dialect declaration
#include "mlir/Dialect/Tuple/TupleDialect.h.inc"

// Include generated type declarations
#define GET_TYPEDEF_CLASSES
#include "mlir/Dialect/Tuple/TupleTypes.h.inc"

// Include generated op declarations
#define GET_OP_CLASSES
#include "mlir/Dialect/Tuple/TupleOps.h.inc"

namespace mlir {
namespace tuple {

/// Create pass to lower tuple to individual values
std::unique_ptr<Pass> createLowerTupleToValuesPass();

} // namespace tuple
} // namespace mlir

#endif // MLIR_DIALECT_TUPLE_TUPLEDIALECT_H
```

## 4. Register in MLIR

### Add to mlir/include/mlir/Dialect/CMakeLists.txt:
```cmake
add_subdirectory(Tuple)
```

### Add to mlir/lib/Dialect/CMakeLists.txt:
```cmake
add_subdirectory(Tuple)
```

### Add to mlir/include/mlir/InitAllDialects.h:
```cpp
#include "mlir/Dialect/Tuple/TupleDialect.h"

inline void registerAllDialects(DialectRegistry &registry) {
  // ... existing dialects ...
  registry.insert<tuple::TupleDialect>();
}
```

## 5. Add Python Bindings

### mlir/python/mlir/dialects/TupleOps.td
```tablegen
#ifndef PYTHON_BINDINGS_TUPLE_OPS
#define PYTHON_BINDINGS_TUPLE_OPS

include "mlir/Dialect/Tuple/TupleDialect.td"

#endif
```

### Add to mlir/python/CMakeLists.txt:
```cmake
declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT MLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mlir"
  TD_FILE dialects/TupleOps.td
  SOURCES
    dialects/tuple.py
  DIALECT_NAME tuple)
```

### mlir/python/mlir/dialects/tuple.py
```python
from .._tuple_ops_gen import *
from .._tuple_ops_gen import _Dialect

# Custom Python helpers
def pack(*values):
    """Pack values into a tuple."""
    from . import tuple as tuple_dialect
    return tuple_dialect.PackOp(values).result

def get(tuple_val, index):
    """Get element at index."""
    from . import tuple as tuple_dialect
    tuple_type = tuple_val.type
    elem_type = tuple_type.element_types[index]
    return tuple_dialect.GetOp(elem_type, tuple_val, index).result

def unpack(tuple_val):
    """Unpack all elements."""
    from . import tuple as tuple_dialect
    return tuple_dialect.UnpackOp(tuple_val).results
```

## 6. Build

```bash
cd llvm-project/build
cmake -G Ninja ../llvm \
  -DLLVM_ENABLE_PROJECTS="mlir" \
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
  -DCMAKE_BUILD_TYPE=Release

ninja MLIRTupleDialect MLIRTupleTransforms MLIRPythonModules
```

## 7. Use in Python

```python
from mlir.dialects import tuple

# In a function body:
t = tuple.pack(a, b, c)         # !tuple.tuple<i32, f32, i64>
x = tuple.get(t, 0)             # i32
a, b, c = tuple.unpack(t)       # Unpack all

# Lower tuples away:
pm = PassManager.parse("builtin.module(lower-tuple-to-values)")
pm.run(module.operation)
```

## Estimated Effort

- **Directory setup + CMake**: ~30 minutes
- **Testing & debugging**: ~1-2 hours
- **Python bindings**: ~30 minutes

Total: ~2-3 hours to have a working dialect.
