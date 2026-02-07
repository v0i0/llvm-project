//===- Passes.h - Tuple dialect passes --------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_TUPLE_TRANSFORMS_PASSES_H_
#define MLIR_DIALECT_TUPLE_TRANSFORMS_PASSES_H_

#include "mlir/Pass/Pass.h"

namespace mlir {
namespace tuple {

/// Create a pass that lowers tuple types to individual values.
std::unique_ptr<Pass> createLowerTupleToValuesPass();

/// Register all tuple dialect passes.
void registerTuplePasses();

} // namespace tuple
} // namespace mlir

#endif // MLIR_DIALECT_TUPLE_TRANSFORMS_PASSES_H_
