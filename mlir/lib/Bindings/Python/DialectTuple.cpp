//===- DialectTuple.cpp - Nanobind module for Tuple dialect ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Bindings/Python/NanobindUtils.h"

#include "mlir-c/Dialect/Tuple.h"
#include "mlir-c/IR.h"
#include "mlir-c/Support.h"
#include "mlir/Bindings/Python/IRCore.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

namespace nb = nanobind;

using namespace nanobind::literals;
using namespace mlir;
using namespace mlir::python::nanobind_adaptors;

static void populateDialectTupleSubmodule(nanobind::module_ &m) {
  // The builtin TupleType is already exposed via core Python bindings.
  // This module just provides the dialect registration.
}

NB_MODULE(_mlirDialectsTuple, m) {
  m.doc() = "MLIR Tuple Dialect";
  populateDialectTupleSubmodule(m);
}
