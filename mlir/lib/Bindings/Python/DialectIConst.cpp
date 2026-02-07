//===- DialectIConst.cpp - Python bindings for IConst dialect -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <nanobind/nanobind.h>

#include "mlir-c/Dialect/IConst.h"
#include "mlir-c/IR.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

namespace nb = nanobind;

NB_MODULE(_mlirDialectsIConst, m) {
  //===--------------------------------------------------------------------===//
  // IConst dialect
  //===--------------------------------------------------------------------===//
  m.def(
      "register_dialect",
      [](MlirContext context, bool load) {
        MlirDialectHandle handle = mlirGetDialectHandle__iconst__();
        mlirDialectHandleRegisterDialect(handle, context);
        if (load) {
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context"), nb::arg("load") = true,
      "Register and optionally load the IConst dialect");

  //===--------------------------------------------------------------------===//
  // ValType
  //===--------------------------------------------------------------------===//
  auto valType =
      mlir::python::nanobind_adaptors::mlir_type_subclass(m, "ValType",
                                                          mlirTypeIsIConstValType)
          .def_classmethod(
              "get",
              [](nb::object cls, int64_t value, MlirType integerType,
                 MlirContext ctx) {
                return cls(mlirIConstValTypeGet(ctx, value, integerType));
              },
              nb::arg("cls"), nb::arg("value"), nb::arg("integer_type"),
              nb::arg("context").none() = nb::none(),
              "Create a ValType with the given value and integer type.")
          .def_property_readonly(
              "value",
              [](MlirType self) { return mlirIConstValTypeGetValue(self); },
              "Returns the value encoded in this type.")
          .def_property_readonly(
              "integer_type",
              [](MlirType self) {
                return mlirIConstValTypeGetIntegerType(self);
              },
              "Returns the underlying integer type.");
}
