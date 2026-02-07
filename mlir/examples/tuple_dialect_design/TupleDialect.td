//===- TupleDialect.td - Tuple dialect definitions ---------*- tablegen -*-===//
//
// Defines a tuple dialect with variadic type parameters.
//
//===----------------------------------------------------------------------===//

#ifndef TUPLE_DIALECT_TD
#define TUPLE_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Dialect definition
//===----------------------------------------------------------------------===//

def Tuple_Dialect : Dialect {
  let name = "tuple";
  let summary = "A dialect for tuple types with variadic elements";
  let cppNamespace = "::mlir::tuple";

  let useDefaultTypePrinterParser = 1;
  let useFoldAPI = kEmitFoldAdaptorFolder;
}

//===----------------------------------------------------------------------===//
// Type definitions
//===----------------------------------------------------------------------===//

class Tuple_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Tuple_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Tuple_TupleType : Tuple_Type<"Tuple", "tuple"> {
  let summary = "A tuple type with variadic element types";
  let description = [{
    A tuple type that can hold any number of elements of potentially
    different types.

    Syntax:
    ```
    tuple-type ::= `!tuple.tuple` `<` type-list `>`
    tuple-type ::= `!tuple.tuple` `<` `>`   // empty tuple
    ```

    Examples:
    ```mlir
    !tuple.tuple<>                    // empty tuple (unit)
    !tuple.tuple<i32>                 // single element
    !tuple.tuple<i32, f32, i64>       // three elements
    !tuple.tuple<!tuple.tuple<i32>>   // nested tuple
    ```
  }];

  // The key: ArrayRefParameter allows variadic type parameters!
  let parameters = (ins ArrayRefParameter<"Type">:$elementTypes);

  let assemblyFormat = "`<` $elementTypes `>`";

  let builders = [
    TypeBuilder<(ins "ArrayRef<Type>":$elementTypes), [{
      return $_get($_ctxt, elementTypes);
    }]>,
    // Convenience builder for empty tuple
    TypeBuilder<(ins), [{
      return $_get($_ctxt, ArrayRef<Type>{});
    }]>
  ];

  let extraClassDeclaration = [{
    /// Return the number of elements in the tuple.
    size_t size() const { return getElementTypes().size(); }

    /// Return true if this is an empty tuple.
    bool isEmpty() const { return size() == 0; }

    /// Get element type at index.
    Type getElementType(size_t index) const {
      assert(index < size() && "index out of bounds");
      return getElementTypes()[index];
    }
  }];
}

// Predicate for matching tuple types
def IsTupleType : CPred<"::llvm::isa<::mlir::tuple::TupleType>($_self)">;
def AnyTuple : Type<IsTupleType, "tuple type">;

//===----------------------------------------------------------------------===//
// Operation definitions
//===----------------------------------------------------------------------===//

class Tuple_Op<string mnemonic, list<Trait> traits = []>
    : Op<Tuple_Dialect, mnemonic, traits>;

def Tuple_PackOp : Tuple_Op<"pack", [Pure]> {
  let summary = "Pack values into a tuple";
  let description = [{
    Creates a tuple from individual values.

    Example:
    ```mlir
    %t = tuple.pack %a, %b, %c : (i32, f32, i64) -> !tuple.tuple<i32, f32, i64>
    ```
  }];

  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs AnyTuple:$result);

  let assemblyFormat = [{
    $inputs attr-dict `:` functional-type($inputs, $result)
  }];

  let builders = [
    OpBuilder<(ins "ValueRange":$inputs), [{
      SmallVector<Type> types;
      for (Value v : inputs)
        types.push_back(v.getType());
      auto tupleType = TupleType::get($_builder.getContext(), types);
      build($_builder, $_state, tupleType, inputs);
    }]>
  ];

  let hasVerifier = 1;
}

def Tuple_GetOp : Tuple_Op<"get", [Pure]> {
  let summary = "Extract a single element from a tuple";
  let description = [{
    Extracts the element at the given index from a tuple.

    Example:
    ```mlir
    %x = tuple.get %t[0] : !tuple.tuple<i32, f32, i64> -> i32
    %y = tuple.get %t[1] : !tuple.tuple<i32, f32, i64> -> f32
    ```
  }];

  let arguments = (ins
    AnyTuple:$tuple,
    I64Attr:$index
  );
  let results = (outs AnyType:$result);

  let assemblyFormat = [{
    $tuple `[` $index `]` attr-dict `:` type($tuple) `->` type($result)
  }];

  let hasVerifier = 1;
  let hasFolder = 1;  // Can fold: get(pack(...), i) -> inputs[i]
}

def Tuple_UnpackOp : Tuple_Op<"unpack", [Pure]> {
  let summary = "Unpack all elements from a tuple";
  let description = [{
    Extracts all elements from a tuple as separate values.

    Example:
    ```mlir
    %a, %b, %c = tuple.unpack %t : !tuple.tuple<i32, f32, i64> -> (i32, f32, i64)
    ```
  }];

  let arguments = (ins AnyTuple:$tuple);
  let results = (outs Variadic<AnyType>:$results);

  let assemblyFormat = [{
    $tuple attr-dict `:` type($tuple) `->` functional-type(operands, $results)
  }];

  let builders = [
    OpBuilder<(ins "Value":$tuple), [{
      auto tupleType = ::llvm::cast<TupleType>(tuple.getType());
      build($_builder, $_state, tupleType.getElementTypes(), tuple);
    }]>
  ];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;  // Can canonicalize: unpack(pack(...)) -> ...
}

#endif // TUPLE_DIALECT_TD
