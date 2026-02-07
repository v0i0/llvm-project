// Example usage of the iconst dialect (hypothetical)
//
// The iconst dialect provides std::integral_constant<T, V> for MLIR

module {
  //===--------------------------------------------------------------------===//
  // Basic Usage: Type-level constants
  //===--------------------------------------------------------------------===//

  // Materialize: convert type-level constant to SSA value
  func.func @basic_materialize() -> (i32, index) {
    // The type !iconst.val<i32, 16> IS the constant 16
    // materialize extracts it as an SSA value
    %x = iconst.materialize : !iconst.val<i32, 16> -> i32

    // Same for index type
    %idx = iconst.materialize : !iconst.val<index, 42> -> index

    // After canonicalization, these fold to:
    //   %x = arith.constant 16 : i32
    //   %idx = arith.constant 42 : index

    return %x, %idx : i32, index
  }

  //===--------------------------------------------------------------------===//
  // Use Case 1: Compile-time buffer sizes
  //===--------------------------------------------------------------------===//

  // The SIZE is part of the TYPE, not just an attribute
  func.func @sized_buffer_add(
      %a: memref<1024xf32>,  // Could use !iconst for parametric size
      %b: memref<1024xf32>,
      %c: memref<1024xf32>
  ) {
    // With iconst, you could have:
    //   %a: memref<?xf32, !iconst.val<index, 1024>>
    // And the type system ensures sizes match

    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index

    scf.for %i = %c0 to %c1024 step %c1 {
      %av = memref.load %a[%i] : memref<1024xf32>
      %bv = memref.load %b[%i] : memref<1024xf32>
      %cv = arith.addf %av, %bv : f32
      memref.store %cv, %c[%i] : memref<1024xf32>
    }
    return
  }

  //===--------------------------------------------------------------------===//
  // Use Case 2: Type-safe SIMD widths
  //===--------------------------------------------------------------------===//

  // Pass SIMD width as a type-level constant
  func.func @simd_add_generic(
      %a: memref<?xf32>,
      %b: memref<?xf32>,
      %c: memref<?xf32>,
      %width_type: !iconst.val<index, 8>  // Compile-time: SIMD width is 8
  ) {
    // Materialize the width for use in loop
    %width = iconst.materialize : !iconst.val<index, 8> -> index

    %c0 = arith.constant 0 : index
    %size = memref.dim %a, %c0 : memref<?xf32>

    // Compiler knows width=8 at compile time, can optimize accordingly
    scf.for %i = %c0 to %size step %width {
      // Vector operations with width 8
    }
    return
  }

  //===--------------------------------------------------------------------===//
  // Use Case 3: Type-level unroll factors
  //===--------------------------------------------------------------------===//

  // Different instantiations for different unroll factors
  // (similar to C++ template specialization)

  func.func @unrolled_loop_4() {
    %factor = iconst.materialize : !iconst.val<index, 4> -> index
    // Loop unrolled by 4
    return
  }

  func.func @unrolled_loop_8() {
    %factor = iconst.materialize : !iconst.val<index, 8> -> index
    // Loop unrolled by 8
    return
  }

  //===--------------------------------------------------------------------===//
  // Use Case 4: Matrix dimensions (type-level linear algebra)
  //===--------------------------------------------------------------------===//

  // Type encodes matrix dimensions
  // !matrix<M, K> × !matrix<K, N> = !matrix<M, N>

  // With iconst, you could define:
  //   !matrix<M, K> = tensor<?x?xf32, !iconst.val<index, M>, !iconst.val<index, K>>

  // Then matrix multiply would type-check dimensions:
  func.func @matmul_typed(
      // A is 4×8
      %a: tensor<4x8xf32>,
      // B is 8×16 - inner dimensions match!
      %b: tensor<8x16xf32>
      // Result is 4×16
  ) -> tensor<4x16xf32> {
    %c0 = arith.constant 0.0 : f32
    %init = tensor.empty() : tensor<4x16xf32>
    %filled = linalg.fill ins(%c0 : f32) outs(%init : tensor<4x16xf32>) -> tensor<4x16xf32>

    // If dimensions were iconst types, type checker would verify
    // that A's columns (8) == B's rows (8)
    %result = linalg.matmul
        ins(%a, %b : tensor<4x8xf32>, tensor<8x16xf32>)
        outs(%filled : tensor<4x16xf32>) -> tensor<4x16xf32>

    return %result : tensor<4x16xf32>
  }

  //===--------------------------------------------------------------------===//
  // Use Case 5: Tuple with compile-time index
  //===--------------------------------------------------------------------===//

  // Combine with our tuple dialect!
  // tuple.get could use iconst for the index:

  func.func @tuple_with_iconst(%t: tuple<i32, f32, i64>) -> f32 {
    // Instead of: %x = tuple.get %t[1] : tuple<...> -> f32
    // Could be:   %x = tuple.get %t, %idx : tuple<...>, !iconst.val<index, 1> -> f32

    // The index is a TYPE, not a value - fully checked at compile time
    %x = tuple.get %t[1] : tuple<i32, f32, i64> -> f32
    return %x : f32
  }

  //===--------------------------------------------------------------------===//
  // Advanced: Type-level arithmetic (future work)
  //===--------------------------------------------------------------------===//

  // Could support type-level computation:
  //   !iconst.add<!iconst.val<i32, 10>, !iconst.val<i32, 6>>
  //   = !iconst.val<i32, 16>
  //
  // This would enable:
  //   - Type-level dimension calculation
  //   - Concat: tensor<N> ++ tensor<M> = tensor<N+M>
  //   - Reshape verification

}
