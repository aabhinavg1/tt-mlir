// RUN: ttmlir-opt %s --pass-pipeline='builtin.module(ttir-tile-matmul)' | FileCheck %s

module {
  func.func @forward(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    %0 = "ttir.matmul"(%arg0, %arg1) : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// CHECK-LABEL: func.func @forward
// CHECK: %[[A:.+]] = "ttir.reshape"(%arg0) <{shape = [4 : i32, 64 : i32, 32 : i32]}> : (tensor<64x128xbf16>) -> tensor<4x64x32xbf16>
// CHECK: %[[B:.+]] = "ttir.reshape"(%arg1) <{shape = [4 : i32, 32 : i32, 96 : i32]}> : (tensor<128x96xbf16>) -> tensor<4x32x96xbf16>
// CHECK: %[[MM:.+]] = "ttir.matmul"(%[[A]], %[[B]])
// CHECK-SAME: (tensor<4x64x32xbf16>, tensor<4x32x96xbf16>) -> tensor<4x64x96xbf16>
// CHECK: "ttir.sum"(%[[MM]]) <{dim_arg = [0 : i32], keep_dim = false}>
// CHECK: return