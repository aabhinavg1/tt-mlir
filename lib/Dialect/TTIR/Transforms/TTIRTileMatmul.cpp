// SPDX-FileCopyrightText: (c) 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"
#include "ttmlir/Dialect/TTIR/Transforms/Passes.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir::tt::ttir {

#define GEN_PASS_DEF_TTIRTILEMATMUL
#include "ttmlir/Dialect/TTIR/Transforms/Passes.h.inc"

namespace {

/// Rewrite 2D ttir.matmul into:
///   reshape(A) -> [tiles, M, T]
///   reshape(B) -> [tiles, T, N]
///   batched matmul -> [tiles, M, N]
///   sum over dim 0 -> [M, N]
class TileMatmulPattern : public OpRewritePattern<MatmulOp> {
public:
  using OpRewritePattern<MatmulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MatmulOp op,
                                PatternRewriter &rewriter) const override {
    // We need to avoid infinite rewriting if something re-matches.
    // (Not strictly needed once we replace with sum, but safe.)
    static constexpr llvm::StringLiteral kDone = "ttir.tile_matmul.done";
    if (op->hasAttr(kDone))
      return failure();



    auto aTy = dyn_cast<RankedTensorType>(op.getA().getType());
    auto bTy = dyn_cast<RankedTensorType>(op.getB().getType());
    auto outTy = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!aTy || !bTy || !outTy)
      return failure();

    //  take Only 2D inputs A:[M,K], B:[K,N]
    if (aTy.getRank() != 2 || bTy.getRank() != 2 || outTy.getRank() != 2)
      return failure();

    const int64_t M = aTy.getShape()[0];
    const int64_t K = aTy.getShape()[1];
    const int64_t K2 = bTy.getShape()[0];
    const int64_t N = bTy.getShape()[1];

    if (K <= 0 || M <= 0 || N <= 0)
      return failure();
    if (K != K2)
      return failure();

    // Hardcode tile size T = 32 for the exercise.
    const int64_t T = 32;
    if (K % T != 0)
      return failure();

    const int64_t numTiles = K / T;

    // Element types must match for this simplified version.
    if (aTy.getElementType() != bTy.getElementType())
      return failure();

    // Create tiled types.
    // A: [M,K] -> [tiles, M, T]
    auto aTiledTy = RankedTensorType::get(
        {numTiles, M, T}, aTy.getElementType(), aTy.getEncoding());

    // B: [K,N] -> [tiles, T, N]
    auto bTiledTy = RankedTensorType::get(
        {numTiles, T, N}, bTy.getElementType(), bTy.getEncoding());

    // Batched matmul output: [tiles, M, N]
    auto tilesOutTy = RankedTensorType::get(
        {numTiles, M, N}, outTy.getElementType(), outTy.getEncoding());

    // Insert right where original matmul was.
    rewriter.setInsertionPoint(op);

    // Reshape A
    llvm::SmallVector<int32_t, 4> aShapeI32 = {
        static_cast<int32_t>(numTiles),
        static_cast<int32_t>(M),
        static_cast<int32_t>(T),
    };
    auto aTiled = rewriter.create<ttir::ReshapeOp>(
        op.getLoc(), aTiledTy, op.getA(), rewriter.getI32ArrayAttr(aShapeI32));

    // Reshape B
    llvm::SmallVector<int32_t, 4> bShapeI32 = {
        static_cast<int32_t>(numTiles),
        static_cast<int32_t>(T),
        static_cast<int32_t>(N),
    };
    auto bTiled = rewriter.create<ttir::ReshapeOp>(
        op.getLoc(), bTiledTy, op.getB(), rewriter.getI32ArrayAttr(bShapeI32));

    // Batched matmul: [tiles,M,T] @ [tiles,T,N] -> [tiles,M,N]
    auto mmTiles = rewriter.create<ttir::MatmulOp>(
        op.getLoc(), tilesOutTy, aTiled.getResult(), bTiled.getResult(),
        /*transposeA=*/false, /*transposeB=*/false);

    // Reduce sum over tiles dimension 0: -> [M,N]
    auto dimAttr =
        rewriter.getArrayAttr({rewriter.getI32IntegerAttr(0)});
    auto sum = rewriter.create<ttir::SumOp>(
        op.getLoc(), outTy, mmTiles.getResult(),
        /*keep_dim=*/rewriter.getBoolAttr(false),
        /*dim_arg=*/dimAttr);

    sum->setAttr(kDone, rewriter.getUnitAttr());

    rewriter.replaceOp(op, sum.getResult());
    return success();
  }
};

class TTIRTileMatmulPass : public impl::TTIRTileMatmulBase<TTIRTileMatmulPass> {
public:
  using impl::TTIRTileMatmulBase<TTIRTileMatmulPass>::TTIRTileMatmulBase;

  void runOnOperation() final {
    RewritePatternSet patterns(&getContext());
    patterns.add<TileMatmulPattern>(&getContext());

    GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }
  }
  
};

} // namespace

} // namespace mlir::tt::ttir