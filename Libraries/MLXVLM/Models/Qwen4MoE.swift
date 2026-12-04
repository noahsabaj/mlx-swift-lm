// Copyright © 2026 Apple Inc.
//
// Multimodal VLM port of Qwen4-MoE (`qwen4_moe`) and Qwen3.8-Flash-Next (`qwen4_exp`),
// matching ml-explore/mlx-lm#2140 and #2141 (QSA sparse attention + Gated DeltaNet +
// Hyper-Connections + PLE n-gram embeddings + Qwen3-VL ViT + 3D interleaved MRoPE).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct Qwen4MoEConfiguration: Codable, Sendable {
    public struct TextConfiguration: Codable, Sendable {
        public var hiddenSize: Int
        public var hiddenLayers: Int
        public var attentionHeads: Int
        public var kvHeads: Int
        public var headDim: Int
        public var vocabularySize: Int
        public var rmsNormEps: Float
        public var ropeParameters: [String: StringOrNumber]
        public var eosTokenIds: StringOrNumber
        public var numExperts: Int
        public var numExpertsPerTok: Int
        public var moeIntermediateSize: Int
        public var sharedExpertIntermediateSize: Int
        public var linearNumKeyHeads: Int
        public var linearNumValueHeads: Int
        public var linearKeyHeadDim: Int
        public var linearValueHeadDim: Int
        public var linearConvKernelDim: Int
        public var hcCount: Int
        public var hcLowrank: Int
        public var indexerHeads: Int
        public var indexerKVHeads: Int
        public var indexerHeadDim: Int
        public var indexerBudget: Int
        public var indexerCompressRatio: Int
        public var ngramSize: Int
        public var headsPerNgram: Int
        public var ngramVocabSizeBase: Int
        public var pleEmbedDim: Int
        public var pleLayerIds: [Int]
        public var pleConvKernelSize: Int
        public var seed: Int
        public var layerTypes: [String]
        public var fullAttentionInterval: Int
        public var outputGateType: String
        public var hiddenAct: String
        public var tieWordEmbeddings: Bool

        public var ropeTheta: Float = 0
        public var partialRotaryFactor: Float = 1
        public var mropeSection: [Int] = [11, 11, 10]
        public var eosTokenId: Int = 0

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case hiddenLayers = "num_hidden_layers"
            case attentionHeads = "num_attention_heads"
            case kvHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case vocabularySize = "vocab_size"
            case rmsNormEps = "rms_norm_eps"
            case ropeParameters = "rope_parameters"
            case eosTokenIds = "eos_token_id"
            case numExperts = "num_experts"
            case numExpertsPerTok = "num_experts_per_tok"
            case moeIntermediateSize = "moe_intermediate_size"
            case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
            case linearNumKeyHeads = "linear_num_key_heads"
            case linearNumValueHeads = "linear_num_value_heads"
            case linearKeyHeadDim = "linear_key_head_dim"
            case linearValueHeadDim = "linear_value_head_dim"
            case linearConvKernelDim = "linear_conv_kernel_dim"
            case hcCount = "hc_count"
            case hcLowrank = "hc_lowrank"
            case indexerHeads = "indexer_n_heads"
            case indexerKVHeads = "indexer_kv_heads"
            case indexerHeadDim = "indexer_head_dim"
            case indexerBudget = "indexer_budget"
            case indexerCompressRatio = "indexer_compress_ratio"
            case ngramSize = "ngram_size"
            case headsPerNgram = "heads_per_ngram"
            case ngramVocabSizeBase = "ngram_vocab_size_base"
            case pleEmbedDim = "ple_embed_dim"
            case pleLayerIds = "ple_layer_ids"
            case pleConvKernelSize = "ple_conv_kernel_size"
            case seed
            case layerTypes = "layer_types"
            case fullAttentionInterval = "full_attention_interval"
            case outputGateType = "output_gate_type"
            case hiddenAct = "hidden_act"
            case tieWordEmbeddings = "tie_word_embeddings"
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
            hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
            attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
            kvHeads = try c.decode(Int.self, forKey: .kvHeads)
            headDim = try c.decode(Int.self, forKey: .headDim)
            vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
            rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
            ropeParameters = try c.decode([String: StringOrNumber].self, forKey: .ropeParameters)
            eosTokenIds = try c.decode(StringOrNumber.self, forKey: .eosTokenIds)
            numExperts = try c.decode(Int.self, forKey: .numExperts)
            numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
            moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
            sharedExpertIntermediateSize = try c.decode(
                Int.self, forKey: .sharedExpertIntermediateSize)
            linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
            linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
            linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
            linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
            linearConvKernelDim = try c.decode(Int.self, forKey: .linearConvKernelDim)
            hcCount = try c.decode(Int.self, forKey: .hcCount)
            hcLowrank = try c.decode(Int.self, forKey: .hcLowrank)
            indexerHeads = try c.decode(Int.self, forKey: .indexerHeads)
            indexerKVHeads = try c.decode(Int.self, forKey: .indexerKVHeads)
            indexerHeadDim = try c.decode(Int.self, forKey: .indexerHeadDim)
            indexerBudget = try c.decode(Int.self, forKey: .indexerBudget)
            indexerCompressRatio = try c.decode(Int.self, forKey: .indexerCompressRatio)
            ngramSize = try c.decode(Int.self, forKey: .ngramSize)
            headsPerNgram = try c.decode(Int.self, forKey: .headsPerNgram)
            ngramVocabSizeBase = try c.decode(Int.self, forKey: .ngramVocabSizeBase)
            pleEmbedDim = try c.decode(Int.self, forKey: .pleEmbedDim)
            pleLayerIds = try c.decode([Int].self, forKey: .pleLayerIds)
            pleConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
            seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
            fullAttentionInterval =
                try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
            hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
            outputGateType = try c.decodeIfPresent(String.self, forKey: .outputGateType) ?? hiddenAct
            tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false

            layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes) ?? []
            if layerTypes.isEmpty {
                let interval = fullAttentionInterval
                layerTypes = (0 ..< hiddenLayers).map {
                    ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention"
                }
            } else {
                // Transformers 5.8+ saves QSA layers as "indexed_attention".
                layerTypes = layerTypes.map { $0 == "indexed_attention" ? "full_attention" : $0 }
            }

            guard let theta = ropeParameters["rope_theta"]?.asFloat() else {
                throw DecodingError.dataCorruptedError(
                    forKey: .ropeParameters, in: c,
                    debugDescription: "rope_parameters needs a numeric rope_theta")
            }
            ropeTheta = theta
            partialRotaryFactor = ropeParameters["partial_rotary_factor"]?.asFloat() ?? 1
            if case .ints(let section) = ropeParameters["mrope_section"], section.count == 3 {
                mropeSection = section
            } else {
                mropeSection = [11, 11, 10]
            }

            switch eosTokenIds {
            case .int(let id):
                eosTokenId = id
            case .ints(let ids) where !ids.isEmpty:
                eosTokenId = ids[0]
            default:
                throw DecodingError.dataCorruptedError(
                    forKey: .eosTokenIds, in: c,
                    debugDescription: "eos_token_id must be an integer or a nonempty integer list")
            }
        }
    }

    public typealias VisionConfiguration = Qwen3VLConfiguration.VisionConfiguration

    public let modelType: String
    public let textConfiguration: TextConfiguration
    public let visionConfiguration: VisionConfiguration
    public let imageTokenId: Int
    public let videoTokenId: Int
    public let visionStartTokenId: Int
    public let visionEndTokenId: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_moe"
        textConfiguration = try c.decode(TextConfiguration.self, forKey: .textConfiguration)
        visionConfiguration = try c.decode(VisionConfiguration.self, forKey: .visionConfiguration)
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 248_056
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248_057
        visionStartTokenId = try c.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248_053
        visionEndTokenId = try c.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 248_054
    }
}

extension Qwen4MoEConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        let args = textConfiguration
        func invalid(_ message: String) -> ModelFactoryError {
            .invalidConfiguration("qwen4_moe: \(message)")
        }
        guard args.layerTypes.count == args.hiddenLayers else {
            throw invalid(
                "layer_types has \(args.layerTypes.count) entries for \(args.hiddenLayers) layers")
        }
        let kinds = Set(args.layerTypes)
        guard kinds == ["linear_attention", "full_attention"] else {
            throw invalid(
                "layer_types must mix linear_attention and full_attention layers, got \(kinds.sorted())"
            )
        }
        for id in args.pleLayerIds {
            guard (1 ... args.hiddenLayers).contains(id),
                args.layerTypes[id - 1] == "linear_attention"
            else {
                throw invalid("ple_layer_ids entry \(id) is not a linear_attention layer (1-based)")
            }
        }
        guard args.indexerKVHeads == 1 else {
            throw invalid("indexer_kv_heads must be 1, got \(args.indexerKVHeads)")
        }
        guard args.indexerCompressRatio > 0, args.indexerBudget >= args.indexerCompressRatio else {
            throw invalid("indexer_budget must hold at least one indexer_compress_ratio block")
        }
        guard args.ngramSize >= 2, args.headsPerNgram > 0 else {
            throw invalid("ngram_size must be at least 2 and heads_per_ngram positive")
        }
        let ngramHeads = (args.ngramSize - 1) * args.headsPerNgram
        guard args.pleEmbedDim % ngramHeads == 0 else {
            throw invalid("ple_embed_dim must divide into \(ngramHeads) n-gram heads")
        }
    }
}

/// Reconstructs processor metadata when a Qwen4 checkpoint omits `preprocessor_config.json`.
public struct Qwen4ProcessorLoadingResolver: VLMProcessorLoadingResolver {
    public init() {}

    public func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        guard context.modelType == "qwen4_moe" || context.modelType == "qwen4_exp" else {
            return nil
        }
        let modelConfig = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: context.configurationData)
        let processorConfig = Qwen3VLProcessorConfiguration(
            qwen35VisionConfiguration: modelConfig.visionConfiguration)
        return VLMProcessorConfiguration(
            data: try JSONEncoder().encode(processorConfig),
            processorType: "Qwen3VLProcessor")
    }
}

// MARK: - 3D Interleaved MRoPE & Positions

/// Interleaved 3D `(t, h, w)` rotary embedding (MRoPE) matching `ml-explore/mlx-lm#2141`.
private final class Qwen4MoEMRoPE {
    let dims: Int
    let axis: MLXArray
    let invFreq: MLXArray

    init(dims: Int, base: Float, sections: [Int]) {
        self.dims = dims
        let half = dims / 2
        var map = Array(repeating: Int32(0), count: half)
        for a in 1 ... 2 {
            let limit = Swift.min(3 * sections[a], half)
            var i = a
            while i < limit {
                map[i] = Int32(a)
                i += 3
            }
        }
        self.axis = MLXArray(map)
        let exponents = MLXArray(stride(from: 0, to: dims, by: 2)).asType(.float32) / Float(dims)
        self.invFreq = 1.0 / pow(MLXArray(base), exponents)
    }

    /// Apply MRoPE to `x` `[B, H, S, D]` using `positions` `[B, S, 3]`.
    func callAsFunction(_ x: MLXArray, positions: MLXArray) -> MLXArray {
        let angles = take(positions.asType(.float32), axis, axis: -1) * invFreq
        let cosA = expandedDimensions(cos(angles), axis: 1).asType(x.dtype)
        let sinA = expandedDimensions(sin(angles), axis: 1).asType(x.dtype)
        let half = dims / 2
        let x1 = x[.ellipsis, ..<half]
        let x2 = x[.ellipsis, half ..< dims]
        let rot = concatenated([x1 * cosA - x2 * sinA, x2 * cosA + x1 * sinA], axis: -1)
        if dims < x.dim(-1) {
            return concatenated([rot, x[.ellipsis, dims...]], axis: -1)
        }
        return rot
    }
}

private struct Qwen4MoEPositions {
    /// `[B, S, 3]` `(t, h, w)` coordinates for each token in the current chunk.
    let tokens: MLXArray
    /// `[B, S, 3]` `(t, h, w)` coordinates of the first token of each token's QSA index block.
    let blocks: MLXArray
    /// Non-nil on pure-text continuations/decode after an image turn (takes fast 1D RoPE at this offset).
    let textOffset: MLXArray?
}

/// The last `n` steps of `x`; a right-padded row ends at its length.
private func qwen4KeepLast(_ x: MLXArray, n: Int, lengths: MLXArray?) -> MLXArray {
    guard let lengths else {
        return contiguous(x[0..., (x.dim(1) - n)...])
    }
    var positions =
        clip(lengths, min: 0, max: x.dim(1) - n)[0..., .newAxis] + MLXArray(Int32(0) ..< Int32(n))
    if x.ndim == 3 {
        positions = positions[.ellipsis, .newAxis]
    }
    return takeAlong(x, positions, axis: 1)
}

/// Computes per-token 3D MRoPE positions and updates `state` (which stores the last `block - 1` deltas).
/// Returns `nil` when no image has appeared in the prompt or cache (pure 1D RoPE fast path).
private func qwen4ImagePositions(
    deltas: MLXArray?,
    state: ArraysCache?,
    offset: Int,
    length: Int,
    block: Int
) -> Qwen4MoEPositions? {
    let prev = state?[0]
    if deltas == nil && prev == nil {
        return nil
    }
    var textOffset: MLXArray? = nil
    let activeDeltas: MLXArray
    if let deltas {
        activeDeltas = deltas
    } else {
        let d = prev![0..., -1, 0...].max(axis: -1)
        activeDeltas = broadcast(
            expandedDimensions(expandedDimensions(d, axis: -1), axis: -1),
            to: [d.dim(0), length, 3])
        textOffset = MLXArray(Int32(offset)) + d
    }
    let windowPrev =
        prev
        ?? MLXArray.zeros([activeDeltas.dim(0), block - 1, 3], dtype: activeDeltas.dtype)
    let window = concatenated([windowPrev, activeDeltas], axis: 1)
    if let state {
        state[0] = qwen4KeepLast(window, n: block - 1, lengths: state.currentLengths)
        state.advance(length)
    }
    let index = (MLXArray(Int32(offset)) + MLXArray(Int32(0) ..< Int32(length)))[0..., .newAxis]
    return Qwen4MoEPositions(
        tokens: index + activeDeltas,
        blocks: index - Int32(block - 1) + window[0..., ..<length, 0...],
        textOffset: textOffset
    )
}

/// Position minus token index (`[1, S, 3]`, Int32) for every token in a multimodal prompt,
/// matching `get_rope_index` in HF Transformers and `_image_deltas` in `ml-explore/mlx-lm#2141`.
private func qwen4ImageDeltas(
    ids: [Int],
    frames: [THW],
    imageTokenId: Int,
    videoTokenId: Int,
    mergeSize: Int
) throws -> MLXArray {
    var flat = [Int32](repeating: 0, count: ids.count * 3)
    var frameIndex = 0
    var shift = 0
    var i = 0
    while i < ids.count {
        let id = ids[i]
        if id == imageTokenId || id == videoTokenId {
            guard frameIndex < frames.count else {
                throw VLMError.processing(
                    "Qwen4MoE prompt has more media token runs than frames (\(frames.count))")
            }
            let frame = frames[frameIndex]
            frameIndex += 1
            let gt = frame.t
            let gh = frame.h / mergeSize
            let gw = frame.w / mergeSize
            let count = gt * gh * gw
            guard i + count <= ids.count else {
                throw VLMError.processing(
                    "Qwen4MoE image token run at \(i) shorter than grid \(gt)x\(gh)x\(gw)")
            }
            let start = i
            let pos = start + shift
            for k in 0 ..< count {
                let idx = start + k
                let ti = k / (gh * gw)
                let rem = k % (gh * gw)
                let ri = rem / gw
                let ci = rem % gw
                flat[idx * 3] = Int32(pos + ti - idx)
                flat[idx * 3 + 1] = Int32(pos + ri - idx)
                flat[idx * 3 + 2] = Int32(pos + ci - idx)
            }
            let end = start + count
            shift = pos + Swift.max(gt, Swift.max(gh, gw)) - end
            i = end
        } else {
            let s = Int32(shift)
            flat[i * 3] = s
            flat[i * 3 + 1] = s
            flat[i * 3 + 2] = s
            i += 1
        }
    }
    guard frameIndex == frames.count else {
        throw VLMError.processing(
            "Qwen4MoE prompt matched \(frameIndex) media runs for \(frames.count) frames")
    }
    return MLXArray(flat).reshaped(1, ids.count, 3)
}

private func qwen4ApplyRoPE(
    _ x: MLXArray,
    cacheOffset: RoPEOffset?,
    positions: Qwen4MoEPositions?,
    rope: RoPE,
    mrope: Qwen4MoEMRoPE
) -> MLXArray {
    guard let positions else {
        return applyRotaryPosition(rope, to: x, offset: cacheOffset)
    }
    if let textOffset = positions.textOffset {
        let ro: RoPEOffset =
            textOffset.size == 1 ? .batch(textOffset.squeezed()) : .batch(textOffset)
        return applyRotaryPosition(rope, to: x, offset: ro)
    }
    return mrope(x, positions: positions.tokens)
}

// MARK: - Norms

private final class Qwen4MoERMSNorm: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float
    let groupSize: Int?

    init(dimensions: Int, groupSize: Int? = nil, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.groupSize = groupSize
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let groupSize else {
            return MLXFast.rmsNorm(x, weight: weight, eps: eps)
        }
        let shape = x.shape
        let grouped = x.reshaped(Array(shape.dropLast()) + [-1, groupSize])
        return MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: eps).reshaped(shape) * weight
    }
}

private final class Qwen4MoERMSNormGated: Module {
    let weight: MLXArray
    let eps: Float
    let sigmoidGate: Bool

    init(dimensions: Int, activation: String, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.sigmoidGate = activation == "sigmoid"
        super.init()
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let out = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        let gate = gate.asType(.float32)
        return (out * (sigmoidGate ? sigmoid(gate) : silu(gate))).asType(x.dtype)
    }
}

// MARK: - QSA Sparse Attention

/// Raw indexer keys (`[B, offset, D]`) and optional 3D block-start coordinates (`[B, offset, 3]`)
/// for multimodal turns, plus lazily pooled complete blocks.
private final class Qwen4MoEIndexerKeyCache: BaseKVCache, AuxiliaryKVCache {
    override class var serializedClassName: String? { "MLXVLM.Qwen4MoEIndexerKeyCache" }

    private static let registration: Void = {
        try! registerKVCacheType(Qwen4MoEIndexerKeyCache.self)
    }()

    static func register() {
        _ = registration
    }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        guard metaState == [""], state.count <= 2 else {
            throw CorruptState()
        }
        let cache = Qwen4MoEIndexerKeyCache()
        if !state.isEmpty {
            cache.state = state
        }
        return cache
    }

    private struct CorruptState: LocalizedError {
        var errorDescription: String? {
            "Corrupt prompt cache: Qwen4MoEIndexerKeyCache holds at most two arrays."
        }
    }

    private var keys: MLXArray?
    private var blockPositions: MLXArray?
    private var pooled: MLXArray?
    private var pooledCount = 0
    private var pooledRatio = 1
    private let step = 256

    override init() {
        Self.register()
        super.init()
    }

    private func reserve(_ buffer: MLXArray?, used: Int, for new: MLXArray) -> MLXArray {
        if let buffer, used + new.dim(1) <= buffer.dim(1) {
            return buffer
        }
        let steps = (step + new.dim(1) - 1) / step
        let grown = MLXArray.zeros([new.dim(0), steps * step, new.dim(2)], dtype: new.dtype)
        guard var current = buffer else {
            return grown
        }
        if used % step != 0 {
            current = current[0..., ..<used, 0...]
        }
        return concatenated([current, grown], axis: 1)
    }

    /// Append `newKeys` `[B, S, D]` and optional 3D block starts `[B, S, 3]`; returns all raw keys so far.
    func append(_ newKeys: MLXArray, blockStarts: MLXArray?, ratio: Int) -> MLXArray {
        let previous = offset
        keys = reserve(keys, used: previous, for: newKeys)
        let nextOffset = previous + newKeys.dim(1)
        keys![0..., previous ..< nextOffset, 0...] = newKeys

        if let blockStarts {
            if blockPositions == nil && previous > 0 {
                // Backfill text-only prefix tokens with 1D block start `t - (ratio - 1)`.
                let idx = (MLXArray(Int32(0) ..< Int32(previous)) - Int32(ratio - 1))[0..., .newAxis]
                let prefix = broadcast(
                    expandedDimensions(idx, axis: 0),
                    to: [newKeys.dim(0), previous, 3])
                blockPositions = reserve(nil, used: 0, for: prefix)
                blockPositions![0..., ..<previous, 0...] = prefix
            }
            blockPositions = reserve(blockPositions, used: previous, for: blockStarts)
            blockPositions![0..., previous ..< nextOffset, 0...] = blockStarts
        } else if blockPositions != nil {
            // Pure-text append on a cache that already has block positions (should not normally
            // occur since imagePositions emits blocks, but keep buffers aligned defensively).
            let idx = (MLXArray(Int32(previous) ..< Int32(nextOffset)) - Int32(ratio - 1))[
                0..., .newAxis]
            let tail = broadcast(
                expandedDimensions(idx, axis: 0),
                to: [newKeys.dim(0), newKeys.dim(1), 3])
            blockPositions = reserve(blockPositions, used: previous, for: tail)
            blockPositions![0..., previous ..< nextOffset, 0...] = tail
        }

        offset = nextOffset
        return keys![0..., ..<offset, 0...]
    }

    /// Pooled keys `[B, offset / ratio, D]` of every complete block.
    func pooledBlocks(
        ratio: Int,
        pool1D: (MLXArray, Int) -> MLXArray,
        pool3D: (MLXArray, MLXArray) -> MLXArray
    ) -> MLXArray {
        if ratio != pooledRatio {
            pooledRatio = ratio
            pooledCount = 0
        }
        let blockCount = offset / ratio
        if blockCount > pooledCount, let keys {
            let first = pooledCount
            let rawSlice = keys[0..., (first * ratio) ..< (blockCount * ratio), 0...]
            let new: MLXArray
            if let bp = blockPositions {
                let ends = MLXArray(
                    stride(from: (first + 1) * ratio - 1, to: blockCount * ratio, by: ratio)
                        .map(Int32.init))
                let starts = take(bp, ends, axis: 1)
                new = pool3D(rawSlice, starts)
            } else {
                new = pool1D(rawSlice, first)
            }
            pooled = reserve(pooled, used: first, for: new)
            pooled![0..., first ..< blockCount, 0...] = new
            pooledCount = blockCount
        }
        guard let pooled else {
            preconditionFailure("Qwen4MoEIndexerKeyCache has no complete block")
        }
        return pooled[0..., ..<blockCount, 0...]
    }

    override func innerState() -> [MLXArray] {
        [keys, blockPositions, pooled].compactMap { $0 }
    }

    override var state: [MLXArray] {
        get {
            guard let keys else { return [] }
            let k = offset == keys.dim(1) ? keys : keys[0..., ..<offset, 0...]
            guard let bp = blockPositions else { return [k] }
            let p = offset == bp.dim(1) ? bp : bp[0..., ..<offset, 0...]
            return [k, p]
        }
        set {
            precondition(newValue.count <= 2, "Qwen4MoEIndexerKeyCache state holds at most two arrays")
            keys = newValue.first
            blockPositions = newValue.count > 1 ? newValue[1] : nil
            offset = keys?.dim(1) ?? 0
            pooled = nil
            pooledCount = 0
        }
    }

    override var isTrimmable: Bool { true }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = Swift.min(Swift.max(n, 0), offset)
        offset -= trimmed
        pooledCount = Swift.min(pooledCount, offset / pooledRatio)
        return trimmed
    }

    override func copy() -> any KVCache {
        let new = Qwen4MoEIndexerKeyCache()
        let s = state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        if let pooled, pooledCount > 0 {
            new.pooled = pooled[0..., ..<pooledCount, 0...]
            new.pooledCount = pooledCount
            new.pooledRatio = pooledRatio
        }
        return new
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        preconditionFailure("Qwen4MoEIndexerKeyCache stores indexer keys; use append(_:blockStarts:ratio:)")
    }
}

private final class Qwen4MoEQSAIndexer: Module {
    let heads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int
    let blockTopK: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4MoERMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4MoERMSNorm
    let rope: RoPE
    let blockRope: RoPE
    let mrope: Qwen4MoEMRoPE

    init(_ args: Qwen4MoEConfiguration.TextConfiguration) {
        heads = args.indexerHeads
        headDim = args.indexerHeadDim
        tokenBudget = args.indexerBudget
        compressRatio = args.indexerCompressRatio
        blockTopK = tokenBudget / compressRatio
        _indexQKProj.wrappedValue = Linear(
            args.hiddenSize, (heads + args.indexerKVHeads) * headDim, bias: false)
        _qLayerNorm.wrappedValue = Qwen4MoERMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kLayerNorm.wrappedValue = Qwen4MoERMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: rotaryDim, base: args.ropeTheta)
        blockRope = RoPE(dimensions: rotaryDim, base: args.ropeTheta, scale: Float(compressRatio))
        mrope = Qwen4MoEMRoPE(dims: rotaryDim, base: args.ropeTheta, sections: args.mropeSection)
        super.init()
    }

    private func pool1D(_ keys: MLXArray, first: Int) -> MLXArray {
        let blocks = keys.reshaped(keys.dim(0), -1, compressRatio, headDim)
        let pooled = blocks.asType(.float32).mean(axis: 2).asType(keys.dtype)
        return blockRope(kLayerNorm(pooled), offset: first)
    }

    private func pool3D(_ keys: MLXArray, starts: MLXArray) -> MLXArray {
        let blocks = keys.reshaped(keys.dim(0), -1, compressRatio, headDim)
        let pooled = blocks.asType(.float32).mean(axis: 2).asType(keys.dtype)
        let normed = expandedDimensions(kLayerNorm(pooled), axis: 1)
        return mrope(normed, positions: starts)[0..., 0, 0..., 0...]
    }

    func callAsFunction(
        _ x: MLXArray,
        cache: Qwen4MoEIndexerKeyCache?,
        positions: Qwen4MoEPositions?
    ) -> MLXArray? {
        let B = x.dim(0)
        let S = x.dim(1)
        let r = compressRatio
        let qk = indexQKProj(x)
        let split = heads * headDim
        let q = qk[.ellipsis, ..<split].reshaped(B, S, heads, headDim)
        var rawK = qk[.ellipsis, split...].reshaped(B, S, headDim)

        let offset = cache?.offset ?? 0
        if let cache {
            rawK = cache.append(rawK, blockStarts: positions?.blocks, ratio: r)
        }
        let kvLength = rawK.dim(1)

        if kvLength <= tokenBudget {
            return nil
        }

        let blockCount = kvLength / r
        let pooled: MLXArray
        if let cache {
            pooled = cache.pooledBlocks(ratio: r, pool1D: pool1D, pool3D: pool3D)
        } else if let positions {
            let ends = MLXArray(stride(from: r - 1, to: blockCount * r, by: r).map(Int32.init))
            let starts = take(positions.blocks, ends, axis: 1)
            pooled = pool3D(rawK[0..., ..<(blockCount * r), 0...], starts: starts)
        } else {
            pooled = pool1D(rawK[0..., ..<(blockCount * r), 0...], first: 0)
        }

        let qNormed = qLayerNorm(q).transposed(0, 2, 1, 3)
        let queries = qwen4ApplyRoPE(
            qNormed,
            cacheOffset: offset == 0 ? nil : .scalar(offset),
            positions: positions,
            rope: rope,
            mrope: mrope)

        var scores = einsum(
            "bhsd,bnd->bsnh", queries.asType(.float32), pooled.asType(.float32))
        scores = maximum(scores, 0).sum(axis: -1) / Float(headDim).squareRoot()

        let queryPositions = MLXArray(Int32(offset)) + MLXArray(Int32(0) ..< Int32(S))
        let completeBlocks = floorDivide(maximum(queryPositions + 1, 0), r)
        let visible = broadcast(
            MLXArray(Int32(0) ..< Int32(blockCount)) .< completeBlocks[0..., .newAxis],
            to: [B, S, blockCount])
        scores = MLX.where(visible, scores, MLXArray(-Float.infinity))

        let k = Swift.min(blockTopK, blockCount)
        let top = stopGradient(argPartition(-scores, kth: k - 1, axis: -1)[.ellipsis, ..<k])
        let picked = takeAlong(visible, top, axis: -1)

        var tokens =
            top[.ellipsis, .newAxis].asType(.int32) * Int32(r) + MLXArray(Int32(0) ..< Int32(r))
        tokens = MLX.where(picked[.ellipsis, .newAxis], tokens, MLXArray(Int32(kvLength)))
        tokens = tokens.reshaped(B, S, -1)
        var keep = MLXArray.zeros([B, S, kvLength + 1], dtype: .bool)
        keep = putAlong(
            keep, tokens, values: broadcast(MLXArray(true), to: tokens.shape), axis: -1)
        keep = keep[.ellipsis, ..<kvLength]

        let ownStart = completeBlocks * Int32(r)
        let columns = MLXArray(Int32(0) ..< Int32(kvLength))
        let queryColumns = MLXArray(Int32(kvLength - S) ..< Int32(kvLength))[0..., .newAxis]
        let own = (columns .>= ownStart[0..., .newAxis]) .&& (columns .<= queryColumns)
        return expandedDimensions(keep .|| own, axis: 1)
    }
}

private final class Qwen4MoEAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4MoERMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4MoERMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4MoEQSAIndexer
    let rope: RoPE
    let mrope: Qwen4MoEMRoPE

    init(_ args: Qwen4MoEConfiguration.TextConfiguration) {
        heads = args.attentionHeads
        kvHeads = args.kvHeads
        headDim = args.headDim
        scale = pow(Float(headDim), -0.5)
        let d = args.hiddenSize
        _qProj.wrappedValue = Linear(d, heads * headDim * 2, bias: false)
        _kProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, d, bias: false)
        _qNorm.wrappedValue = Qwen4MoERMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = Qwen4MoERMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _indexer.wrappedValue = Qwen4MoEQSAIndexer(args)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: rotaryDim, base: args.ropeTheta)
        mrope = Qwen4MoEMRoPE(dims: rotaryDim, base: args.ropeTheta, sections: args.mropeSection)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: CacheList?,
        positions: Qwen4MoEPositions?
    ) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        let kvCache = cache?[0]
        let indexerCache = cache.map { list -> Qwen4MoEIndexerKeyCache in
            guard let keys = list[1] as? Qwen4MoEIndexerKeyCache else {
                preconditionFailure(
                    "qwen4_moe attention cache must come from newCache(parameters:)")
            }
            return keys
        }

        let qSplit = qProj(x).reshaped(B, S, heads, -1).split(parts: 2, axis: -1)
        let gate = qSplit[1].reshaped(B, S, -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        var keys = kNorm(kProj(x).reshaped(B, S, kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, S, kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = kvCache?.ropeOffset
        queries = qwen4ApplyRoPE(queries, cacheOffset: offset, positions: positions, rope: rope, mrope: mrope)
        keys = qwen4ApplyRoPE(keys, cacheOffset: offset, positions: positions, rope: rope, mrope: mrope)

        let sparse = indexer(x, cache: indexerCache, positions: positions)

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: kvCache, scale: scale,
            mask: sparse.map { .array($0) } ?? mask)
        return oProj(output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate))
    }
}

// MARK: - Gated DeltaNet

private final class Qwen4MoEGatedDeltaNet: Module {
    let numValueHeads: Int
    let numKeyHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4MoERMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: Qwen4MoEConfiguration.TextConfiguration) {
        numValueHeads = args.linearNumValueHeads
        numKeyHeads = args.linearNumKeyHeads
        keyHeadDim = args.linearKeyHeadDim
        valueHeadDim = args.linearValueHeadDim
        keyDim = keyHeadDim * numKeyHeads
        valueDim = valueHeadDim * numValueHeads
        convKernelSize = args.linearConvKernelDim
        convDim = keyDim * 2 + valueDim
        let d = args.hiddenSize

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            padding: 0, groups: convDim, bias: false)
        _inProjQKV.wrappedValue = Linear(d, convDim, bias: false)
        _inProjZ.wrappedValue = Linear(d, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(d, numValueHeads, bias: false)
        _inProjA.wrappedValue = Linear(d, numValueHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([numValueHeads])
        _aLog.wrappedValue = MLXArray.zeros([numValueHeads])
        _norm.wrappedValue = Qwen4MoERMSNormGated(
            dimensions: valueHeadDim, activation: args.outputGateType, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, d, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: ArraysCache?) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        var mixedQKV = inProjQKV(x)
        let z = inProjZ(x).reshaped(B, S, numValueHeads, valueHeadDim)
        let b = inProjB(x)
        let a = inProjA(x)

        let convState =
            cache?[0] ?? MLXArray.zeros([B, convKernelSize - 1, convDim], dtype: x.dtype)
        if let mask {
            mixedQKV = MLX.where(
                mask[.ellipsis, .newAxis], mixedQKV, MLXArray(0, dtype: mixedQKV.dtype))
        }
        let convInput = concatenated([convState, mixedQKV], axis: 1)
        if let cache {
            cache[0] = qwen4KeepLast(convInput, n: convKernelSize - 1, lengths: cache.currentLengths)
        }
        let convOut = silu(conv1d(convInput))

        let qkv = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        var q = qkv[0].reshaped(B, S, numKeyHeads, keyHeadDim)
        var k = qkv[1].reshaped(B, S, numKeyHeads, keyHeadDim)
        let v = qkv[2].reshaped(B, S, numValueHeads, valueHeadDim)

        let invScale = pow(Float(keyHeadDim), -0.5)
        let qkEps = 1e-6 * invScale * invScale
        q =
            MLXArray(invScale * invScale).asType(q.dtype)
            * MLXFast.rmsNorm(q, weight: .mlxNone, eps: qkEps)
        k = MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: .mlxNone, eps: qkEps)

        let (out, state) = gatedDeltaUpdate(
            q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
            state: cache?[1], mask: mask, useKernel: !training)
        if let cache {
            cache[1] = state
            cache.advance(S)
        }

        return outProj(norm(out, gate: z).reshaped(B, S, -1))
    }
}

// MARK: - MoE

private final class Qwen4MoEMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(swiGLU(gateProj(x), upProj(x)))
    }
}

private final class Qwen4MoESparseMoeBlock: Module, UnaryLayer {
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4MoEMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen4MoEConfiguration.TextConfiguration) {
        topK = args.numExpertsPerTok
        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts)
        _sharedExpert.wrappedValue = Qwen4MoEMLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let logits = gate(x.asType(.float32))
        let indices = stopGradient(
            argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        let weights = softmax(takeAlong(logits, indices, axis: -1), axis: -1)
        let routed = (switchMLP(x, indices) * weights[.ellipsis, .newAxis]).sum(axis: -2)
            .asType(x.dtype)
        return routed + sigmoid(sharedExpertGate(x)) * sharedExpert(x)
    }
}

// MARK: - Hyper-Connections

private final class Qwen4MoEGatedResidual: Module {
    let hc: Int
    let d: Int
    let lowrank: Int
    let useCombine: Bool

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4MoERMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear

    init(_ args: Qwen4MoEConfiguration.TextConfiguration, useCombine: Bool = true) {
        hc = args.hcCount
        d = args.hiddenSize
        lowrank = args.hcLowrank
        self.useCombine = useCombine
        let hcDim = hc * d
        _hcNorm.wrappedValue = Qwen4MoERMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _inputMixWeightDown.wrappedValue = Linear(
            hcDim, lowrank + (useCombine ? hc : 0), bias: false)
        _inputMixWeightUp.wrappedValue = Linear(lowrank, hcDim, bias: false)
        super.init()
    }

    func callAsFunction(_ hyper: MLXArray) -> (mixed: MLXArray, inject: MLXArray?) {
        let normed = hcNorm(hyper)
        let down = inputMixWeightDown(normed)
        var w = silu(down[.ellipsis, ..<lowrank] / Float(hc))
        w = sigmoid(inputMixWeightUp(w))
        let prefix = Array(w.shape.dropLast())
        w = w.reshaped(prefix + [hc, d])
        let mixed = (w * normed.reshaped(prefix + [hc, d])).mean(axis: -2)
        guard useCombine else { return (mixed, nil) }
        return (mixed, 2 * sigmoid(down[.ellipsis, lowrank...] / Float(hc)))
    }
}

private func qwen4InjectResidual(_ hyper: MLXArray, _ x: MLXArray, _ inject: MLXArray) -> MLXArray {
    hyper
        + (x[.ellipsis, .newAxis, 0...] * inject[.ellipsis, .newAxis])
        .reshaped(Array(x.shape.dropLast()) + [-1])
}

// MARK: - N-gram Embedding (PLE)

private enum Qwen4MoENGramHash {
    static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let m1: UInt64 = 0xBF58_476D_1CE4_E5B9
    static let m2: UInt64 = 0x94D0_49BB_1331_11EB
    static let layerSeedPrime = 10007

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var v = value &+ gamma
        v = (v ^ (v >> 30)) &* m1
        v = (v ^ (v >> 27)) &* m2
        return v ^ (v >> 31)
    }

    static func multipliers(vocabularySize: Int, ngramSize: Int, seed: Int) -> [Int64] {
        let half = UInt64(Swift.max(1, Int.max / Swift.max(vocabularySize, 1) / 2))
        let seed = UInt64(bitPattern: Int64(seed))
        return (0 ..< ngramSize).map { i in
            Int64(2 * (splitmix64(seed &+ gamma &* UInt64(i + 1)) % half) + 1)
        }
    }

    static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }

    static func primes(from start: Int, skipping skip: Int, count: Int) -> [Int] {
        var result: [Int] = []
        var seen = 0
        var candidate = start
        while result.count < count {
            if isPrime(candidate) {
                if seen >= skip { result.append(candidate) }
                seen += 1
            }
            candidate += 1
        }
        return result
    }
}

/// One n-gram table that stays in its weight file. It has no parameters: a forward pass
/// reads the rows it needs.
private final class Qwen4MoENGramFileTable: Module {
    let weight: MappedRows
    let scales: MappedRows
    let biases: MappedRows
    let scaleType: DType
    let quantization: BaseConfiguration.Quantization

    init(
        weight: MappedRows, scales: MappedRows, biases: MappedRows, scaleType: DType,
        quantization: BaseConfiguration.Quantization
    ) {
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.scaleType = scaleType
        self.quantization = quantization
        super.init()
    }
}

private final class Qwen4MoENGramEmbedding: Module {
    let ngramSize: Int
    let headsPerNgram: Int
    let ngramHeads: Int
    let eosTokenId: Int
    let headVocabSizes: [Int]
    let headDim: Int

    // `Embedding` tables, or `Qwen4MoENGramFileTable` ones after `useFileTables`.
    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: [Module]

    let _mults: MLXArray
    let _sizes: MLXArray
    let _offsets: MLXArray

    init(_ args: Qwen4MoEConfiguration.TextConfiguration, pleLayerIndex: Int) {
        ngramSize = args.ngramSize
        headsPerNgram = args.headsPerNgram
        ngramHeads = (ngramSize - 1) * headsPerNgram
        eosTokenId = args.eosTokenId
        let headDim = args.pleEmbedDim / ngramHeads
        self.headDim = headDim

        let sizes = Qwen4MoENGramHash.primes(
            from: args.ngramVocabSizeBase, skipping: pleLayerIndex * ngramHeads,
            count: ngramHeads)
        headVocabSizes = sizes
        _ngramEmbedding.wrappedValue = sizes.map {
            Embedding(embeddingCount: $0, dimensions: headDim)
        }

        let multipliers = Qwen4MoENGramHash.multipliers(
            vocabularySize: args.vocabularySize, ngramSize: ngramSize,
            seed: args.seed + Qwen4MoENGramHash.layerSeedPrime * pleLayerIndex)
        _mults = MLXArray(multipliers)
        _sizes = MLXArray(sizes.map(Int64.init))
        _offsets = MLXArray(sizes.indices.map { Int64(sizes[..<$0].reduce(0, +)) })
        super.init()
    }

    private func ngramTokens(_ history: MLXArray) -> [MLXArray] {
        let n = ngramSize
        let new = history.dim(1) - (n - 1)
        var tokens = [history[0..., (n - 1)...], history[0..., (n - 2) ..< (n - 2 + new)]]
        for s in 2 ..< n {
            let older = history[0..., (n - 1 - s) ..< (n - 1 - s + new)]
            tokens.append(
                MLX.where(tokens.last! .== eosTokenId, MLXArray(Int64(eosTokenId)), older))
        }
        return tokens
    }

    func callAsFunction(_ ids: MLXArray, cache: ArraysCache?) -> MLXArray {
        let n = ngramSize
        let previous =
            cache?[3].map { $0 ^ eosTokenId }
            ?? MLXArray.full(
                [ids.dim(0), n - 1], values: MLXArray(eosTokenId), dtype: ids.dtype)
        let history = concatenated([previous, ids], axis: 1)
        if let cache {
            cache[3] = qwen4KeepLast(history, n: n - 1, lengths: cache.currentLengths) ^ eosTokenId
        }

        let tokens = ngramTokens(history.asType(.int64))

        var mixed = tokens[0] * _mults[0]
        var rows: [MLXArray] = []
        for s in 1 ..< n {
            mixed = mixed ^ (tokens[s] * _mults[s])
            let lo = (s - 1) * headsPerNgram
            rows.append(mixed[.ellipsis, .newAxis] % _sizes[lo ..< (lo + headsPerNgram)])
        }
        let hashed = concatenated(rows, axis: -1)

        if let tables = ngramEmbedding as? [Qwen4MoENGramFileTable] {
            return fileRows(hashed, from: tables)
        }
        return concatenated(
            ngramEmbedding.enumerated().map { h, table in
                (table as! Embedding)(hashed[.ellipsis, h])
            },
            axis: -1)
    }

    /// Leave the tables in the weight files, one entry per head.
    func useFileTables(_ tables: [Qwen4MoENGramFileTable]) throws {
        try setTables(tables)
    }

    /// Go back to tables that load with the checkpoint.
    func useLoadedTables() throws {
        try setTables(headVocabSizes.map { Embedding(embeddingCount: $0, dimensions: headDim) })
    }

    var usesFileTables: Bool { ngramEmbedding.first is Qwen4MoENGramFileTable }

    private func setTables(_ tables: [Module]) throws {
        try update(
            modules: ModuleChildren(values: ["ngram_embedding": .array(tables.map { .value($0) })]),
            verify: .none)
    }

    /// The rows `hashed` names, read from the weight files and dequantized in one call.
    /// The same values as `QuantizedEmbedding`, head by head.
    private func fileRows(_ hashed: MLXArray, from tables: [Qwen4MoENGramFileTable]) -> MLXArray {
        // The row numbers must be known now, so this evaluates the token ids.
        let indices = hashed.asArray(Int64.self)
        let heads = tables.count
        let first = tables[0]
        let widths = [
            first.weight.rowByteCount, first.scales.rowByteCount, first.biases.rowByteCount,
        ]
        let buffers = widths.map {
            UnsafeMutableRawPointer.allocate(
                byteCount: Swift.max(indices.count * $0, 1), alignment: 16)
        }
        defer { buffers.forEach { $0.deallocate() } }

        // One item is one row of one tensor. A row that is not in the page cache waits on
        // the disk, so the rows are read from many threads, even the few of a single token.
        func copy(_ items: Range<Int>) {
            for item in items {
                let slot = item / 3
                let table = tables[slot % heads]
                let tensor = item % 3
                let rows = tensor == 0 ? table.weight : tensor == 1 ? table.scales : table.biases
                rows.copyRow(Int(indices[slot]), to: buffers[tensor] + slot * widths[tensor])
            }
        }
        let items = indices.count * 3
        let stride = items <= 512 ? 1 : 64
        DispatchQueue.concurrentPerform(iterations: (items + stride - 1) / stride) { i in
            copy(i * stride ..< Swift.min((i + 1) * stride, items))
        }

        func array(_ buffer: Int, _ dtype: DType) -> MLXArray {
            let data = Data(
                bytesNoCopy: buffers[buffer], count: indices.count * widths[buffer],
                deallocator: .none)
            return MLXArray(data, [indices.count, widths[buffer] / dtype.size], dtype: dtype)
        }
        let quantization = first.quantization
        let embedding = dequantized(
            array(0, .uint32), scales: array(1, first.scaleType),
            biases: array(2, first.scaleType), groupSize: quantization.groupSize,
            bits: quantization.bits, mode: quantization.mode)
        return embedding.reshaped(Array(hashed.shape.dropLast()) + [-1])
    }

    func rebuiltConstant(_ name: String) -> MLXArray? {
        switch name {
        case "layer_multipliers": _mults
        case "ngram_heads_vocab_sizes": _sizes
        case "ngram_heads_offsets": _offsets
        default: nil
        }
    }
}

private final class Qwen4MoEPLELayer: Module {
    let d: Int
    let hc: Int
    let shortConvStateLength: Int

    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4MoENGramEmbedding
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4MoERMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4MoERMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4MoERMSNorm
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    init(_ args: Qwen4MoEConfiguration.TextConfiguration, pleLayerIndex: Int) {
        d = args.hiddenSize
        hc = args.hcCount
        let hcDim = d * hc
        let k = args.pleConvKernelSize
        let dilation = args.ngramSize
        shortConvStateLength = (k - 1) * dilation
        _pleEmbedding.wrappedValue = Qwen4MoENGramEmbedding(args, pleLayerIndex: pleLayerIndex)
        _keyProj.wrappedValue = Linear(args.pleEmbedDim, hcDim, bias: false)
        _valueProj.wrappedValue = Linear(args.pleEmbedDim, d, bias: false)
        _normKey.wrappedValue = Qwen4MoERMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normQuery.wrappedValue = Qwen4MoERMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normConv.wrappedValue = Qwen4MoERMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: hcDim, outputChannels: hcDim, kernelSize: k, dilation: dilation,
            groups: hcDim, bias: false)
        super.init()
    }

    private func shortConv(_ x: MLXArray, cache: ArraysCache?) -> MLXArray {
        let n = shortConvStateLength
        let state = cache?[2] ?? MLXArray.zeros([x.dim(0), n, x.dim(-1)], dtype: x.dtype)
        let full = concatenated([state, x], axis: 1)
        if let cache {
            cache[2] = qwen4KeepLast(full, n: n, lengths: cache.currentLengths)
        }
        return silu(conv1d(full))
    }

    func callAsFunction(
        _ hidden: MLXArray, ids: MLXArray, cache: ArraysCache?, mask: MLXArray?
    ) -> MLXArray {
        var ids = ids
        if let mask {
            ids = MLX.where(mask, ids, MLXArray(pleEmbedding.eosTokenId, dtype: ids.dtype))
        }
        let embedding = pleEmbedding(ids, cache: cache)

        let prefix = Array(hidden.shape.dropLast())
        let key = normKey(keyProj(embedding)).reshaped(prefix + [hc, d])
        let value = valueProj(embedding)
        let query = normQuery(hidden).reshaped(prefix + [hc, d])

        var gate = (key * query).sum(axis: -1, keepDims: true) / Float(d).squareRoot()
        gate = sqrt(maximum(abs(gate), Float(1e-6))) * sign(gate)
        var gated = (sigmoid(gate) * value[.ellipsis, .newAxis, 0...]).reshaped(prefix + [-1])
        if let mask {
            gated = MLX.where(mask[.ellipsis, .newAxis], gated, MLXArray(0, dtype: gated.dtype))
        }

        return gated + shortConv(normConv(gated), cache: cache)
    }
}

// MARK: - Decoder & Inner Model

private final class Qwen4MoEDecoderLayer: Module {
    let isLinear: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4MoEGatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4MoEAttention?
    @ModuleInfo(key: "mlp") var mlp: Qwen4MoESparseMoeBlock
    @ModuleInfo(key: "ple") var ple: Qwen4MoEPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4MoEGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4MoEGatedResidual

    init(_ args: Qwen4MoEConfiguration.TextConfiguration, layerIndex: Int) {
        isLinear = args.layerTypes[layerIndex] == "linear_attention"
        if isLinear {
            _linearAttn.wrappedValue = Qwen4MoEGatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen4MoEAttention(args)
        }
        _mlp.wrappedValue = Qwen4MoESparseMoeBlock(args)
        if let pleIndex = args.pleLayerIds.firstIndex(of: layerIndex + 1) {
            _ple.wrappedValue = Qwen4MoEPLELayer(args, pleLayerIndex: pleIndex)
        }
        _attnHyperConnection.wrappedValue = Qwen4MoEGatedResidual(args)
        _mlpHyperConnection.wrappedValue = Qwen4MoEGatedResidual(args)
        super.init()
    }

    func callAsFunction(
        _ h: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        convMask: MLXArray?,
        cache: KVCache?,
        ids: MLXArray,
        positions: Qwen4MoEPositions?
    ) -> MLXArray {
        var h = h
        if isLinear {
            let cache = cache.map { cache -> ArraysCache in
                guard let arrays = cache as? ArraysCache else {
                    preconditionFailure(
                        "qwen4_moe linear cache must come from newCache(parameters:)")
                }
                return arrays
            }
            if let ple {
                h = h + ple(h, ids: ids, cache: cache, mask: convMask)
            }
            let (x, inject) = attnHyperConnection(h)
            h = qwen4InjectResidual(h, linearAttn!(x, mask: convMask, cache: cache), inject!)
        } else {
            let cache = cache.map { cache -> CacheList in
                guard let list = cache as? CacheList else {
                    preconditionFailure(
                        "qwen4_moe attention cache must come from newCache(parameters:)")
                }
                return list
            }
            let (x, inject) = attnHyperConnection(h)
            h = qwen4InjectResidual(
                h, selfAttn!(x, mask: mask, cache: cache, positions: positions), inject!)
        }

        let (x, inject) = mlpHyperConnection(h)
        return qwen4InjectResidual(h, mlp(x), inject!)
    }
}

private final class Qwen4MoEModelInner: Module {
    let hc: Int
    let block: Int
    let firstAttention: Int
    let firstLinear: Int

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [Qwen4MoEDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4MoEGatedResidual

    init(_ args: Qwen4MoEConfiguration.TextConfiguration) {
        hc = args.hcCount
        block = args.indexerCompressRatio
        firstAttention = args.layerTypes.firstIndex(of: "full_attention")!
        firstLinear = args.layerTypes.firstIndex(of: "linear_attention")!
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0 ..< args.hiddenLayers).map { Qwen4MoEDecoderLayer(args, layerIndex: $0) }
        _hyperConnectionMixer.wrappedValue = Qwen4MoEGatedResidual(args, useCombine: false)
        super.init()
    }

    func positionState(in cache: [KVCache]?) -> ArraysCache? {
        guard let list = cache?[firstAttention] as? CacheList, list.count > 2 else { return nil }
        return list[2] as? ArraysCache
    }

    func callAsFunction(
        _ ids: MLXArray,
        cache: [KVCache]?,
        inputEmbeddings: MLXArray? = nil,
        deltas: MLXArray? = nil
    ) -> MLXArray {
        var h = inputEmbeddings ?? embedTokens(ids)

        let attentionCache = (cache?[firstAttention] as? CacheList)?[0]
        let mask = createAttentionMask(h: h, cache: attentionCache)
        let convMask = (cache?[firstLinear] as? ArraysCache)?.makeMask(N: h.dim(1))

        let positions = qwen4ImagePositions(
            deltas: deltas,
            state: positionState(in: cache),
            offset: attentionCache?.offset ?? 0,
            length: h.dim(1),
            block: block)

        h = tiled(h, repetitions: [1, 1, hc])
        for (i, layer) in layers.enumerated() {
            h = layer(
                h, mask: mask, convMask: convMask, cache: cache?[i], ids: ids,
                positions: positions)
        }
        return hyperConnectionMixer(h).mixed
    }
}

// MARK: - On-Demand Vision Wrapper

private final class Qwen4MoEVision: Module {
    @ModuleInfo(key: "vision_tower") var model: Qwen3VLVision.VisionModel

    init(_ config: Qwen4MoEConfiguration) {
        _model.wrappedValue = Qwen3VLVision.VisionModel(config.visionConfiguration)
        super.init()
    }
}

// MARK: - Qwen4MoE VLM

public final class Qwen4MoE: Module, VLMModel, KVCacheDimensionProvider {
    public let config: Qwen4MoEConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    @ModuleInfo(key: "vision_tower") private var visionModel: Qwen3VLVision.VisionModel?
    @ModuleInfo(key: "model") private var model: Qwen4MoEModelInner
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?

    private let onDemandVision: OnDemandComponent<Qwen4MoEVision>

    public init(_ config: Qwen4MoEConfiguration) {
        self.config = config
        let text = config.textConfiguration
        self.vocabularySize = text.vocabularySize
        self.kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _visionModel.wrappedValue = Qwen3VLVision.VisionModel(config.visionConfiguration)
        _model.wrappedValue = Qwen4MoEModelInner(text)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        onDemandVision = OnDemandComponent(.vision) { Qwen4MoEVision(config) }
        Qwen4MoEIndexerKeyCache.register()
        super.init()
    }

    public var loraLayers: [Module] {
        model.layers
    }

    private func vision() throws -> Qwen3VLVision.VisionModel {
        if let visionModel { return visionModel }
        return try onDemandVision.load().model
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead { return lmHead(hidden) }
        return model.embedTokens.asLinear(hidden)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let capacity = try parameters?.effectiveKVCacheCapacity() {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: model.layers.count { !$0.isLinear })
        }
        return model.layers.enumerated().map { index, layer in
            if layer.isLinear {
                return ArraysCache(size: layer.ple == nil ? 2 : 4)
            }
            if index == model.firstAttention {
                return CacheList(KVCacheSimple(), Qwen4MoEIndexerKeyCache(), ArraysCache(size: 1))
            }
            return CacheList(KVCacheSimple(), Qwen4MoEIndexerKeyCache())
        }
    }

    /// Splices vision embeddings into `textEmbeds` at `imageTokenId` / `videoTokenId` positions.
    private func spliceVisionFeatures(
        inputIds: MLXArray,
        textEmbeds: MLXArray,
        visionFeatures: MLXArray
    ) throws -> MLXArray {
        let idsFlat = inputIds.asArray(Int.self)
        var indices: [Int32] = []
        indices.reserveCapacity(visionFeatures.dim(0))
        for (idx, id) in idsFlat.enumerated()
        where id == config.imageTokenId || id == config.videoTokenId {
            indices.append(Int32(idx))
        }
        guard indices.count == visionFeatures.dim(0) else {
            throw VLMError.processing(
                "Qwen4MoE image token count (\(indices.count)) != vision feature count (\(visionFeatures.dim(0)))"
            )
        }
        let origShape = textEmbeds.shape
        let flatEmbeds = textEmbeds.reshaped(-1, origShape[origShape.count - 1])
        flatEmbeds[MLXArray(indices), 0...] = visionFeatures.asType(textEmbeds.dtype)
        return flatEmbeds.reshaped(origShape)
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let rawIds = input.text.tokens
        let ids2D = rawIds.ndim == 1 ? rawIds[.newAxis, 0...] : rawIds
        let total = ids2D.dim(1)
        guard total > 0 else {
            return .tokens(input.text)
        }

        var pixelParts: [MLXArray] = []
        var frames: [THW] = []
        if let img = input.image {
            pixelParts.append(img.pixels)
            if let f = img.frames { frames.append(contentsOf: f) }
        }
        if let vid = input.video {
            pixelParts.append(vid.pixels)
            if let f = vid.frames { frames.append(contentsOf: f) }
        }

        var mergedEmbeddings: MLXArray? = nil
        var allDeltas: MLXArray? = nil

        if !pixelParts.isEmpty && !frames.isEmpty {
            let tower = try vision()
            let typedPixels = concatenated(pixelParts, axis: 0)
                .asType(tower.patchEmbed.proj.weight.dtype)
            let (visionHidden, _) = tower(typedPixels, gridTHW: frames)
            let textEmbeds = model.embedTokens(ids2D)
            mergedEmbeddings = try spliceVisionFeatures(
                inputIds: ids2D, textEmbeds: textEmbeds, visionFeatures: visionHidden)

            var deltas = try qwen4ImageDeltas(
                ids: ids2D.asArray(Int.self),
                frames: frames,
                imageTokenId: config.imageTokenId,
                videoTokenId: config.videoTokenId,
                mergeSize: config.visionConfiguration.spatialMergeSize)
            // Carry forward any accumulated position delta from earlier image turns in this cache.
            if let posState = model.positionState(in: cache), let prev = posState[0] {
                let carry = prev[0..., -1, 0...].max(axis: -1)
                deltas = deltas + expandedDimensions(expandedDimensions(carry, axis: -1), axis: -1)
            }
            allDeltas = deltas
        }

        let stepSize = Swift.max(1, prefill.resolvedStepSize())
        var start = 0
        while start < total {
            let end = Swift.min(start + stepSize, total)
            let idsChunk = ids2D[0..., start ..< end]
            let embChunk = mergedEmbeddings?[0..., start ..< end, 0...]
            let deltaChunk = allDeltas?[0..., start ..< end, 0...]
            let hidden = model(
                idsChunk, cache: cache, inputEmbeddings: embChunk, deltas: deltaChunk)
            if end == total {
                let lastHidden = hidden[0..., (hidden.dim(1) - 1)..., 0...]
                return .logits(LMOutput(logits: projectLogits(lastHidden), state: state))
            }
            eval(cache)
            start = end
        }
        return .tokens(input.text)
    }

    public func callAsFunction(
        _ input: LMInput.Text,
        cache: [any KVCache]?,
        state: LMOutput.State?
    ) -> LMOutput {
        let rawIds = input.tokens
        let ids2D = rawIds.ndim == 1 ? rawIds[.newAxis, 0...] : rawIds
        let hidden = model(ids2D, cache: cache)
        return LMOutput(logits: projectLogits(hidden), state: state)
    }

    // MARK: - Checkpoint Preparation

    public var excludedCheckpointNamespaces: [String] {
        ["mtp", "model.mtp"]
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        let fold = checkpoint.weights.keys.contains { key in
            key.hasPrefix("model.language_model.")
                || (key.hasPrefix("language_model.") && key.contains(".ngram_embedding.shards."))
        }

        var checkpoint = try checkpoint.mapNames(Self.checkpointName)
        var weights = filterLMHeadWeights(
            from: checkpoint.weights, tiedWordEmbeddings: config.textConfiguration.tieWordEmbeddings
        )

        let visCfg = config.visionConfiguration
        var groupedExperts = [String: [Int: MLXArray]]()
        for key in weights.keys.sorted() {
            let value = weights[key]!

            // Vision patch_embed normalization across 2D (mlx-lm#2141), 5D HF, and 5D MLX layouts.
            if key == "vision_tower.patch_embed.proj.weight" {
                if value.ndim == 2 {
                    let outC = value.dim(0)
                    weights[key] = value.reshaped(
                        outC, visCfg.inChannels, visCfg.temporalPatchSize,
                        visCfg.patchSize, visCfg.patchSize
                    ).transposed(0, 2, 3, 4, 1)
                } else if value.ndim == 5 && value.dim(-1) != visCfg.inChannels {
                    weights[key] = value.transposed(0, 2, 3, 4, 1)
                }
                continue
            }
            if key.hasPrefix("vision_tower.") && key.contains("position_ids") {
                weights[key] = nil
                continue
            }

            if Self.ngramConstants.contains(where: { key.hasSuffix($0) }) {
                try checkNGramConstant(key, value: value)
                weights[key] = nil
                continue
            }

            if key.hasSuffix("mlp.experts.gate_up_proj") {
                let base = key.dropLast("experts.gate_up_proj".count)
                let mid = value.dim(-2) / 2
                weights[key] = nil
                weights["\(base)switch_mlp.gate_proj.weight"] = value[.ellipsis, ..<mid, 0...]
                weights["\(base)switch_mlp.up_proj.weight"] = value[.ellipsis, mid..., 0...]
                continue
            }
            if key.hasSuffix("mlp.experts.down_proj") {
                let base = key.dropLast("experts.down_proj".count)
                weights[key] = nil
                weights["\(base)switch_mlp.down_proj.weight"] = value
                continue
            }
            if let parsed = Self.parseExpertWeightKey(key) {
                weights[key] = nil
                groupedExperts["\(parsed.base).switch_mlp.\(parsed.proj).weight", default: [:]][
                    parsed.index] = value
                continue
            }

            if key.hasSuffix("conv1d.weight"), value.ndim == 3, value.dim(1) == 1 {
                weights[key] = value.transposed(0, 2, 1)
            }
            if fold, Self.foldOne.contains(where: { key.hasSuffix($0) }) {
                weights[key] = value + MLXArray(1, dtype: value.dtype)
            }
        }
        for (target, parts) in groupedExperts {
            let ordered = (0 ..< parts.count).compactMap { parts[$0] }
            if ordered.count == parts.count {
                weights[target] = stacked(ordered)
            }
        }

        // Merge block_inject_weight into input_mix_weight_down.
        for key in weights.keys.sorted() where key.hasSuffix("block_inject_weight.weight") {
            let prefix = key.dropLast("block_inject_weight.weight".count)
            let down = "\(prefix)input_mix_weight_down"
            let inject = "\(prefix)block_inject_weight"
            try Self.moveQuantization(&checkpoint, from: [down, inject], to: [down])
            Self.mergeLinears(&weights, [down, inject], target: down)
        }

        // Split equal row shards into per-head n-gram tables.
        for key in weights.keys.sorted() where key.hasSuffix("ngram_embedding.shards.0.weight") {
            let prefix = String(key.dropLast("shards.0.weight".count))
            let count = weights.keys.count {
                $0.hasPrefix("\(prefix)shards.") && $0.hasSuffix(".weight")
            }
            let sizes = try ngramEmbedding(forKey: key).headVocabSizes
            try Self.moveQuantization(
                &checkpoint, from: (0 ..< count).map { "\(prefix)shards.\($0)" },
                to: sizes.indices.map { "\(prefix)\($0)" })
            for name in ["weight", "scales", "biases"]
            where weights["\(prefix)shards.0.\(name)"] != nil {
                let shards = try (0 ..< count).map { i in
                    guard let shard = weights.removeValue(forKey: "\(prefix)shards.\(i).\(name)")
                    else {
                        throw ModelFactoryError.invalidConfiguration(
                            "qwen4_moe: missing \(prefix)shards.\(i).\(name)")
                    }
                    return shard
                }
                for (h, table) in try Self.splitRows(shards, sizes: sizes).enumerated() {
                    weights["\(prefix)\(h).\(name)"] = table
                }
            }
        }

        checkpoint.weights = weights
        return checkpoint
    }

    private static let foldOne = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    private static let ngramConstants = [
        "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes",
        "ple_embedding.ngram_heads_offsets",
    ]

    private static func parseExpertWeightKey(_ key: String) -> (
        base: Substring, index: Int, proj: Substring
    )? {
        guard
            let match = key.wholeMatch(
                of: /^(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$/),
            let idx = Int(match.2)
        else { return nil }
        return (match.1, idx, match.3)
    }

    private static func checkpointName(_ name: String) -> String? {
        if name.hasPrefix("mtp.") || name.hasPrefix("model.mtp.") {
            return nil
        }
        if name.hasPrefix("model.vision_tower.") {
            return "vision_tower." + name.dropFirst("model.vision_tower.".count)
        }
        if name.hasPrefix("model.visual.") {
            return "vision_tower." + name.dropFirst("model.visual.".count)
        }
        if name.hasPrefix("visual.") {
            return "vision_tower." + name.dropFirst("visual.".count)
        }
        if name.hasPrefix("vision_tower.") {
            return name
        }
        var name = name
        if name.hasPrefix("model.language_model.") {
            name = "model." + name.dropFirst("model.language_model.".count)
        } else if name.hasPrefix("language_model.") {
            name.removeFirst("language_model.".count)
        }
        return name.replacing(/\.ngram_embedding\.shard_(\d+)\./) {
            ".ngram_embedding.shards.\($0.1)."
        }
    }

    private func ngramEmbedding(forKey key: String) throws -> Qwen4MoENGramEmbedding {
        let index = key.components(separatedBy: ".layers.").dropFirst().first?
            .split(separator: ".").first.flatMap { Int($0) }
        guard let index, model.layers.indices.contains(index),
            let ple = model.layers[index].ple
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: \(key) is not in a ple_layer_ids layer")
        }
        return ple.pleEmbedding
    }

    private func checkNGramConstant(_ key: String, value: MLXArray) throws {
        let table = try ngramEmbedding(forKey: key)
        let rebuilt = table.rebuiltConstant(String(key.split(separator: ".").last!))!
        if !arrayEqual(rebuilt, value.asType(rebuilt.dtype)).item(Bool.self) {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: \(key): n-gram hash constants do not match checkpoint")
        }
    }

    private static func moveQuantization(
        _ checkpoint: inout ModelCheckpoint, from sources: [String], to destinations: [String]
    ) throws {
        guard var settings = checkpoint.perLayerQuantization, let first = sources.first else {
            return
        }
        let quantization = settings.quantization(layer: first)
        guard sources.allSatisfy({ settings.quantization(layer: $0) == quantization }) else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: \(sources.joined(separator: ", ")) quantized differently")
        }
        for source in sources {
            settings.perLayerQuantization[source] = nil
        }
        for destination in destinations {
            settings.perLayerQuantization[destination] = quantization.map { .quantize($0) } ?? .skip
        }
        checkpoint.perLayerQuantization = settings
    }

    private static func mergeLinears(
        _ weights: inout [String: MLXArray], _ parts: [String], target: String
    ) {
        for name in ["weight", "scales", "biases"] {
            let keys = parts.map { "\($0).\(name)" }
            if keys.allSatisfy({ weights[$0] != nil }) {
                weights["\(target).\(name)"] = concatenated(
                    keys.map { weights.removeValue(forKey: $0)! }, axis: -2)
            }
        }
    }

    private static func splitRows(_ shards: [MLXArray], sizes: [Int]) throws -> [MLXArray] {
        let rows = shards[0].dim(0)
        guard sizes.reduce(0, +) <= rows * shards.count else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: n-gram shards hold \(rows * shards.count) rows, need \(sizes.reduce(0, +))"
            )
        }
        var tables: [MLXArray] = []
        var start = 0
        for size in sizes {
            let end = start + size
            let first = start / rows
            let last = (end - 1) / rows
            let pieces = (first ... last).map { i in
                shards[i][Swift.max(start - i * rows, 0) ..< Swift.min(end - i * rows, rows)]
            }
            tables.append(concatenated(pieces))
            start = end
        }
        return tables
    }
}

extension Qwen4MoE: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        [
            .vision: [
                CheckpointComponent(
                    name: "vision_tower",
                    namespaces: ["vision_tower", "model.vision_tower", "visual", "model.visual"],
                    destination: "vision_tower"
                )
            ]
        ]
    }

    public var onDemandComponents: [AnyOnDemandComponent] { [onDemandVision] }
}

extension Qwen4MoE: FileBackedWeightsProviding {
    /// Leaves quantized per-head n-gram tables in the weight files. Each token reads a few
    /// rows of them, so loading the tables would spend most of their memory on rows never used.
    public func prepareFileBackedWeights(
        urls: [URL], perLayerQuantization: BaseConfiguration.PerLayerQuantization?
    ) throws -> [String] {
        // Model path of each table tensor, and where its bytes are.
        var located = [String: (file: Int, span: SafetensorSpan)]()
        for (file, url) in urls.enumerated() {
            guard let spans = try? safetensorSpansInFileOrder(url: url) else { continue }
            for span in spans where span.name.contains(".ngram_embedding.") {
                if let name = Self.checkpointName(span.name) {
                    located[name] = (file, span)
                }
            }
        }

        var files = [Int: MappedWeightFile]()
        func rows(_ name: String) throws -> MappedRows? {
            guard let (file, span) = located[name] else { return nil }
            if files[file] == nil {
                files[file] = try MappedWeightFile(url: urls[file])
            }
            return MappedRows(span, in: files[file]!)
        }

        var unread = [String]()
        for (path, module) in namedModules() {
            guard let embedding = module as? Qwen4MoENGramEmbedding else { continue }
            var tables = [Qwen4MoENGramFileTable]()
            var namespaces = [String]()
            for (head, rowCount) in embedding.headVocabSizes.enumerated() {
                let table = "\(path).ngram_embedding.\(head)"
                guard let weightSpan = located["\(table).weight"]?.span,
                    let scalesSpan = located["\(table).scales"]?.span,
                    let biasesSpan = located["\(table).biases"]?.span
                else { break }
                // Layer settings are keyed by the serialized name.
                let namespace = String(weightSpan.name.dropLast(".weight".count))
                guard let quantization = perLayerQuantization?.quantization(layer: namespace),
                    quantization.mode == .affine,
                    embedding.headDim % quantization.groupSize == 0,
                    embedding.headDim * quantization.bits % 32 == 0,
                    let scaleType = Self.scaleTypes[scalesSpan.dtype],
                    biasesSpan.dtype == scalesSpan.dtype, weightSpan.dtype == "U32",
                    weightSpan.shape == [rowCount, embedding.headDim * quantization.bits / 32],
                    scalesSpan.shape == [rowCount, embedding.headDim / quantization.groupSize],
                    biasesSpan.shape == scalesSpan.shape,
                    tables.first.map({
                        $0.quantization == quantization && $0.scaleType == scaleType
                    }) ?? true,
                    let weight = try rows("\(table).weight"),
                    let scales = try rows("\(table).scales"),
                    let biases = try rows("\(table).biases")
                else { break }
                tables.append(
                    Qwen4MoENGramFileTable(
                        weight: weight, scales: scales, biases: biases, scaleType: scaleType,
                        quantization: quantization))
                namespaces.append(namespace)
            }

            // Another layout, such as row shards or unquantized tables, loads as before.
            if tables.count == embedding.headVocabSizes.count {
                try embedding.useFileTables(tables)
                unread += namespaces
            } else if embedding.usesFileTables {
                try embedding.useLoadedTables()
            }
        }
        return unread
    }

    private static let scaleTypes: [String: DType] = [
        "BF16": .bfloat16, "F16": .float16, "F32": .float32,
    ]
}

extension Qwen4MoE: PreparedInputSplitting {
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int) -> LMInput?
    {
        QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            mergeSize: config.visionConfiguration.spatialMergeSize)
    }
}

extension Qwen4MoE {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}
