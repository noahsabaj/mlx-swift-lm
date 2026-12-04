// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Qwen4MoEVLMTests: XCTestCase {

    private func tinyConfigJSON(
        modelType: String = "qwen4_moe",
        fullAttentionName: String = "full_attention",
        pleEmbedDim: Int = 32
    ) -> String {
        """
        {
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "\(modelType)",
          "image_token_id": 99,
          "video_token_id": 98,
          "vision_start_token_id": 96,
          "vision_end_token_id": 97,
          "tie_word_embeddings": false,
          "text_config": {
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
              "mrope_interleaved": true,
              "mrope_section": [2, 2, 2],
              "partial_rotary_factor": 0.5,
              "rope_theta": 10000000,
              "rope_type": "default"
            },
            "eos_token_id": [1, 2],
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "hc_count": 2,
            "hc_lowrank": 16,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 100,
            "ple_embed_dim": \(pleEmbedDim),
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "\(fullAttentionName)"],
            "full_attention_interval": 4,
            "output_gate_type": "sigmoid",
            "hidden_act": "silu",
            "tie_word_embeddings": false
          },
          "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "in_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [],
            "model_type": "qwen4_moe_vision"
          }
        }
        """
    }

    private func makeModel(pleEmbedDim: Int = 32) throws -> Qwen4MoE {
        let data = Data(tinyConfigJSON(pleEmbedDim: pleEmbedDim).utf8)
        let cfg = try JSONDecoder.json5().decode(Qwen4MoEConfiguration.self, from: data)
        try cfg.validateModelConfiguration()
        let model = Qwen4MoE(cfg)
        var weights: [String: MLXArray] = [:]
        for (i, (name, param)) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 }).enumerated() {
            let idx = MLXArray(Int32(0) ..< Int32(param.size))
            var vals = ((idx * 7 + Int32(i * 11)) % 97 - 48).asType(.float32) / 256
            if param.ndim == 1 && name.hasSuffix(".weight") { vals = vals + 1 }
            weights[name] = vals.reshaped(param.shape)
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return model
    }

    func testRegistryAndIndexedAttentionConfig() async throws {
        let data = Data(tinyConfigJSON(modelType: "qwen4_moe", fullAttentionName: "indexed_attention").utf8)
        let vlm = try await VLMTypeRegistry.shared.createModel(configuration: data, modelType: "qwen4_moe")
        XCTAssertTrue(vlm is Qwen4MoE)
        XCTAssertEqual(vlm.toolCallFormat, .xmlFunction)
        XCTAssertEqual(vlm.reasoningConfig, QwenReasoningProtocol.tagged)

        let llm = try await LLMTypeRegistry.shared.createModel(configuration: data, modelType: "qwen4_moe")
        XCTAssertTrue(llm is Qwen4ExpModel)
    }

    func testSanitize2DAnd5DPatchEmbedAndPrefixes() throws {
        let model = try makeModel()
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let conv5D = try XCTUnwrap(params["vision_tower.patch_embed.proj.weight"])
        // MLX Conv3d is [outC, T, P, P, inC]; mlx-lm#2141 stores 2D [outC, inC*T*P*P].
        let flat2D = conv5D.transposed(0, 4, 1, 2, 3).reshaped(conv5D.dim(0), -1)

        var ckpt: [String: MLXArray] = [:]
        for (k, v) in params where k.hasPrefix("vision_tower.") {
            ckpt["model." + k] = (k == "vision_tower.patch_embed.proj.weight") ? flat2D : v
        }
        let prepared = try model.prepareCheckpoint(.init(weights: ckpt))
        let restored = try XCTUnwrap(prepared.weights["vision_tower.patch_embed.proj.weight"])
        XCTAssertEqual(restored.shape, conv5D.shape)
        XCTAssertTrue(arrayEqual(restored, conv5D).item(Bool.self))
    }

    func testChunkedImagePrefillAndTextContinuationMatchSingleShot() throws {
        let model = try makeModel()
        // Image grid: T=1, H=4 patches (64px), W=6 patches (96px) -> 24 patches, merged by 2x2 -> 6 image tokens.
        let frame = THW(1, 4, 6)
        let pixels = MLXRandom.uniform(-1 ..< 1, [24, 3 * 2 * 16 * 16], key: MLXRandom.key(42))
        let ids: [Int32] = [5, 6, 7] + Array(repeating: 99, count: 6) + (10 ..< 31).map(Int32.init)
        let fullInput = LMInput(
            text: .init(tokens: MLXArray(ids).reshaped(1, ids.count)),
            image: .init(pixels: pixels, frames: [frame])
        )

        // Single-shot prefill of all 30 tokens.
        let cacheFull = try model.newCache(parameters: nil)
        guard case .logits(let fullOut) = try model.prepare(
            fullInput, cache: cacheFull, state: nil, prefill: .init(stepSize: 64)
        ) else {
            return XCTFail("expected logits")
        }
        let fullLast = fullOut.logits

        // Chunked prefill (stepSize = 7) of first 25 tokens (with image), then warm 5-token text continuation!
        let cacheChunked = try model.newCache(parameters: nil)
        let prefixInput = LMInput(
            text: .init(tokens: MLXArray(Array(ids[..<25])).reshaped(1, 25)),
            image: .init(pixels: pixels, frames: [frame])
        )
        guard case .logits(let prefOut) = try model.prepare(
            prefixInput, cache: cacheChunked, state: nil, prefill: .init(stepSize: 7)
        ) else {
            return XCTFail("expected prefix logits")
        }
        var state = prefOut.state
        var lastLogits = prefOut.logits
        for idx in 25 ..< 30 {
            let step = model(
                .init(tokens: MLXArray([ids[idx]]).reshaped(1, 1)),
                cache: cacheChunked,
                state: state
            )
            state = step.state
            lastLogits = step.logits
        }
        eval(fullLast, lastLogits)
        assertClose(
            lastLogits,
            fullLast,
            atol: 1e-4,
            reducedAtol: Double(MatmulPrecision.splitTolerance),
            "Chunked multimodal prefill + decode drifted from single-shot"
        )
    }

    func testPromptCacheRoundTripWithIndexerAndMRoPEState() throws {
        let model = try makeModel()
        let frame = THW(1, 4, 4)
        let pixels = MLXRandom.uniform(-1 ..< 1, [16, 3 * 2 * 16 * 16], key: MLXRandom.key(7))
        let ids: [Int32] = [3, 4] + Array(repeating: 99, count: 4) + [10, 11, 12, 13, 14, 15]
        let input = LMInput(
            text: .init(tokens: MLXArray(ids).reshaped(1, ids.count)),
            image: .init(pixels: pixels, frames: [frame])
        )
        let cache = try model.newCache(parameters: nil)
        guard case .logits(let out1) = try model.prepare(
            input, cache: cache, state: nil, prefill: .init(stepSize: 64)
        ) else { return XCTFail("expected logits") }

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4moe-cache-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try savePromptCache(url: url, cache: cache, state: out1.state)
        let loaded = try loadPromptCacheSnapshot(url: url)

        let nextTok = MLXArray([Int32(20)]).reshaped(1, 1)
        let stepA = model(.init(tokens: nextTok), cache: cache, state: out1.state).logits
        let stepB = model(.init(tokens: nextTok), cache: loaded.cache, state: loaded.state).logits
        eval(stepA, stepB)
        let diff = abs(stepA - stepB).max().item(Float.self)
        XCTAssertLessThan(diff, 1e-5, "Restored prompt cache drifted: \(diff)")
    }

    func testFileBackedNGramTablesMatchLoadedTables() throws {
        // MLX quantizes in groups of 32 or more, so each of the 4 heads is 32 wide.
        let source = try makeModel(pleEmbedDim: 128)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4moe-ngram-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        // A checkpoint with 4-bit n-gram tables, one per head, and the rest unquantized.
        // The reference model holds the same tables, dequantized.
        var weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        var dequantizedWeights = weights
        var layers = [String: BaseConfiguration.QuantizationOption]()
        for (name, value) in weights where name.contains(".ngram_embedding.") {
            let layer = String(name.dropLast(".weight".count))
            let (quantized, scales, biases) = MLX.quantized(value, groupSize: 32, bits: 4)
            weights[name] = quantized
            weights["\(layer).scales"] = scales
            weights["\(layer).biases"] = biases
            layers[layer] = .quantize(.init(groupSize: 32, bits: 4))
            dequantizedWeights[name] = dequantized(
                quantized, scales: scales, biases: biases, groupSize: 32, bits: 4)
        }
        XCTAssertEqual(layers.count, 4)
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))

        let config = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: Data(tinyConfigJSON(pleEmbedDim: 128).utf8))
        let fileBacked = Qwen4MoE(config)
        try loadWeights(
            modelDirectory: directory, model: fileBacked,
            perLayerQuantization: .init(quantization: nil, perLayerQuantization: layers))
        let tableParameters = fileBacked.parameters().flattened().count {
            $0.0.contains(".ngram_embedding.")
        }
        XCTAssertEqual(tableParameters, 0)

        let loaded = source
        try loaded.update(
            parameters: ModuleParameters.unflattened(dequantizedWeights), verify: [.all])
        eval(loaded)

        // One prefill chunk reads rows from many threads; the steps after it read from one.
        let ids = (0 ..< 44).map { Int32(3 + ($0 * 37) % 90) }
        func logits(_ model: Qwen4MoE) throws -> [MLXArray] {
            let cache = try model.newCache(parameters: nil)
            let prompt = LMInput(text: .init(tokens: MLXArray(Array(ids[..<40])).reshaped(1, 40)))
            guard
                case .logits(var output) = try model.prepare(
                    prompt, cache: cache, state: nil, prefill: .init(stepSize: 64))
            else {
                XCTFail("expected logits")
                return []
            }
            var all = [output.logits]
            for id in ids[40...] {
                output = model(
                    .init(tokens: MLXArray([id]).reshaped(1, 1)), cache: cache,
                    state: output.state)
                all.append(output.logits)
            }
            eval(all)
            return all
        }
        for (step, (a, b)) in zip(try logits(fileBacked), try logits(loaded)).enumerated() {
            XCTAssertTrue(arrayEqual(a, b).item(Bool.self), "step \(step) differs")
        }
    }
}
