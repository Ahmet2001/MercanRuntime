import Foundation
import MercanRuntime

actor MercanRuntimeEngine: InferenceEngine {
    private var runtimeContext: MercanRuntimeContext?
    private var samplingConfiguration = SamplingConfiguration.standard
    private var reasoningEnabled = false
    private var streamPresentationEnabled = true
    var isComplete: Bool = true

    init() {}

    func initialize(
        modelPath: String,
        contextSize: UInt32,
        onProgress: (@Sendable (Float) -> Void)? = nil
    ) async throws {
        let context = try await Task.detached(priority: .userInitiated) {
            try MercanRuntimeContext.create_context(
                path: modelPath,
                contextSize: contextSize,
                onProgress: onProgress
            )
        }.value
        runtimeContext = context
        await context.setSampling(samplingConfiguration)
    }

    func setSampling(_ configuration: SamplingConfiguration) async {
        samplingConfiguration = configuration
        if let runtimeContext {
            await runtimeContext.setSampling(configuration)
        }
    }

    func setReasoningEnabled(_ enabled: Bool) async {
        reasoningEnabled = enabled
    }

    func supportsReasoningControl() async -> Bool {
        await runtimeContext?.supportsReasoningControl() ?? false
    }

    /// Buffered tool-use candidates must not appear in the chat before validation.
    func setStreamPresentationEnabled(_ enabled: Bool) async {
        streamPresentationEnabled = enabled
        if !enabled { await LiveTokenCoalescer.shared.clearPresentation() }
    }

    func generateNext(messages: [(role: String, content: String)]) async throws {
        guard let context = runtimeContext else {
            throw NSError(
                domain: "MercanRuntimeEngine",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "libmercan runtime is not initialized"]
            )
        }

        if streamPresentationEnabled {
            await LiveTokenCoalescer.shared.beginGeneration()
        }
        await context.setSampling(samplingConfiguration)
        try await context.completion_init(messages: messages, enableThinking: reasoningEnabled, useCache: true)
        isComplete = false
    }

    func encodePrompt(messages: [(role: String, content: String)]) async throws {
        guard let context = runtimeContext else {
            throw NSError(
                domain: "MercanRuntimeEngine",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "libmercan runtime is not initialized"]
            )
        }
        try await context.completion_init(messages: messages, enableThinking: reasoningEnabled, useCache: false)
        isComplete = true
    }

    func streamToken() async throws -> String? {
        guard let context = runtimeContext else { return nil }

        if await context.is_done {
            isComplete = true
            if streamPresentationEnabled {
                await LiveTokenCoalescer.shared.finishGeneration()
            }
            return nil
        }

        let token = try await context.completion_loop()
        if !token.isEmpty && streamPresentationEnabled {
            await LiveTokenCoalescer.shared.ingest(token)
        }
        if await context.is_done {
            isComplete = true
            if streamPresentationEnabled {
                await LiveTokenCoalescer.shared.finishGeneration()
            }
        }
        return token
    }

    func stop() async {
        isComplete = true
        if streamPresentationEnabled {
            await LiveTokenCoalescer.shared.finishGeneration()
        }
        if let context = runtimeContext {
            await context.clearGenerationState()
        }
    }

    func resume() async {
        isComplete = false
    }

    func clear() async {
        if let context = runtimeContext {
            await context.clear()
        }
        await LiveTokenCoalescer.shared.clearPresentation()
        isComplete = true
    }

    func modelInfo() -> String {
        "Mercan Runtime (libmercan)"
    }

    func clearGenerationState() async {
        if let context = runtimeContext {
            await context.clearGenerationState()
        }
    }

    var currentEntropy: Float {
        get async { await runtimeContext?.currentEntropy ?? 0 }
    }

    var averageEntropy: Float {
        get async { await runtimeContext?.averageEntropy ?? 0 }
    }

    func countTokens(for messages: [(role: String, content: String)]) async -> Int {
        guard let context = runtimeContext else { return 0 }
        return await context.countTokens(messages: messages, enableThinking: reasoningEnabled)
    }

    func deinitialize() async {
        runtimeContext = nil
        await LiveTokenCoalescer.shared.clearPresentation()
        isComplete = true
    }
}


/// Raw-text Güleç decoder inference through the structured Program SDK.
/// Native 0.17.2 morphology is not exact Zemberek 0.21.0; caller must opt in.
/// No LFM token sampling, chat template or tool execution. EOS is model-declared.
actor GulecProgramEngine: InferenceEngine {
    private var session: OpaquePointer?
    private var sampling = SamplingConfiguration.standard
    private var contextLimit: UInt32 = 1024
    private var generated = 0
    private var pending: [UInt8] = []
    var isComplete = true
    static let previewTokenizer = "gulec_v4_native017_preview"
    static let maxContext: UInt32 = 1024
    static let generationLimit = 128

    deinit {
        if let session { mercan_program_free(session) }
    }

    private static func failure() -> LlamaError {
        let detail = mercan_program_last_error().map { String(cString: $0) } ?? "Unknown program SDK error"
        return .decodeFailed(detail)
    }

    func initialize(modelPath: String, contextSize: UInt32,
                    onProgress: (@Sendable (Float) -> Void)?) async throws {
        if let session { mercan_program_free(session); self.session = nil }
        contextLimit = max(2, min(Self.maxContext, contextSize))
        onProgress?(0)
        let opened = modelPath.withCString { path in
            Self.previewTokenizer.withCString { tokenizer in
                mercan_program_open(path, contextLimit, 42, tokenizer)
            }
        }
        guard let opened else { throw Self.failure() }
        session = opened
        isComplete = true
        onProgress?(1)
    }

    func setSampling(_ configuration: SamplingConfiguration) async { sampling = configuration }
    func setReasoningEnabled(_ enabled: Bool) async {}
    func supportsReasoningControl() async -> Bool { false }

    /// This is the base model's raw continuation, not a trained chat template.
    private func prompt(_ messages: [(role: String, content: String)]) -> String {
        messages.filter { $0.role == "user" || $0.role == "assistant" }
            .map { $0.content }.joined(separator: "\n")
    }

    func countTokens(for messages: [(role: String, content: String)]) async -> Int {
        guard let session else { return 0 }
        let text = prompt(messages)
        let n = text.withCString { mercan_program_count(session, $0, text.utf8.count) }
        return n < 0 ? Int(contextLimit) + 1 : Int(n)
    }

    func generateNext(messages: [(role: String, content: String)]) async throws {
        guard let session else { throw Self.failure() }
        let text = prompt(messages)
        let result = text.withCString { mercan_program_prefill(session, $0, text.utf8.count, UInt64.random(in: 1...UInt64.max)) }
        guard result > 0 else { throw Self.failure() }
        generated = 0
        pending.removeAll(keepingCapacity: true)
        isComplete = false
    }

    /// No prefix-rewind support in the initial structured provider. Rebuild
    /// the prompt on the next generation instead of decoding twice.
    func encodePrompt(messages: [(role: String, content: String)]) async throws {
        if let session, mercan_program_reset(session, 42) != 0 { throw Self.failure() }
        pending.removeAll()
        isComplete = true
    }

    private func textFromPending(final: Bool) -> String {
        // Keep only a possibly incomplete UTF-8 codepoint at the end. Invalid
        // completed byte sequences use Swift's replacement policy explicitly.
        var keep = 0
        if !final && !pending.isEmpty {
            var start = pending.count - 1
            while start > 0 && (pending[start] & 0xc0) == 0x80 && pending.count - start < 4 { start -= 1 }
            let lead = pending[start]
            let expected = (lead >= 0xc2 && lead <= 0xdf) ? 2 :
                           (lead >= 0xe0 && lead <= 0xef) ? 3 :
                           (lead >= 0xf0 && lead <= 0xf4) ? 4 : 1
            let available = pending.count - start
            if expected > available { keep = available }
        }
        let end = pending.count - keep
        let result = String(decoding: pending.prefix(end), as: UTF8.self)
        pending = Array(pending.suffix(keep))
        return result
    }

    func streamToken() async throws -> String? {
        guard let session, !isComplete else { return nil }
        if generated >= Self.generationLimit || mercan_program_position(session) >= contextLimit {
            isComplete = true
            return pending.isEmpty ? nil : textFromPending(final: true)
        }
        var buffer = [CChar](repeating: 0, count: 16384)
        let n = buffer.withUnsafeMutableBufferPointer {
            mercan_program_next(session, max(0, sampling.temperature),
                                UInt32(max(1, sampling.topK)), $0.baseAddress, Int32($0.count))
        }
        if n < 0 { isComplete = true; throw Self.failure() }
        if n == 0 { isComplete = true; return pending.isEmpty ? nil : textFromPending(final: true) }
        pending.append(contentsOf: buffer.prefix(Int(n)).map { UInt8(bitPattern: $0) })
        generated += 1
        let final = generated >= Self.generationLimit || mercan_program_position(session) >= contextLimit
        if final { isComplete = true }
        return textFromPending(final: final)
    }

    func stop() async { isComplete = true; pending.removeAll() }
    func resume() async { isComplete = false }
    func clear() async {
        if let session { _ = mercan_program_reset(session, 42) }
        pending.removeAll()
        generated = 0
        isComplete = true
    }
    func clearGenerationState() async { isComplete = true; pending.removeAll() }
    func modelInfo() -> String { "Güleç vMTP CPU continuation / 0.17 tokenizer PREVIEW" }
    func deinitialize() async {
        if let session { mercan_program_free(session); self.session = nil }
        pending.removeAll()
        isComplete = true
    }
}
