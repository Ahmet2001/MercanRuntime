import SwiftUI
import Foundation
import UniformTypeIdentifiers
import MercanRuntime

struct BenchmarkView: View {
    @ObservedObject var llamaState: LlamaState
    @State private var showGulecImporter = false
    @State private var gulecResult: String?

    var body: some View {
        List {
            Section {
                Text("Runs a short deterministic prompt locally and measures generation throughput. It does not add messages to your conversation.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)

                Button {
                    Task { await llamaState.runBenchmark() }
                } label: {
                    HStack {
                        Label(llamaState.isBenchmarking ? "Running…" : "Run benchmark", systemImage: "speedometer")
                        Spacer()
                        if llamaState.isBenchmarking {
                            ProgressView()
                        }
                    }
                }
                .disabled(llamaState.isBenchmarking || llamaState.isGenerating)
            }

            Section("Gulec vMTP CPU (experimental)") {
                Text("Select the verified 291M FP32 .mercan file from Files. This runs five pretokenized reference steps on the CPU, checks root/morph predictions and reports units/s. It is not a raw-text chat test. The current chat model is temporarily released to reduce memory pressure.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)

                Button {
                    showGulecImporter = true
                } label: {
                    Label("Test Gulec .mercan", systemImage: "cpu")
                }
                .disabled(llamaState.isBenchmarking || llamaState.isGenerating || llamaState.isLoadingModel || llamaState.modelSuspendedForSpeech)

                if let result = gulecResult {
                    Text(result)
                        .font(.footnote.monospacedDigit())
                        .textSelection(.enabled)
                }
            }

            if let result = llamaState.benchmarkResult {
                Section("Latest result") {
                    DiagnosticBenchmarkRow(label: "Model", value: result.modelName)
                    DiagnosticBenchmarkRow(label: llamaState.usingGulecPreview ? "Programs" : "Tokens", value: "\(result.generatedTokens)")
                    DiagnosticBenchmarkRow(label: "Duration", value: String(format: "%.2f s", result.duration))
                    DiagnosticBenchmarkRow(label: "Throughput", value: String(format: llamaState.usingGulecPreview ? "%.1f units/s" : "%.1f tok/s", result.tokensPerSecond))
                }
            }
        }
        .navigationTitle("Benchmark")
        .fileImporter(isPresented: $showGulecImporter,
                      allowedContentTypes: [UTType(filenameExtension: "mercan", conformingTo: .data) ?? .data],
                      allowsMultipleSelection: false) { result in
            switch result {
            case .success(let files):
                guard let source = files.first else { return }
                gulecResult = "Running CPU reference test..."
                Task { @MainActor in
                    do {
                        gulecResult = try await llamaState.runGulecCPUProbe(at: source)
                    } catch {
                        gulecResult = error.localizedDescription
                    }
                }
            case .failure(let error):
                gulecResult = error.localizedDescription
            }
        }
    }
}

private struct DiagnosticBenchmarkRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack {
            Text(label)
            Spacer()
            Text(value).foregroundStyle(.secondary)
        }
    }
}


// Only the five pretokenized FP32 regression inputs are embedded here, not
// checkpoint weights or training data. The expected IDs are from the
// verified 291M / 1B-token base checkpoint. Other weights are not implied to
// match this model-specific probe. No approximate tokenizer is substituted.
enum GulecCPUProbe {
    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    private static func lastError() -> Failure {
        let detail = mercan_gulec_vmtp_last_error().map { String(cString: $0) } ?? "Unknown native error"
        return Failure(message: detail)
    }

    static func run(at url: URL) throws -> String {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }

        guard let model = url.path.withCString({ mercan_gulec_vmtp_load($0) }) else { throw lastError() }
        defer { mercan_gulec_vmtp_free(model) }
        guard let context = mercan_gulec_vmtp_context_create(model, 8, 42) else { throw lastError() }
        defer { mercan_gulec_vmtp_context_free(context) }

        let cases: [([Int32], [Int32], [Int32], [Int32])] = [
            ([9], [], [916, 100], [5]),
            ([11, 12], [0, 3], [35], []),
            ([13], [], [13], []),
            ([15, 16], [], [35], []),
            ([17], [9], [35], [])
        ]
        let start = ProcessInfo.processInfo.systemUptime
        for (index, fixture) in cases.enumerated() {
            var unit = mercan_gulec_vmtp_unit()
            unit.root_count = UInt32(fixture.0.count)
            unit.morph_count = UInt32(fixture.1.count)
            withUnsafeMutableBytes(of: &unit.roots) { storage in
                let ids = storage.bindMemory(to: Int32.self)
                for (i, id) in fixture.0.enumerated() { ids[i] = id }
            }
            withUnsafeMutableBytes(of: &unit.morphs) { storage in
                let ids = storage.bindMemory(to: Int32.self)
                for (i, id) in fixture.1.enumerated() { ids[i] = id }
            }
            guard mercan_gulec_vmtp_decode_unit(context, &unit) == 0 else { throw lastError() }
            var prediction = mercan_gulec_vmtp_unit()
            guard mercan_gulec_vmtp_predict(context, 0, 40, &prediction) == 0 else { throw lastError() }
            let nr = Int(prediction.root_count)
            let nm = Int(prediction.morph_count)
            guard nr > 0, nr <= 64, nm <= 64 - nr else { throw Failure(message: "Invalid native slot count") }
            let roots = withUnsafeBytes(of: &prediction.roots) { Array($0.bindMemory(to: Int32.self).prefix(nr)) }
            let morphs = withUnsafeBytes(of: &prediction.morphs) { Array($0.bindMemory(to: Int32.self).prefix(nm)) }
            guard roots == fixture.2, morphs == fixture.3 else {
                throw Failure(message: "Reference mismatch at step \(index + 1): roots \(roots), morphs \(morphs)")
            }
        }
        let elapsed = max(ProcessInfo.processInfo.systemUptime - start, 0.001)
        return String(format: "5/5 root/morph predictions matched.\nCPU: %.2f s, %.2f units/s.\nIncludes decode and greedy head prediction; excludes model opening. Not BPE tok/s.", elapsed, Double(cases.count) / elapsed)
    }
}
