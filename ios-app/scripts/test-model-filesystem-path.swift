import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

// Guard the actual engine-opening call against reintroducing URL encoding.
let source = try String(contentsOfFile: "ios-app/Mercan/UI/LlamaState.swift", encoding: .utf8)
precondition(source.contains("engine.initialize(modelPath: modelURL.path(percentEncoded: false),"))
precondition(!source.contains("engine.initialize(modelPath: modelURL.path(),"))

// Exercise Foundation URL construction and the native filesystem-open boundary,
// including a literal "%20" that must not be decoded a second time.
let fm = FileManager.default
let directory = fm.temporaryDirectory.appendingPathComponent("mercan model % path " + UUID().uuidString, isDirectory: true)
try fm.createDirectory(at: directory, withIntermediateDirectories: true)
defer { try? fm.removeItem(at: directory) }
let magic = Data([0x47, 0x47, 0x55, 0x46])
for filename in ["model 2.mercan", "model%20.mercan", "Güleç deneme.mercan", "gulec10b.mercan"] {
    let url = directory.appendingPathComponent(filename)
    try magic.write(to: url)
    let filesystemPath = url.path(percentEncoded: false)
    precondition(URL(fileURLWithPath: filesystemPath).lastPathComponent == filename)
    precondition(fm.fileExists(atPath: filesystemPath))
    let file = filesystemPath.withCString { fopen($0, "rb") }
    guard let file else { fatalError("POSIX fopen failed for \(filename)") }
    var bytes = [UInt8](repeating: 0, count: 4)
    let n = bytes.withUnsafeMutableBytes { fread($0.baseAddress, 1, 4, file) }
    fclose(file)
    precondition(n == 4 && Data(bytes) == magic)
    precondition(url.path() != filesystemPath, "test must cover an encoded parent path")
    print("MODEL_PATH_PASS \(filename)")
}
