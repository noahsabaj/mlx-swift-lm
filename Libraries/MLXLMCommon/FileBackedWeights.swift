// Copyright © 2026 Apple Inc.

import Foundation

/// A model that can leave some tensors in its weight files and read them when a forward pass
/// needs them, such as lookup tables too large to keep in memory.
public protocol FileBackedWeightsProviding {
    /// Map those tensors from `urls`, while the loader has exclusive access to the model.
    ///
    /// Returns the serialized namespaces the load must not read. The loader calls this only for
    /// ``ComponentLoading/onFirstUse``; the files must stay readable for the life of the model.
    func prepareFileBackedWeights(
        urls: [URL], perLayerQuantization: BaseConfiguration.PerLayerQuantization?
    ) throws -> [String]
}

/// A read-only memory map of one weight file.
package final class MappedWeightFile: @unchecked Sendable {
    let base: UnsafeRawPointer
    let byteCount: Int

    package init(url: URL) throws {
        let descriptor = open(url.path, O_RDONLY)
        guard descriptor >= 0 else { throw Self.lastError() }
        defer { close(descriptor) }

        var info = stat()
        guard fstat(descriptor, &info) == 0 else { throw Self.lastError() }
        byteCount = Int(info.st_size)
        guard byteCount > 0,
            let pointer = mmap(nil, byteCount, PROT_READ, MAP_PRIVATE, descriptor, 0),
            pointer != MAP_FAILED
        else { throw Self.lastError() }
        base = UnsafeRawPointer(pointer)
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: base), byteCount)
    }

    private static func lastError() -> POSIXError {
        POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
}

/// The rows of one 2-D tensor in a mapped weight file. Only the pages a read touches are
/// paged in, and the system can drop them again.
package struct MappedRows: @unchecked Sendable {
    private let file: MappedWeightFile
    private let start: UnsafeRawPointer
    package let rowCount: Int
    package let rowByteCount: Int

    /// `nil` when `span` is not a 2-D tensor inside `file`.
    package init?(_ span: SafetensorSpan, in file: MappedWeightFile) {
        guard span.shape.count == 2, span.shape[0] > 0, span.byteCount > 0,
            span.byteCount % Int64(span.shape[0]) == 0,
            span.offset >= 0, span.offset + span.byteCount <= Int64(file.byteCount)
        else { return nil }
        self.file = file
        start = file.base + Int(span.offset)
        rowCount = span.shape[0]
        rowByteCount = Int(span.byteCount) / rowCount

        // Lookups are random: read-ahead would page in rows nobody asked for.
        let page = Int(getpagesize())
        let first = Int(span.offset) / page * page
        madvise(
            UnsafeMutableRawPointer(mutating: file.base + first),
            Int(span.offset + span.byteCount) - first, MADV_RANDOM)
    }

    /// Copy row `row` to `destination`, which holds `rowByteCount` bytes.
    package func copyRow(_ row: Int, to destination: UnsafeMutableRawPointer) {
        precondition(row >= 0 && row < rowCount, "row \(row) is outside the mapped tensor")
        destination.copyMemory(from: start + row * rowByteCount, byteCount: rowByteCount)
    }
}
