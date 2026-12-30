// swift-tools-version: 6.4

import PackageDescription

let settings: [SwiftSetting] = [.enableExperimentalFeature("Lifetimes"), .swiftLanguageMode(.v6), .strictMemorySafety()]

let package = Package(
    name: "swift-simd",
    platforms: [.macOS("27.0"), .iOS("27.0"), .tvOS("27.0"), .watchOS("27.0"), .visionOS("27.0")],
    products: [.library(name: "SIMDKit", targets: ["SIMDKit"]), .library(name: "MatrixKit", targets: ["MatrixKit"])],
    traits: [.trait(name: "AMX", description: "Uses the matrix unit of Apple's processors before M4 and A18 too, which Apple never described.")],
    targets: [
        .target(name: "SIMDKit", swiftSettings: settings),
        // A header with the one thing that Swift can't say yet: instructions for the matrix unit.
        .systemLibrary(name: "CMatrix"),
        .target(name: "MatrixKit", dependencies: ["CMatrix"], swiftSettings: settings + [.enableExperimentalFeature("SafeInteropWrappers"), .define("AMX", .when(traits: ["AMX"]))]),
        .testTarget(name: "MatrixKitTests", dependencies: ["MatrixKit"], swiftSettings: settings),
        .testTarget(name: "SIMDKitTests", dependencies: ["SIMDKit"], swiftSettings: settings),
    ]
)
