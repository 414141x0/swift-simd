// swift-tools-version: 6.4

import PackageDescription

let settings: [SwiftSetting] = [.enableExperimentalFeature("Lifetimes"), .swiftLanguageMode(.v6), .strictMemorySafety()]

let package = Package(
    name: "swift-simd",
    platforms: [.macOS("27.0"), .iOS("27.0"), .tvOS("27.0"), .watchOS("27.0"), .visionOS("27.0")],
    products: [.library(name: "SIMDKit", targets: ["SIMDKit"])],
    targets: [
        .target(name: "SIMDKit", swiftSettings: settings),
        .testTarget(name: "SIMDKitTests", dependencies: ["SIMDKit"], swiftSettings: settings),
    ]
)
