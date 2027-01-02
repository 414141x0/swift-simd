#!/bin/zsh
# Compiles the modules as Embedded Swift with strict memory safety and warnings as errors, and checks that they never say `unsafe`.
# Then the same for iPhones, where the compiler counts on fewer instructions than on a Mac. Simulators don't show that.
# Usage: Tools/audit.sh [path to swiftc]
set -e
root=${0:A:h:h}
swiftc=${1:-swiftc}
out=$(mktemp -d)
trap "rm -rf '$out'" EXIT
export SDKROOT=${SDKROOT:-$(xcrun --show-sdk-path)}
# The C part, with checks of bounds, memory that is cleared, and signed pointers.
for cpu in arm64 arm64e; do
    print '#include "matrix.h"' | xcrun clang -x c -target $cpu-apple-macos27.0 -std=c17 -O2 -fbounds-safety -ftrivial-auto-var-init=zero -fstack-protector-strong \
        -Wall -Wextra -Werror -Wno-unused-function -I $root/Sources/CMatrix -c - -o $out/header.out
done
print "CMatrix: ok"
for target in arm64-apple-macos27.0 arm64-apple-ios27.0; do
    sdk=${${target:#*ios*}:+macosx}; sdk=${sdk:-iphoneos}
    for m in SIMDKit MatrixKit "MatrixKit -D AMX"; do
        flags=(${=m}); m=${flags[1]}; shift flags
        SDKROOT=$(xcrun --sdk $sdk --show-sdk-path) $swiftc -target $target -O -wmo -parse-as-library -swift-version 6 -enable-experimental-feature Embedded -enable-experimental-feature Lifetimes -enable-experimental-feature SafeInteropWrappers \
            $flags -strict-memory-safety -warnings-as-errors -I $root/Sources/CMatrix -module-name $m -emit-module -emit-module-path $out/$m.swiftmodule -emit-object -o $out/$m.o $root/Sources/$m/*.swift
        print "$m $flags for $sdk: ok ($(stat -f %z $out/$m.o) bytes)"
        if sed 's,//.*,,' $root/Sources/$m/*.swift | grep -nE '(^|[^a-zA-Z])(unsafe|@safe|@unchecked)([^a-zA-Z]|$)|Unsafe[A-Z][a-zA-Z]*Pointer'; then
            print "$m contains unsafe code"; exit 1
        fi
    done
done
