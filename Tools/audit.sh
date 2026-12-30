#!/bin/zsh
# Compiles the modules as Embedded Swift with strict memory safety and warnings as errors, and checks that they never say `unsafe`.
# Usage: Tools/audit.sh [path to swiftc]
set -e
root=${0:A:h:h}
swiftc=${1:-swiftc}
out=$(mktemp -d)
trap "rm -rf '$out'" EXIT
export SDKROOT=${SDKROOT:-$(xcrun --show-sdk-path)}
for m in SIMDKit MatrixKit "MatrixKit -D AMX"; do
    flags=(${=m}); m=${flags[1]}; shift flags
    $swiftc -O -wmo -parse-as-library -swift-version 6 -enable-experimental-feature Embedded -enable-experimental-feature Lifetimes -enable-experimental-feature SafeInteropWrappers \
        $flags -strict-memory-safety -warnings-as-errors -I $root/Sources/CMatrix -module-name $m -emit-module -emit-module-path $out/$m.swiftmodule -emit-object -o $out/$m.o $root/Sources/$m/*.swift
    print "$m $flags: ok ($(stat -f %z $out/$m.o) bytes)"
    if sed 's,//.*,,' $root/Sources/$m/*.swift | grep -nE '(^|[^a-zA-Z])(unsafe|@safe|@unchecked)([^a-zA-Z]|$)|Unsafe[A-Z][a-zA-Z]*Pointer'; then
        print "$m contains unsafe code"; exit 1
    fi
done
