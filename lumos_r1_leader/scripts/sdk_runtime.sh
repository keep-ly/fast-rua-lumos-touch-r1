#!/usr/bin/env bash

ensure_lumos_sdk_runtime() {
    local project_root=$1
    local compat_root="$project_root/teleoperation/vendor/compat/focal-arm64/usr/lib"
    local compat_arch="$compat_root/aarch64-linux-gnu"
    local native_root="$project_root/teleoperation/vendor/native"
    local link target

    for link in \
        "$compat_root/liborocos-kdl.so.1.4" \
        "$compat_arch/libtinyxml2.so.6" \
        "$compat_arch/libyaml-cpp.so.0.6"
    do
        case "$link" in
            */liborocos-kdl.so.1.4) target=liborocos-kdl.so.1.4.0 ;;
            */libtinyxml2.so.6) target=libtinyxml2.so.6.2.0 ;;
            */libyaml-cpp.so.0.6) target=libyaml-cpp.so.0.6.2 ;;
        esac
        if [ ! -f "$(dirname -- "$link")/$target" ]; then
            echo "Lumos SDK兼容库缺失：$(dirname -- "$link")/$target" >&2
            return 2
        fi
        if [ ! -L "$link" ] || [ "$(readlink -- "$link" 2>/dev/null || true)" != "$target" ]; then
            ln -sfn "$target" "$link" || {
                echo "无法建立Lumos SDK兼容链接：$link -> $target" >&2
                return 2
            }
        fi
    done

    export LD_LIBRARY_PATH="$native_root:$compat_root:$compat_arch${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

