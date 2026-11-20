#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
SDK=${POCKETBOOK_SDK:-$HOME/.cache/ollama-pocketbook-build/sdk-6.5/SDK-B288}
if [[ ! -x "$SDK/usr/bin/arm-obreey-linux-gnueabi-gcc.br_real" ]]; then
    echo 'PocketBook SDK not found. Run python3 pocketbook/bootstrap-sdk.py or set POCKETBOOK_SDK.' >&2
    exit 1
fi
SYSROOT="$SDK/usr/arm-obreey-linux-gnueabi/sysroot"
CC="$SDK/usr/bin/arm-obreey-linux-gnueabi-gcc.br_real"
export LD_LIBRARY_PATH="$SDK/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$ROOT/build"
"$CC" --sysroot="$SYSROOT" -B"$SDK/usr/arm-obreey-linux-gnueabi/bin/" -fno-use-linker-plugin -std=gnu11 -Os -Wall -Wextra -Werror \
    -Wno-error=deprecated-declarations -fstack-protector-strong -D_FORTIFY_SOURCE=2 \
    -I"$SYSROOT/usr/local/include" -I"$ROOT/vendor" -I"$ROOT/src" \
    "$ROOT/src/app.c" "$ROOT/src/network.c" "$ROOT/src/protocol.c" "$ROOT/src/client_settings.c" "$ROOT/vendor/cJSON.c" \
    -L"$SYSROOT/usr/local/lib" -Wl,--allow-shlib-undefined -Wl,-z,relro,-z,now \
    -o "$ROOT/build/ollama-chat.app" -linkview -lcurl -lpthread -lm
"$SDK/usr/bin/arm-obreey-linux-gnueabi-strip" "$ROOT/build/ollama-chat.app"
"$SDK/usr/bin/arm-obreey-linux-gnueabi-readelf" -h "$ROOT/build/ollama-chat.app"
"$SDK/usr/bin/arm-obreey-linux-gnueabi-readelf" -d "$ROOT/build/ollama-chat.app" | sed -n '/NEEDED/p'
(cd "$ROOT/build" && sha256sum ollama-chat.app > ollama-chat.app.sha256)
printf 'Built %s\n' "$ROOT/build/ollama-chat.app"
python3 - "$ROOT" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
root = Path(sys.argv[1])
with ZipFile(root / 'build/ollama-chat-pocketbook.zip', 'w', ZIP_DEFLATED) as package:
    package.write(root / 'build/ollama-chat.app', 'applications/ollama-chat.app')
    package.write(root / 'README.md', 'README.md')
    package.write(root / 'vendor/LICENSE.cJSON', 'LICENSE.cJSON')
print('Install package:', root / 'build/ollama-chat-pocketbook.zip')
PY
