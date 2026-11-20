#!/usr/bin/env bash
# Dependency-free Android build using a JDK and the official Android SDK tools.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")" && pwd)"
: "${JAVA_HOME:?Set JAVA_HOME to a JDK 17 or newer}"
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK root}"
export PATH="$JAVA_HOME/bin:$PATH"
build_tools="${ANDROID_BUILD_TOOLS:-$ANDROID_HOME/build-tools/35.0.0}"
platform_jar="${ANDROID_PLATFORM_JAR:-$ANDROID_HOME/platforms/android-35/android.jar}"
out="$project_dir/build"
python3 - "$out" <<'PYBUILD'
import shutil,sys
from pathlib import Path
root=Path(sys.argv[1])
for name in ('classes','dex','tests'):
    folder=root/name
    if folder.exists():shutil.rmtree(folder)
    folder.mkdir(parents=True)
PYBUILD
"$JAVA_HOME/bin/javac" --release 8 -d "$out/tests" "$project_dir/app/src/main/java/local/ollama/chat/ConnectionConfig.java" "$project_dir/app/src/main/java/local/ollama/chat/LoginBootstrap.java" "$project_dir/tests/ConnectionConfigTest.java"
"$JAVA_HOME/bin/java" -cp "$out/tests" ConnectionConfigTest
"$build_tools/aapt2" compile --dir "$project_dir/app/src/main/res" -o "$out/resources.zip"
"$build_tools/aapt2" link -o "$out/resources.apk" -I "$platform_jar" --manifest "$project_dir/app/src/main/AndroidManifest.xml" --auto-add-overlay "$out/resources.zip"
mapfile -d '' sources < <(find "$project_dir/app/src/main/java" -name '*.java' -print0)
"$JAVA_HOME/bin/javac" --release 8 -classpath "$platform_jar" -d "$out/classes" "${sources[@]}"
mapfile -d '' classes < <(find "$out/classes" -name '*.class' -print0)
JAVA_HOME="$JAVA_HOME" "$build_tools/d8" -JXmx256M --min-api 26 --lib "$platform_jar" --output "$out/dex" "${classes[@]}"
cp "$out/resources.apk" "$out/unsigned.apk"
(cd "$out/dex" && zip -q -j "$out/unsigned.apk" classes*.dex)
"$build_tools/zipalign" -f -p 4 "$out/unsigned.apk" "$out/aligned.apk"
signing_dir="${OLLAMA_ANDROID_SIGNING_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/ollama-chat-android}"
mkdir -p "$signing_dir"
chmod 700 "$signing_dir"
key_file="$signing_dir/client.keystore"
if [[ ! -f "$key_file" ]]; then
    "$JAVA_HOME/bin/keytool" -genkeypair -keystore "$key_file" -storepass android -keypass android -alias ollama-client -keyalg RSA -keysize 3072 -validity 10000 -dname 'CN=Ollama Chat Local Client' -noprompt
    chmod 600 "$key_file"
fi
JAVA_HOME="$JAVA_HOME" "$build_tools/apksigner" sign --ks "$key_file" --ks-key-alias ollama-client --ks-pass pass:android --key-pass pass:android --out "$out/ollama-chat.apk" "$out/aligned.apk"
JAVA_HOME="$JAVA_HOME" "$build_tools/apksigner" verify --verbose "$out/ollama-chat.apk"
"$build_tools/aapt2" dump badging "$out/ollama-chat.apk"
(cd "$out" && sha256sum ollama-chat.apk > ollama-chat.apk.sha256)
printf '\nAPK: %s\n' "$out/ollama-chat.apk"
