#!/usr/bin/env sh
set -eu

APP_HOME=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
GRADLE_VERSION="8.7"
DIST_ZIP="$HOME/.gradle/wrapper/dists/gradle-${GRADLE_VERSION}-bin/gradle-${GRADLE_VERSION}-bin.zip"
DIST_DIR="$HOME/.gradle/wrapper/dists/gradle-${GRADLE_VERSION}-bin/extracted"

if command -v gradle >/dev/null 2>&1; then
  exec gradle "$@"
fi

mkdir -p "$DIST_DIR"
if [ ! -x "$DIST_DIR/gradle-${GRADLE_VERSION}/bin/gradle" ]; then
  curl -fsSL "https://services.gradle.org/distributions/gradle-${GRADLE_VERSION}-bin.zip" -o "$DIST_ZIP"
  unzip -q -o "$DIST_ZIP" -d "$DIST_DIR"
  chmod +x "$DIST_DIR/gradle-${GRADLE_VERSION}/bin/gradle"
fi

exec "$DIST_DIR/gradle-${GRADLE_VERSION}/bin/gradle" "$@"
