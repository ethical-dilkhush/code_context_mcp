#!/usr/bin/env bash
source ./lib/common.sh

# Build the project.
build() {
  compile "$1"
  echo "built"
}

function release {
  build prod
  upload dist/
}

release "$@"
