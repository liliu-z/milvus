#!/usr/bin/env bash
# Test image only. Use a separate modfile and preserve the module cache.
set -euo pipefail
go_cmd=$1
shift
module=github.com/zilliztech/woodpecker
version=v0.1.49
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"$go_cmd" mod download "$module@$version"
cp -R "$("$go_cmd" env GOMODCACHE)/$module@$version" "$work/wp"
chmod -R u+w "$work/wp"
patch_path="$PWD/scripts/woodpecker-replay.patch"
(cd "$work/wp" && git apply --check "$patch_path" && git apply "$patch_path")
cp go.mod "$work/test.mod"
cp go.sum "$work/test.sum"
"$go_cmd" mod edit -modfile="$work/test.mod" -replace="$module@$version=$work/wp"
resolved=$("$go_cmd" list -modfile="$work/test.mod" -m -f '{{.Dir}}' "$module")
test "$resolved" = "$work/wp"
echo "Using $module@$version with paged metadata and exact replay lookups"
"$go_cmd" build -modfile="$work/test.mod" "$@"
