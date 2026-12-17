#! /usr/bin/env bash
# Build the container from a branch, tag or commit of the repository on GitHub
# usage: docker_build.sh [version], the default is main
set -e

version=${1:-main}
echo "Building with branch/checkout: ${version}"

source=$(mktemp -d)
trap 'rm -rf "${source}"' EXIT
# this needs all the history, as the version number comes from the git tags
git clone https://github.com/flint-crew/treasure-island.git "${source}"
git -C "${source}" checkout "${version}"

# build the container and update tag
docker build -f "${source}/containers/Dockerfile" -t "treasure-island:${version}" "${source}"
