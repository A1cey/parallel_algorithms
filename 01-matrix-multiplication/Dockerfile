# Optional: a ready-made Ubuntu 24.04 environment for this task, see README.md.
# Build without context (no COPY needed): docker build -t paralg - < Dockerfile
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      openmpi-bin libopenmpi-dev g++ cmake make git ca-certificates unzip \
      python3 python-is-python3 python3-matplotlib python3-pandas python3-seaborn \
 && rm -rf /var/lib/apt/lists/*

# The container is meant to run with the host user's id (--user), which has no
# home directory in the image. Open MPI is also allowed to run as root, in case
# the container runs as root (e.g. rootless podman).
ENV HOME=/tmp \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
