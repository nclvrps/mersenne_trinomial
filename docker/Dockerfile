# syntax=docker/dockerfile:1
ARG ARCH=znver2
ARG UBUNTU=26.04

FROM ubuntu:${UBUNTU}

ARG ARCH

ENV DEBIAN_FRONTEND=noninteractive \
    ARCH=${ARCH}

RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install sudo -y && \
    apt-get install libgomp1 -y && \
    rm -rf /var/lib/apt/lists/*

RUN echo "ubuntu ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/ubuntu && \
    chmod 0440 /etc/sudoers.d/ubuntu

WORKDIR /app

COPY --chmod=755 microarch /app
COPY --chmod=644 unmerged_results.txt /app
COPY --chmod=644 out55.survivors.txt /app
COPY --chmod=755 entrypoint.sh /app

COPY --chmod=755 trinom.sh /app

COPY --chmod=755 ${ARCH}/${ARCH}_check-ntl-static /usr/local/bin/check-ntl

COPY --chmod=755 ${ARCH}/${ARCH}_coarse_sieve_fat /usr/local/bin/coarse_sieve

COPY --chmod=755 ${ARCH}/${ARCH}_irred_cpu /usr/local/bin/irred_cpu
COPY --chmod=755 ${ARCH}/${ARCH}_irred_gpu_fat /usr/local/bin/irred_gpu

COPY --chmod=755 ${ARCH}/${ARCH}_tsfactor_cpu_static /usr/local/bin/tsfactor_cpu
COPY --chmod=755 ${ARCH}/${ARCH}_tsfactor_gpu_fat_static /usr/local/bin/tsfactor_gpu

RUN mkdir -p /work && chown ubuntu:ubuntu /work

USER ubuntu
WORKDIR /work

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["/bin/bash"]
