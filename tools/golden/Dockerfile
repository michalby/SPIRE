# Reference build of the original C++ SPIRE for golden data (PORTING_PLAN.md §9.1).
#   docker build -t spire-ref -f tools/golden/Dockerfile .
#   docker run --rm -v "$PWD:/repo" spire-ref \
#       python3 /repo/tools/golden/make_golden.py --harness /opt/spire_golden/spire_golden --out /repo/tests/parity/golden
FROM ubuntu:24.04
ARG GOLDEN_USE_CGAL=OFF
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake libgmp-dev libopenblas-dev libpng-dev libboost-dev libcgal-dev \
        python3 python3-numpy && rm -rf /var/lib/apt/lists/*
COPY src /src/src
COPY ext_libs /src/ext_libs
COPY tools/golden /src/tools/golden
RUN cmake -S /src/tools/golden -B /opt/spire_golden -DCMAKE_BUILD_TYPE=Release -DGOLDEN_USE_CGAL=${GOLDEN_USE_CGAL} \
    && cmake --build /opt/spire_golden -j"$(nproc)"
