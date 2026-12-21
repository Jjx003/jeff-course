FROM texlive/texlive:latest
RUN apt-get update \
 && apt-get install -y --no-install-recommends librsvg2-bin poppler-utils python3-matplotlib python3-numpy python3-scipy python3-pip fonts-texgyre \
 && pip install --break-system-packages --no-cache-dir jax optax \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /work
