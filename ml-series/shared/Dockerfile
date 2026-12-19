FROM texlive/texlive:latest
RUN apt-get update \
 && apt-get install -y --no-install-recommends librsvg2-bin poppler-utils python3-matplotlib python3-numpy python3-scipy fonts-texgyre \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /work
