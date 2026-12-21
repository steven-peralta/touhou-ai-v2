# The web player as a static site: the engine compiled to WebAssembly, onnxruntime-web and the page.
# Build from the repository root:  docker build -f web/Dockerfile -t touhou-ai-web .
# The game data and the models are not in the image: /srv/game and /srv/models are served from
# whatever is mounted there (the six .DAT files; index.json and the .onnx files of src/export_onnx.py).
# /srv is also the whole site for a static host: the GitHub Pages workflow copies it out of the image
# and replaces config.json with the addresses of a bucket that holds game/ and models/.

FROM docker.io/emscripten/emsdk:7.0.5 AS engine
COPY lib/th06 /src/lib/th06
RUN make -C /src/lib/th06/web -j"$(nproc)" OUT=/out

FROM docker.io/library/node:22-alpine AS vendor
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/scripts ./scripts
RUN node scripts/vendor.mjs

FROM docker.io/nginxinc/nginx-unprivileged:1.31.7-alpine
COPY web/nginx.conf /etc/nginx/conf.d/default.conf
COPY web/index.html web/style.css web/config.json /srv/
COPY web/js /srv/js
COPY --from=engine /out /srv/engine
COPY --from=vendor /web/vendor /srv/vendor
