FROM node:24-bookworm-slim AS frontend
WORKDIR /src
COPY web/package*.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm test && npm run build

FROM golang:1.25-bookworm AS backend
WORKDIR /src
COPY server/go.mod server/go.sum ./
RUN go mod download
COPY server/ ./
RUN go test ./... && CGO_ENABLED=0 go build -trimpath -o /kvwatch .

FROM debian:bookworm-slim
WORKDIR /app
COPY --from=backend /kvwatch /app/kvwatch
COPY --from=frontend /src/dist /app/web
ENV NVIDIA_DRIVER_CAPABILITIES=utility
EXPOSE 6769
ENTRYPOINT ["/app/kvwatch"]
