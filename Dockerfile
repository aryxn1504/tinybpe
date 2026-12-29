FROM rust:1.83-slim AS rust-builder
WORKDIR /build
COPY rust_core ./rust_core
RUN cd rust_core && cargo build --release

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
COPY --from=rust-builder /build/rust_core/target/release/libtinybpe_core.so ./rust_core/target/release/libtinybpe_core.so
EXPOSE 8012
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8012"]
