# fimufit web UI as a container, for hosting on a server, NAS or cloud service.
#   docker build -t fimufit .
#   docker run -p 8765:8765 -v fimufit-data:/data -e FIMUFIT_PASSWORD=choose-one fimufit
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY mufit ./mufit
RUN pip install --no-cache-dir . && useradd -m fimufit && mkdir /data && chown fimufit /data
USER fimufit
ENV FIMUFIT_HOME=/data
VOLUME /data
EXPOSE 8765
CMD ["fimufit-ui", "--host", "0.0.0.0", "--port", "8765", "--no-browser"]
