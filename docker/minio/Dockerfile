FROM minio/minio:RELEASE.2024-03-15T01-07-19Z

RUN dnf install -y curl && dnf clean all

EXPOSE 9000 9001

ENTRYPOINT ["minio"]
CMD ["server", "/data", "--console-address", ":9001"]
