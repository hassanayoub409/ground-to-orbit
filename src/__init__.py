import os

# python.org installers on macOS ship without CA certificates, which breaks downloads (EuroSAT, ImageNet weights).
# certifi's bundle fixes that; an SSL_CERT_FILE you set yourself is respected.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass
