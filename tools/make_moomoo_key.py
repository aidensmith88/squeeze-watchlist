"""One-time: make an Ed25519 key pair for the moomoo AppKey (run anywhere with Python, e.g. Colab).
Paste the PUBLIC key into moomoo (open.moomoo.com/dashboard -> AppKey Management) and the PRIVATE key into the
GitHub secret MOOMOO_PRIVATE_KEY. Don't share the private key with anyone."""
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
k = ed25519.Ed25519PrivateKey.generate()
print('PUBLIC KEY (for moomoo):\n' + k.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode())
print('PRIVATE KEY (for the GitHub secret MOOMOO_PRIVATE_KEY):\n' + k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode())
