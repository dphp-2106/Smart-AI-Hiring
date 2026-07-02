import socket
import pytest
from src.features.text_features import _get_model, _model_load_attempted

def block_network_connections():
    """Raises an error if any network connection is attempted."""
    # Store original connect
    original_socket_connect = socket.socket.connect

    def blocked_connect(self, address):
        # Allow local loopback if necessary for any internal pytest stuff,
        # but block external IPs/domains (like huggingface.co)
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError(f"Network call to {host} is blocked by offline constraint!")
        return original_socket_connect(self, address)
    
    # Monkeypatch
    socket.socket.connect = blocked_connect
    return original_socket_connect

def restore_network_connections(original):
    socket.socket.connect = original

def test_no_network_calls_during_model_load():
    """
    Ensure that loading the embedding model does not trigger any network requests,
    enforcing the strict offline/no-network operational constraint (R5).
    """
    import src.features.text_features as tf
    # Reset singleton state
    tf._model = None
    tf._model_load_attempted = False
    tf._jd_embedding = None

    orig_connect = block_network_connections()
    try:
        # This should attempt to load from local disk (if available) or fail gracefully,
        # but it MUST NOT raise the RuntimeError from blocked_connect
        model = tf._get_model()
        # It's fine if model is None (cache empty), as long as it didn't try to download
    finally:
        restore_network_connections(orig_connect)
