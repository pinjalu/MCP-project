import requests

from mcp_project import oauth_callback_server


def test_register_callback_and_receive_request():
    received = {}
    port = 8799  # a distinct port from the real default, to avoid clashing with a running server
    url = oauth_callback_server.register_callback("/callback/test", received.update, port=port)

    try:
        assert url == f"http://127.0.0.1:{port}/callback/test"
        response = requests.get(url, params={"code": "abc123", "state": "xyz"}, timeout=5)
        assert response.status_code == 200
        assert received == {"code": "abc123", "state": "xyz"}
    finally:
        oauth_callback_server.reset_for_tests()


def test_unregistered_path_returns_200_without_crashing():
    port = 8798
    oauth_callback_server.ensure_server_running(port=port)
    try:
        response = requests.get(f"http://127.0.0.1:{port}/nothing-here", timeout=5)
        assert response.status_code == 200
    finally:
        oauth_callback_server.reset_for_tests()
