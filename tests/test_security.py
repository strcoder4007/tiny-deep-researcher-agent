from research_agent import security
from research_agent.tools.base import fetch_url


def _resolver(ip):
    def resolve(host, port):
        return [(2, 1, 6, "", (ip, 0))]

    return resolve


def test_is_safe_public_url_blocks_private_and_local():
    assert not security.is_safe_public_url("http://127.0.0.1/", _resolver("127.0.0.1"))
    assert not security.is_safe_public_url("http://x.test/", _resolver("10.0.0.5"))
    assert not security.is_safe_public_url(
        "http://x.test/", _resolver("169.254.169.254")
    )
    assert security.is_safe_public_url(
        "https://example.com/a", _resolver("93.184.216.34")
    )


def test_is_safe_public_url_rejects_schemes_and_localhost():
    assert not security.is_safe_public_url("file:///etc/passwd")
    assert not security.is_safe_public_url("http://localhost:8080/")


def test_strip_invisible_and_wrap():
    text = "he\u200bllo\u202e world\x00"
    assert security.strip_invisible(text) == "hello world"
    wrapped = security.wrap_untrusted("body", "https://example.com")
    assert wrapped.startswith(security.UNTRUSTED_OPEN)
    assert "source: https://example.com" in wrapped
    assert wrapped.endswith(security.UNTRUSTED_CLOSE)


def test_fetch_url_blocks_private_targets():
    title, message = fetch_url("http://127.0.0.1:8080/")
    assert title == "error"
    assert "blocked" in message.lower() or "private" in message.lower()
