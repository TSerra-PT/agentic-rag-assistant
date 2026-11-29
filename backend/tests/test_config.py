from app.config import Settings


def test_cors_origins_accept_comma_separated_and_json(monkeypatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000, http://127.0.0.1:3000")
    assert Settings().cors_origins == ["http://localhost:3000", "http://127.0.0.1:3000"]

    monkeypatch.setenv("CORS_ORIGINS", '["http://example.test"]')
    assert Settings().cors_origins == ["http://example.test"]
