"""python -m kefu 入口"""
from __future__ import annotations


def main() -> None:
    from kefu.app import create_app
    from kefu.config import get_settings

    settings = get_settings()
    app = create_app(settings)
    app.run(host=settings.host, port=settings.port, debug=settings.debug)


if __name__ == "__main__":
    main()
