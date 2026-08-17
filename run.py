#!/usr/bin/env python3
"""SpectMap entry point.

    python run.py                     # serve on the configured host/port
    python run.py --port 8080
    python run.py --config path.yaml
"""

import argparse
import logging


def main():
    parser = argparse.ArgumentParser(description="SpectMap — WISP frequency coordination map")
    parser.add_argument("--config", default=None, help="Path to config YAML (default: config/config.yaml)")
    parser.add_argument("--host", default=None, help="Override bind host")
    parser.add_argument("--port", type=int, default=None, help="Override port")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from spectmap.server import create_app
    app = create_app(args.config)
    server = app.config["SPECTMAP"]["server"]
    host = args.host or server.get("host", "127.0.0.1")
    port = args.port or server.get("port", 8000)
    print(f"\n  SpectMap running at http://{host}:{port}\n")
    app.run(host=host, port=port, debug=args.debug or server.get("debug", False))


if __name__ == "__main__":
    main()
