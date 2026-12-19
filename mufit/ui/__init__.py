"""! @brief Launcher for the fimufit web UI.

    fimufit-ui                  start on this computer and open the browser
    fimufit-ui --host 0.0.0.0   share on the network (set FIMUFIT_PASSWORD first)
    fimufit-ui --data D:/fits   keep projects in another folder
"""
import argparse
import os
import socket
import sys
import threading
import webbrowser


def _free_port(host, preferred):
    for port in [preferred] + list(range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host if host != "0.0.0.0" else "", port))
                return port
            except OSError:
                continue
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fimufit-ui", description="Start the fimufit web interface.")
    ap.add_argument("--host", default=os.environ.get("FIMUFIT_HOST", "127.0.0.1"),
                    help="127.0.0.1 = only this computer (default), 0.0.0.0 = whole network")
    ap.add_argument("--port", type=int, default=int(os.environ.get("FIMUFIT_PORT", "8765")))
    ap.add_argument("--data", help="folder for projects (default: ~/fimufit or FIMUFIT_HOME)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = ap.parse_args(argv)
    if args.data:
        os.environ["FIMUFIT_HOME"] = args.data

    import uvicorn
    from .server import get_app, home

    port = _free_port(args.host, args.port)
    shown = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    url = f"http://{shown}:{port}/"
    print("\n  fimufit is running at {}\n  Projects are saved in {}\n  Close this window (or press Ctrl+C) to stop.\n".format(url, home()))
    if args.host == "0.0.0.0" and not os.environ.get("FIMUFIT_PASSWORD"):
        print("  WARNING: shared on the network without a password. Set FIMUFIT_PASSWORD to require one.\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(get_app(), host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    sys.exit(main())
