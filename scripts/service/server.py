from espire.app.task.server import EnvServer
import socket


def get_local_ip() -> str:
    """Using this if you do not want listen on 0.0.0.0"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "0.0.0.0"
    finally:
        s.close()
    return ip


if __name__ == "__main__":
    host_ip = "0.0.0.0"  # get_local_ip()

    pull_addr = f"tcp://{host_ip}:6001"
    pub_addr = f"tcp://{host_ip}:6000"

    print(f"[EnvServer] Binding at:\n  PULL={pull_addr}\n  PUB={pub_addr}")

    server = EnvServer(pull_addr=pull_addr, pub_addr=pub_addr)
    server.serve()
