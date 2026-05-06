"""ZeroMQ REQ/REP 模式示例：客户端（REQ，正常用法）

启动命令：
    python code/course1/req/client.py

注意：必须先启动 server.py，再启动 client.py。
"""

import zmq


def echo_client() -> None:
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect("tcp://localhost:5555")

    msg = "Hello, ZeroMQ!"
    print(f"发送消息: {msg}")

    socket.send(msg.encode())
    reply = socket.recv()
    print(f"收到回显: {reply.decode()}")


if __name__ == "__main__":
    echo_client()
