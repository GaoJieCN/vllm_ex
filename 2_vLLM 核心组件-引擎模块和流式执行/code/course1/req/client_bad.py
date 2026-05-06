"""ZeroMQ REQ/REP 模式示例：客户端（REQ，故意违规演示）

本示例展示：在没收到上一次响应之前再次调用 send() 会触发
zmq.error.ZMQError: Operation cannot be accomplished in current state

启动命令：
    python code/course1/req/client_bad.py
"""

import zmq


def echo_client_bad() -> None:
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect("tcp://localhost:5555")

    msg = "Hello, ZeroMQ!"
    print(f"发送消息: {msg}")

    socket.send(msg.encode())
    socket.send(msg.encode())

    reply = socket.recv()
    print(f"收到回显: {reply.decode()}")


if __name__ == "__main__":
    echo_client_bad()
