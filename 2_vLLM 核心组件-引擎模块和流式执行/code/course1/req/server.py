"""ZeroMQ REQ/REP 模式示例：服务端（REP，回显）

启动命令：
    python code/course1/req/server.py
"""

import zmq


def echo_server() -> None:
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:5555")

    print("回显服务端已启动，等待客户端连接……")

    while True:
        message = socket.recv()
        print(f"收到消息: {message.decode()}")

        socket.send(message)


if __name__ == "__main__":
    try:
        echo_server()
    except KeyboardInterrupt:
        print("\n服务端关闭。")
