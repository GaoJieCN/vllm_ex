"""ZeroMQ PUSH/PULL 模式示例：PULL 端（持续接收 token）

本示例对应 vLLM 中 AsyncLLM 一侧的角色：持续监听一条单向通信管道，
有 token 到达就立即接收并打印，直到收到 END 标记。

启动顺序（重要）：
    1. 先启动本进程（PULL 端）：python code/course1/push/server.py
    2. 再启动 client.py（PUSH 端）：python code/course1/push/client.py
"""

import zmq


def main() -> None:
    context = zmq.Context()
    receiver = context.socket(zmq.PULL)
    receiver.bind("tcp://*:7777")

    print("PULL: 等待 token 到达……")

    while True:
        token = receiver.recv_string()
        if token == "END":
            print("PULL: 收到结束标志，退出。")
            break
        print(f"PULL: 收到 token = {token!r}")

    receiver.close()
    context.term()


if __name__ == "__main__":
    main()
