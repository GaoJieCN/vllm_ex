"""ZeroMQ PUSH/PULL 模式示例：PUSH 端（逐 token 推送）

本示例对应 vLLM 中 EngineCoreProc 一侧的角色：模型每生成一个 token 就立即
通过 PUSH 端推送出去，全部生成完毕后再发一个 END 结束标志。

启动顺序（重要）：
    1. 先启动 server.py（PULL 端）：python code/course1/push/server.py
    2. 再启动本进程（PUSH 端）：python code/course1/push/client.py
"""

import time

import zmq


def generate_tokens():
    """模拟模型逐 token 生成。"""
    for token in ["Hello", " world", ",", " how", " are", " you", "?"]:
        yield token
        time.sleep(0.1)


def main() -> None:
    context = zmq.Context()
    sender = context.socket(zmq.PUSH)
    sender.connect("tcp://localhost:7777")

    print("PUSH: 开始推送 token……")

    for token in generate_tokens():
        sender.send_string(token)
        print(f"PUSH: 已推送 token = {token!r}")

    sender.send_string("END")
    print("PUSH: 全部 token 已推送，发送结束标志。")

    sender.close()
    context.term()


if __name__ == "__main__":
    main()
