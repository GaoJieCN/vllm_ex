"""ZeroMQ DEALER/ROUTER 模式示例：单文件演示 1 个 engine（ROUTER） + 3 个 client（DEALER）

启动命令：
    python code/course1/deal/server.py

观察输出特点：
    1. 多个 client 异步发送请求，无需等待响应；
    2. 服务端用 ROUTER 接收，自动获取每条消息的发送方身份（identity）；
    3. 服务端按身份将响应路由回对应客户端。
"""

import threading
import time
import uuid

import zmq


def client(client_id: int) -> None:
    context = zmq.Context.instance()
    socket = context.socket(zmq.DEALER)

    identity = f"Client-{client_id}".encode("utf-8")
    socket.setsockopt(zmq.IDENTITY, identity)

    socket.connect("tcp://localhost:6666")
    print(f"[Client {client_id}] 启动，连接到引擎……")

    for i in range(5):
        request = {
            "msg_id": str(uuid.uuid4()),
            "query": f"请求 {i} 来自 {client_id}",
            "timestamp": time.time(),
        }
        socket.send_json(request)
        print(f"[Client {client_id}] 发送请求: {request['msg_id']}")

        time.sleep(0.1)

    for _ in range(5):
        try:
            response = socket.recv_json(flags=zmq.NOBLOCK)
            print(f"[Client {client_id}] 收到响应: {response}")
        except zmq.Again:
            time.sleep(0.1)
            continue

    socket.close()


def engine() -> None:
    context = zmq.Context.instance()
    frontend = context.socket(zmq.ROUTER)
    frontend.bind("tcp://*:6666")

    print("推理引擎启动，监听端口 6666……")

    def process_inference(data: dict) -> dict:
        """模拟一次同步推理任务，加上人为延迟。"""
        time.sleep(0.5)
        return {
            "status": "success",
            "result": f"推理完成: {data['query']}",
            "processed_at": time.time(),
        }

    try:
        while True:
            multipart = frontend.recv_multipart()
            if not multipart:
                continue

            identity = multipart[0]
            message = multipart[-1]
            request = zmq.utils.jsonapi.loads(message)

            print(f"引擎收到来自 {identity.decode()} 的请求: {request['msg_id']}")

            result = process_inference(request)

            response = {
                "msg_id": request["msg_id"],
                "reply": result,
                "from_engine": "Engine-0",
            }
            frontend.send_multipart([identity, zmq.utils.jsonapi.dumps(response)])

    except KeyboardInterrupt:
        print("\n引擎关闭。")
    finally:
        frontend.close()


if __name__ == "__main__":
    engine_thread = threading.Thread(target=engine, daemon=True)
    engine_thread.start()

    time.sleep(1)

    client_threads = []
    for i in range(3):
        t = threading.Thread(target=client, args=(i,), daemon=True)
        t.start()
        client_threads.append(t)

    try:
        for t in client_threads:
            t.join()
        time.sleep(2)
    except KeyboardInterrupt:
        print("\n主程序退出。")
