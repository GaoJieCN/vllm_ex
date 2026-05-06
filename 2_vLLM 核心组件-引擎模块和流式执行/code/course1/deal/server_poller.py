"""ZeroMQ DEALER/ROUTER + zmq.Poller 示例

相比 server.py，本示例在引擎线程中改用 zmq.Poller 实现非阻塞、事件驱动的
多套接字监听机制。这样，即使没有客户端消息到达，主循环也可以周期性醒来执行
其他工作（这里用一个 print 模拟）。

启动命令：
    python code/course1/deal/server_poller.py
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

    socket.connect("tcp://localhost:6667")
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
    frontend.bind("tcp://*:6667")

    print("推理引擎启动（Poller 版），监听端口 6667……")

    poller = zmq.Poller()
    poller.register(frontend, zmq.POLLIN)

    def process_inference(data: dict) -> dict:
        time.sleep(0.5)
        return {
            "status": "success",
            "result": f"推理完成: {data['query']}",
            "processed_at": time.time(),
        }

    try:
        while True:
            socks = dict(poller.poll(timeout=1000))

            if frontend in socks and socks[frontend] == zmq.POLLIN:
                multipart = frontend.recv_multipart()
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
            else:
                print("[Engine] 当前 1s 内无消息到达，可执行其他后台任务……")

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
