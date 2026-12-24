"""用轻量生成器验证 HTTP 契约，无需加载模型。"""
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"), "需要 serve 依赖")
class ServiceTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from datapilot.serve import create_app

        self.calls = []

        def generate(messages, limit):
            self.calls.append((messages, limit))
            return "SELECT 1", "stop", 10, 3

        self.client = self.enterContext(TestClient(create_app(lambda: generate)))
        self.body = dict(model="sft-v3-e2", messages=[dict(role="user", content="订单数")])

    def test_completion(self):
        self.assertEqual(self.client.get("/health").json()["model"], self.body["model"])
        self.assertEqual(self.client.get("/v1/models").json()["data"][0]["id"], self.body["model"])
        result = self.client.post("/v1/chat/completions", json=self.body).json()
        self.assertEqual(result["choices"][0]["message"]["content"], "SELECT 1")
        self.assertEqual(result["usage"]["total_tokens"], 13)
        self.assertEqual(self.calls, [(self.body["messages"], 256)])

    def test_reject(self):
        for field, value, status in [("model", "other", 404), ("stream", True, 422),
                                     ("max_tokens", 257, 422), ("messages", [], 422),
                                     ("temperature", 1, 422)]:
            response = self.client.post("/v1/chat/completions", json={**self.body, field: value})
            self.assertEqual(response.status_code, status)
        self.assertFalse(self.calls)

    def test_model_switch_and_manifest(self):
        from fastapi.testclient import TestClient
        from datapilot.serve import build_manifest, create_app, resolve_model

        adapter, name = resolve_model("base")
        self.assertIsNone(adapter)
        self.assertEqual(name, "base")
        manifest = build_manifest(None, "base")
        self.assertEqual(manifest["model_version"], "base")
        self.assertIsNone(manifest["adapter_sha256"])

        with TestClient(create_app(lambda: (lambda m, k: ("SELECT 2", "stop", 5, 2)),
                                   model_name="d4-k8-scale")) as client:
            self.assertEqual(client.get("/health").json()["model"], "d4-k8-scale")
            self.assertEqual(client.post("/v1/chat/completions",
                                         json=dict(model="sft-v3-e2", messages=self.body["messages"])).status_code, 404)
            ok = client.post("/v1/chat/completions",
                             json=dict(model="d4-k8-scale", messages=self.body["messages"]))
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["choices"][0]["message"]["content"], "SELECT 2")

        with self.assertRaises(FileNotFoundError):
            resolve_model("artifacts/nonexistent-adapter")
