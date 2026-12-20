import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from scripts import collect_and_prepare_finetune as collect


@patch.dict(os.environ, {"FINETUNE_X_PROVIDER": "blipbird", "BLIPBIRD_API_KEY": "new",
                         "TWITTER_API_KEY": "legacy"}, clear=True)
class TimelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_pagination_and_local_limit(self):
        requests = []

        def serve(request):
            requests.append(request)
            return httpx.Response(200, json={
                "data": {"tweets": [{"id": i} for i in (1, 2)] if len(requests) == 1 else [{"id": 3}, {"id": 4}]},
                "has_next_page": True, "next_cursor": "+/=",
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            result = await collect.fetch_user_tweets(client, "demo", 3)
        self.assertEqual([t["id"] for t in result], [1, 2, 3])
        self.assertEqual(requests[1].url.params["cursor"], "+/=")
        for req in requests:
            self.assertEqual(req.url.host, "api.blipbird.com")
            self.assertEqual(req.url.path, "/twitter/user/last_tweets")
            self.assertEqual(req.url.params["userName"], "demo")
            self.assertNotIn("count", req.url.params)
            self.assertEqual(req.headers["X-API-Key"], "new")

    async def test_no_key_crossover(self):
        def serve(request):
            self.assertEqual(request.url.host, "api.twitterapi.io")
            self.assertEqual(request.headers["X-API-Key"], "legacy")
            return httpx.Response(410)

        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            with patch.dict(os.environ, BLIPBIRD_API_KEY=""), self.assertRaises(ValueError):
                await collect.fetch_user_tweets(client, "demo")
            with patch.dict(os.environ, FINETUNE_X_PROVIDER=""), self.assertRaises(httpx.HTTPStatusError):
                await collect.fetch_user_tweets(client, "demo")

    async def test_repeated_cursor_aborts_instead_of_publishing_partial_data(self):
        page = {"data": {"tweets": [{"id": 1}]}, "has_next_page": True, "next_cursor": "a"}
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=page))
        async with httpx.AsyncClient(transport=transport) as client:
            with self.assertRaisesRegex(ValueError, "cursor"):
                await collect.fetch_user_tweets(client, "demo")

    async def test_empty_run_keeps_previous_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "train.jsonl").write_text("existing")
            with patch.multiple(collect, RAW_TWEETS_DIR=path, FINETUNE_DIR=path,
                                REFERENCE_ACCOUNTS={"sample": ["demo"]},
                                fetch_user_tweets=AsyncMock(return_value=[])):
                with self.assertRaisesRegex(RuntimeError, "No training examples"):
                    await collect.main()
            self.assertEqual((path / "train.jsonl").read_text(), "existing")
