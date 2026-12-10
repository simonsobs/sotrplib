import json
from uuid import uuid4

import httpx

from sotrplib.outputs.lightserve import LightServeOutput
from sotrplib.sifter.core import SifterResult

from .helpers import make_candidate


def test_native_and_external_ids_upload_to_the_same_source(monkeypatch):
    source_id, alias = uuid4(), uuid4()
    uploads = []

    def handle_request(request):
        if request.method == "GET" and request.url.path == "/sources/":
            return httpx.Response(
                200,
                json=[
                    {"source_id": str(source_id), "socat_id": str(alias)},
                    {"source_id": str(uuid4()), "socat_id": str(source_id)},
                ],
            )
        assert request.method == "PUT" and request.url.path == "/observations/"
        uploads.append(json.loads(request.content))
        return httpx.Response(201)

    output = LightServeOutput(hostname="http://lightserve.test")
    with httpx.Client(
        base_url=output.hostname, transport=httpx.MockTransport(handle_request)
    ) as client:
        monkeypatch.setattr(output, "client", lambda: client)
        output.output(
            [
                make_candidate(key, 42, with_thumbnail=True)
                for key in (source_id, alias)
            ],
            SifterResult([], [], []),
            "map",
        )

    assert len(uploads) == 2
    for observation in uploads:
        assert observation["flux_measurement"]["source_id"] == str(source_id)
        assert observation["cutout"]["source_id"] == str(source_id)
