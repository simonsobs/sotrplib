import asyncio
import random

from lightcurvedb.cli.ephemeral import core as db
from lightcurvedb.models.source import Source
from uvicorn import Config, Server


async def run_servers():
    from lightcurvedb.config import Settings

    async with Settings().backend as backend:
        await backend.sources.create_batch(
            [
                Source(
                    ra=random.uniform(60, 120),
                    dec=random.uniform(-20, 20),
                    flux_mjy=random.uniform(0, 1000),
                    name=f"Source {i + 1}",
                )
                for i in range(128)
            ]
        )

    config1 = Config("lightgest.api:app", host="0.0.0.0", port=8001, log_level="info")
    config2 = Config("lightserve.api:app", host="0.0.0.0", port=8000, log_level="info")

    server1 = Server(config1)
    server2 = Server(config2)

    await asyncio.gather(
        server1.serve(),
        server2.serve(),
    )


if __name__ == "__main__":
    import os

    with db(backend_type=os.environ.get("LIGHTCURVEDB_BACKEND_TYPE"), number=0):
        if os.environ.get("LIGHTCURVEDB_BACKEND_TYPE") in ["postgres", "timescale"]:
            with open("./port", "w") as f:
                f.write(
                    str(os.environ.get("LIGHTCURVEDB_POSTGRES_PORT", "5432")) + "\n"
                )
        asyncio.run(run_servers())
