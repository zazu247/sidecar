"""
Plain TCP relay for a model server on the host (compose service llm_relay,
profile "hostllm"; proposals/pod_loop/DESIGN.md).

Listens on RELAY_LISTEN (inside the inference links, answering as
coherence_vllm) and forwards each connection, byte for byte, to the one fixed
RELAY_TARGET (the host's llama-server). It parses nothing, logs no payloads and
keeps nothing between connections; the pods' own clients still send
cache_prompt=false and erase every slot after every call.

Standard library only.
"""

import asyncio
import os


def _hostport(v: str):
    host, _, port = v.rpartition(":")
    return host, int(port)


async def _pipe(reader, writer):
    try:
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def main() -> None:
    lhost, lport = _hostport(os.environ.get("RELAY_LISTEN", "0.0.0.0:8000"))
    thost, tport = _hostport(os.environ.get("RELAY_TARGET", "host.docker.internal:8080"))

    async def handle(cr, cw):
        try:
            tr, tw = await asyncio.wait_for(asyncio.open_connection(thost, tport), 10)
        except Exception as e:
            print(f"[relay] target {thost}:{tport} unreachable: {e}", flush=True)
            cw.close()
            return
        await asyncio.gather(_pipe(cr, tw), _pipe(tr, cw))

    server = await asyncio.start_server(handle, lhost, lport)
    print(f"[relay] {lhost}:{lport} -> {thost}:{tport}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
