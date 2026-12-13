import asyncio
import json

from app.memory.store import reindex_memories


if __name__ == '__main__':
    print(json.dumps(asyncio.run(reindex_memories())))
