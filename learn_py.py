import asyncio


async def gen():
    print("A")
    yield 1
    print("B")
    yield 2


async def main():
    g = gen()
    print(await g.__anext__())
    print(await g.__anext__())
    try:
        print(await g.__anext__())
    except StopAsyncIteration:
        print("generator exhausted")


if __name__ == "__main__":
    asyncio.run(main())