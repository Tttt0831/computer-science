import asyncio
async def square(value):
    await asyncio.sleep(0)
    return value * value

async def main():
    result = await asyncio.gather(square(2), square(3), square(4))
    assert result == [4, 9, 16]
    print(result)

if __name__ == '__main__':
    asyncio.run(main())
