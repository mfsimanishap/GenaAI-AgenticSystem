import redis


def get_redis_client(redis_url: str) -> redis.Redis:
    """Create a Redis client using the supplied connection URL."""

    return redis.Redis.from_url(
        redis_url,
        decode_responses=True,
    )
