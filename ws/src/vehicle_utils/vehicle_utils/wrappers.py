import time


# Helper for timing
def time_func(func):
    def wrapper(*args, **kwargs):
        time_start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__qualname__} took {time.time() - time_start:.4f}s")
        return result

    return wrapper
