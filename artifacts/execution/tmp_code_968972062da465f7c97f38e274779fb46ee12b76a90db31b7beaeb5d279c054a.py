def fibonacci(n):
    """
    Returns the nth Fibonacci number using an iterative approach.

    Args:
        n (int): The position of the Fibonacci number to return.

    Returns:
        int: The nth Fibonacci number if n > 0, otherwise raises a ValueError.

    Raises:
        ValueError: If n <= 0.
    """
    if n <= 0:
        raise ValueError("n must be a positive integer")

    # Handle base cases
    if n == 1:
        return 0
    elif n == 2:
        return 1

    # Initialize variables for the iterative approach
    a, b = 0, 1

    # Calculate the nth Fibonacci number
    for _ in range(2, n):
        a, b = b, a + b

    return b


# Example usage:
if __name__ == "__main__":
    try:
        n = 10
        result = fibonacci(n)
        print(f"The {n}th Fibonacci number is: {result}")
    except ValueError as e:
        print(f"Error: {e}")
