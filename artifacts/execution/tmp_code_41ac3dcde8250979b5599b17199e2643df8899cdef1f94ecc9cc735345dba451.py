def fibonacci(n):
    """
    Generates the Fibonacci sequence up to the nth number.

    Args:
        n (int): The number of terms in the sequence.

    Returns:
        list: A list of Fibonacci numbers.

    Raises:
        ValueError: If n is less than or equal to 0.
    """
    if n <= 0:
        raise ValueError("Input should be a positive integer.")

    elif n == 1:
        return [0]

    elif n == 2:
        return [0, 1]

    sequence = [0, 1]
    while len(sequence) < n:
        sequence.append(sequence[-1] + sequence[-2])

    return sequence


def main():
    try:
        n = int(input("Enter the number of terms: "))
        print(fibonacci(n))
    except ValueError as e:
        print(e)


if __name__ == "__main__":
    main()
