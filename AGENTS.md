# Instructions for Agents

Write Python resembling BARR-C's coding style, e.g.,

```python
def foo(x: int) -> int:
    """
    This function does something for `x`. It calls :py:meth:`.do_something`.

    Args:
        x: The input value.

    Returns:
        The output value.
    """
    for i in range(x):
        do_something()
        do_something_else()

        yield i
    
    do_something_here()
    y = 100
    do_whatever_else(y)
    
    for i in range(x):  # vertical space because this followed a statement
        for j in range(x):  # no vertical space between contiguous, nested control flow blocks
            do_something_else()

            for k in range(x):  # vertical space because this followed a statement
                yield i
    
    for i in range(x):  # no vertical space between contiguous control flow blocks
        if i % 2 == 0:
            yield i
        else:
            yield i * 2
            break
        
        if i % 3 == 0:  # vertical space between non-contiguous, peer-level control flow blocks
            yield i * 3
    else:
        do_something_else()
        
    return x  # space before return if not directly below function definition
```

Also, reduce your use of # comments unless extremely necessary. For docstrings, use Google style. You have up to 120 columns per line.
