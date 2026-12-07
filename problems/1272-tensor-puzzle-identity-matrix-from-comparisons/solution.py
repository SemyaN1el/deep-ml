import numpy as np

def eye(n: int) -> np.ndarray:
    """n x n identity matrix without np.eye."""
    # Your code here
    i = np.arange(n)
    A = np.zeros((n,n))
    A[i,i] = 1
    return A
