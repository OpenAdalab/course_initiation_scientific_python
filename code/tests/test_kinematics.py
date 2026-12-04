import numpy as np
from pipline import calculate_pt
# def calculate_pt(px, py):
#     """Calculate transverse momentum.
#     params:
#         px : numpy array
#         py : np array
#     """
#     return np.sqrt(px**2 + py**2)

# Test functions start with 'test_'

def test_is_array():
    result = calculate_pt(3, 4)
    assert len(np.shape(result)) 
    
def test_calculate_pt_basic():
    """Test pT calculation with simple values."""
    result = calculate_pt(3, 4)
    assert result == 5.0

def test_calculate_pt_zero():
    """Test pT with zero momentum."""
    result = calculate_pt(0, 0)
    assert result == 0.0

def test_calculate_pt_negative():
    """Test pT with negative components."""
    result = calculate_pt(-3, -4)
    assert result == 5.0
    
print(calculate_pt(2,3))    