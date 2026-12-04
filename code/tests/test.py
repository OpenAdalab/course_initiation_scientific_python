import numpy as np
def calculate_invariant_mass(E1, E2, p1, p2):
    """
    Calculate invariant mass with validation.

    Returns invariant mass or NaN if calculation fails.
    """
    try:
        # Check for valid inputs
        if E1 < 0 or E2 < 0:
            raise ValueError("Energy cannot be negative")

        E_total = E1 + E2
        p_total = p1 + p2
        m_squared = E_total**2 - p_total**2

        if m_squared < 0:
            raise ValueError("Unphysical: m² < 0")

        return np.sqrt(m_squared)

    except ValueError as e:
        print(f"Physics error: {e}")
        return np.nan
    except TypeError as e:
        print(f"Type error: {e}")
        return np.nan

mass = calculate_invariant_mass(-10, 45, 49.5, 44.8)    
print(calculate_invariant_mass(-10, 45, 49.5, 44.8))  # Negative energy