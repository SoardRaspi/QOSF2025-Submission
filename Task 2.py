import numpy as np
import matplotlib.pyplot as plt

X = np.array([[0, 1],
              [1, 0]], dtype=complex)
Y = np.array([[0, -1j],
              [1j, 0]], dtype=complex)
Z = np.array([[1, 0],
              [0, -1]], dtype=complex)
I = np.array([[1, 0],
              [0, 1]], dtype=complex)
H = (1/np.sqrt(2)) * np.array([[1, 1],
                               [1, -1]], dtype=complex)

def rx(theta):
    return np.array([[np.cos(theta/2), -1j*np.sin(theta/2)],
                     [-1j*np.sin(theta/2), np.cos(theta/2)]
                     ], dtype=complex)
def ry(theta):
    return np.array([[np.cos(theta/2), -np.sin(theta/2)],
                     [np.sin(theta/2), np.cos(theta/2)]
                     ], dtype=complex)
def rz(theta):
    return np.array([[np.exp(-1j*theta/2), 0],
                     [0, np.exp(1j*theta/2)]
                     ], dtype=complex)


input_amps = [1.23, 3.4 + 5.6j, 10.12j, 25]

def kron(*args):
    result = np.array([[1]], dtype=complex)

    for m in args:
        result = np.kron(result, m)
    
    return result

def controlled(U):
    return np.block([
        [np.eye(2), np.zeros((2, 2))],
        [np.zeros((2, 2)), U]
    ])

CNOT = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0]
], dtype=complex)

def state_to_U(phi):
    phi = phi / np.linalg.norm(phi)
    orth = np.array([-np.conj(phi[1]), np.conj(phi[0])])

    return np.column_stack((phi, orth))

def main_func(input_amps):
    input_amps = np.array(input_amps)

    # nprmalize the input amps
    input_amps = input_amps / np.linalg.norm(input_amps)

    # starting with state |00>
    q_0 = [1.0, 0.0, 0.0, 0.0]

    norm0 = np.sqrt(abs(input_amps[0])**2 + abs(input_amps[1])**2)
    norm1 = np.sqrt(abs(input_amps[2])**2 + abs(input_amps[3])**2)

    theta1 = 2 * np.arccos(norm0)

    phi0 = np.array([input_amps[0], input_amps[1]]) / (norm0 if norm0 != 0 else 1)
    phi1 = np.array([input_amps[2], input_amps[3]]) / (norm1 if norm1 != 0 else 1)

    U1 = kron(ry(theta1), I)
    q_0 = U1 @ q_0

    U0 = state_to_U(phi0)
    U1 = state_to_U(phi1)

    CU = np.block([
        [U0, np.zeros((2, 2))],
        [np.zeros((2, 2)), U1]
    ])

    q_0 = CU @ q_0

    return q_0

def test_two_qubit_preparation(test_amps):
    out = main_func(test_amps)
    print("prepared state :", out, out.shape)

    assert (out.shape == (4, 1)) or (out.shape == (4,)), "State should have 4 elements (2 qubits)."

    assert np.isclose(np.linalg.norm(out), 1.0), "State must be normalized."

if __name__ == "__main__":
    print("enter the 4 complex values:")

    input_amps = []
    for _ in range(4):
        temp_in = complex(input())
        input_amps.append(temp_in)
    
    test_two_qubit_preparation(input_amps)

# 1.23
# 3.4+5.6j
# 10.12j
# 25