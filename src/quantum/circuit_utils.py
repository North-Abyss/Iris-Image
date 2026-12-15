"""Quantum circuit utilities for qutrit (d=3) and matched qubit (d=2) classifiers."""
import pennylane as qml


def get_observable(wire: int, index: int = 3):
    """Return a diagonal Gell-Mann observable (index 3 or 8) for a qutrit wire."""
    return qml.GellMann(wires=wire, index=index)


def ring_entangle(n_wires: int):
    """Apply native qutrit TAdd (Controlled-SUM) gates in a periodic ring topology."""
    if n_wires < 2:
        return
    for i in range(n_wires):
        qml.TAdd(wires=[i, (i + 1) % n_wires])


def qubit_ring_entangle(n_wires: int):
    """Apply CNOT gates in a periodic ring topology for the matched qubit baseline."""
    if n_wires < 2:
        return
    for i in range(n_wires):
        qml.CNOT(wires=[i, (i + 1) % n_wires])
