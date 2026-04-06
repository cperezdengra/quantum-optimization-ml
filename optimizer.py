from qiskit_aer import Aer
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization.problems import QuadraticProgram
from qiskit_optimization.applications import Maxcut
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit.primitives import StatevectorSampler as Sampler
import networkx as nx

def maxcut_qubo(graph):
    w = nx.adjacency_matrix(graph)
    maxcut = Maxcut(w)
    return maxcut.to_quadratic_program()

def run_qaoa(graph, theta=None, gamma=None):
    sampler = Sampler()
    qp = maxcut_qubo(graph)

    if theta is not None and gamma is not None:
        qaoa = QAOA(sampler=sampler, optimizer=COBYLA(), reps=1, initial_point=[gamma, theta])
    else:
        qaoa = QAOA(sampler=sampler, optimizer=COBYLA(), reps=1)

    optimizer = MinimumEigenOptimizer(qaoa)
    result = optimizer.solve(qp)
    return result