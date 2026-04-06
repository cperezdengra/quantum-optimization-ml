from optimizer import run_qaoa
from ml_model import MLModel
from utils import generate_graph, draw_graph

def main():
    # Parámetros del grafo
    n_nodes = 6
    p_edge = 0.5

    # Generar grafo aleatorio
    G = generate_graph(n_nodes=n_nodes, p=p_edge)
    print(f"Grafo generado con {G.number_of_nodes()} nodos y {G.number_of_edges()} aristas.")
    draw_graph(G)

    # Modelo de ML para predecir (gamma, beta)
    ml_model = MLModel()
    gamma, beta = ml_model.predict_params(G)
    print(f"Parámetros predichos por ML: gamma = {gamma:.4f}, beta = {beta:.4f}")

    # Ejecutar QAOA con los parámetros predichos
    result = run_qaoa(G, theta=beta, gamma=gamma)

    # Mostrar resultado
    print("Resultado QAOA:")
    print(f"  x* = {result.x}")
    print(f"  f(x*) = {result.fval:.4f}")
    print(f"  estado óptimo: {result.samples[0]}")

if __name__ == "__main__":
    main()
