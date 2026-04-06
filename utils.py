import networkx as nx
import matplotlib.pyplot as plt

def generate_graph(n_nodes=6, p=0.5):
    G = nx.erdos_renyi_graph(n_nodes, p)
    nx.set_edge_attributes(G, 1, "weight")
    return G

def draw_graph(G, filename="graph.png"):
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True)
    labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=labels)
    plt.savefig(filename)
    plt.close()